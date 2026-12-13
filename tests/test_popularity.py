import duckdb
import pytest

from recsys.eligibility import eligible_pool
from recsys.fusion import cascade, quotas, reorder, rrf
from recsys.popularity import build, build_pool, item_features, preferred_sql
from recsys.storage import parquet

HOUR = 3600000000


def events(con):
    con.execute("""CREATE TABLE events(user_id INT,item_id INT,event_type VARCHAR,
        event_time_offset_us BIGINT,microcat_id INT,region_id INT,location_id INT)""")
    # Первый покупатель успевает написать через 24 часа, второй уже контактировал,
    # третий имеет одновременный контакт, четвёртый впервые просмотрел слишком поздно.
    rows = [(1,1,'view',-48),(1,1,'view',-48),(1,1,'view',-24),
            (1,1,'first_text_message',-24),(1,1,'first_text_message',-1),
            (2,1,'first_text_message',-27),(2,1,'view',-26),
            (3,1,'view',-25),(3,1,'first_text_message',-25),
            (4,1,'view',-2),(4,1,'favorite',-1),(4,1,'favorite',-2),
            (5,1,'view',-72),(6,2,'view',-24),(6,2,'first_text_message',0),
            (7,-2,'favorite',-1),(9,2,'view',0)]
    con.executemany("INSERT INTO events VALUES (?,?,?,?,7,8,1)",
                    [(u,i,e,h*HOUR) for u,i,e,h in rows])


def test_time_windows_and_deduplication():
    with duckdb.connect() as con:
        events(con)
        sql = item_features(con,"events",0,HOUR)
        r = con.sql(f"SELECT * FROM ({sql}) WHERE item_id=1").df().iloc[0]
        assert (r.views_all,r.views_24,r.views_72)==(6,2,6)
        assert (r.buyers_all,r.buyers_24,r.favorites_24)==(5,2,1)
        assert (r.messages_24,r.messages_all)==(1,3)
        assert r.message_decay_24==pytest.approx(sum(2**(-h/24) for h in (24,27,25)))
        assert r.view_decay_24==pytest.approx(sum(2**(-h/24) for h in (48,24,26,25,2,72)))
        assert (r.v,r.c)==(2,1)
        # + сутки включаются, время T исключается.
        assert con.execute(f"SELECT v,c FROM ({sql}) WHERE item_id=2").fetchone()==(0,0)


def test_conversion_and_invariance_to_future(tmp_path):
    with duckdb.connect() as con:
        events(con)
        con.execute("""CREATE TABLE snapshot AS SELECT i item_id,7 microcat_id,8 region_id,1 location_id
            FROM (VALUES (1),(2),(-2)) v(i)""")
        con.execute("CREATE TABLE requests AS SELECT 'q' request_id,6 user_id,7 microcat_id,8 region_id")
        con.execute("CREATE TABLE capacity AS SELECT 7 microcat_id,8 region_id,1 blocked")
        def run(folder):
            folder.mkdir()
            build(con,folder,folder,0,HOUR,parts=1)
            parquet(con,"item_stats",folder/"items.parquet")
            build_pool(con,"conversion_20",False,folder/"pool.parquet")
            pools = []
            for score in ("views_24","message_decay_24"):
                build_pool(con,score,True,folder/(score+".parquet"))
                pools.append(con.execute("SELECT pool FROM read_parquet(?)",[str(folder/(score+".parquet"))]).fetchone()[0])
            conversion = con.execute("SELECT pool FROM read_parquet(?)",[str(folder/"pool.parquet")]).fetchone()[0]
            preferred = con.execute("SELECT preferred FROM read_parquet(?)",[str(folder/"preferred.parquet")]).fetchone()[0]
            # В этой группе 2 — опора, контактов у тестового запроса в допустимом пуле нет.
            parts = [[i for i in items if i!=2] for items in ([],pools[0],pools[1],conversion)]
            hybrid = rrf(parts,(4,1,1,1),60,[-2,1],True)
            return con.execute("FROM item_stats ORDER BY item_id").fetchall(),conversion,preferred,hybrid
        before = run(tmp_path/"a")
        assert con.execute("SELECT conversion_20 FROM item_stats WHERE item_id=1").fetchone()[0]==pytest.approx((1+20/2)/22)
        assert con.execute("SELECT conversion_20 FROM item_stats WHERE item_id=-2").fetchone()[0]==pytest.approx(1/2)
        assert -2 not in before[1]  # для ранга источника требуется собственная экспозиция
        con.execute("INSERT INTO events VALUES (9,2,'first_text_message',0,2,3,4),(1,1,'view',1,5,6,7)")
        con.execute("DROP VIEW past_locations")
        assert run(tmp_path/"b")==before


def test_preferred_location_and_fallbacks():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE requests AS SELECT 'q' request_id,1 user_id,2 microcat_id,3 region_id")
        con.execute("""CREATE TABLE past_locations AS SELECT 1 user_id,2 microcat_id,3 region_id,
            i item_id,l location_id,t last_view FROM (VALUES (1,1,-1),(2,2,-3),(3,2,-1),
            (4,3,-2),(5,3,-1),(6,4,-3),(7,4,-2)) a(i,l,t)""")
        assert con.execute(preferred_sql()).fetchone()==("q",2)
        sql = eligible_pool("[-1,2,3,4,5]","3","[2,4]")
        assert con.execute("SELECT "+sql).fetchone()[0]==[-1,5]
        assert cascade([-1,5],[5,4,3],[2,1],budget=4)==[-1,5,4,3]
        assert cascade([],[],[1,2])==[1,2]


def test_quota_redistribution_and_overlap():
    sources = ([1],[1,2,3,4,5],[3,6],[1,7,8])
    assert quotas(sources,(3,1,1,1),[9],budget=6)==[1,2,3,7,4,6]
    assert quotas(sources,(100,0,0,0),[1,9])==[1,9]
    assert quotas(([],[],[],[]),(50,20,10,20),[-5,2])==[-5,2]


def test_rrf_missing_sources_guarantee_and_reorder():
    h = list(range(20,32))
    src = (h,[9,8],[9,8],[])
    # У 9 два первых ранга, у 8 два вторых. Личные кандидаты имеют один голос.
    assert rrf(src,(1,1,1,1),10,[-1])[:3]==[9,8,20]
    assert rrf(src,(1,1,1,1),10,[],True)[:10]==h[:10]
    assert rrf(([],[3],[-1],[]),(1,1,1,1),60,[])==[-1,3]
    items = rrf(src,(4,1,1,2),60,[9,-10])
    assert items==rrf(src,(4,1,1,2),60,[9,-10])
    assert reorder(items,[999,30,22,9])[:3]==[30,22,9]
    assert set(items)==set(reorder(items,[999,30,22,9]))


def test_recent_aggregate_counts_metadata_and_boundaries():
    with duckdb.connect() as con:
        events(con)
        # Точная левая граница 168 ч, другая версия метаданных в тот же момент.
        con.executemany("INSERT INTO events VALUES (1,1,'view',?,7,8,?)",
                        [(-168*HOUR,1),(-168*HOUR-1,1),(-24*HOUR,2)])
        sql = item_features(con,"events",0,HOUR)
        assert con.execute(f"SELECT views_168,buyers_168,views_all,views_24 FROM ({sql}) WHERE item_id=1").fetchone()==(8,5,9,3)


def test_group_without_observed_conversion(tmp_path):
    with duckdb.connect() as con:
        events(con)
        con.execute("CREATE TABLE snapshot AS SELECT i item_id,i microcat_id,8 region_id,1 location_id FROM (VALUES (-2),(1),(2)) x(i)")
        con.execute("CREATE TABLE requests AS SELECT 'q' request_id,1 user_id,1 microcat_id,8 region_id")
        build(con,tmp_path,tmp_path,0,HOUR,parts=1)
        parquet(con,"item_stats",tmp_path/"items.parquet")
        assert con.execute("SELECT c,v,conversion_20 FROM item_stats WHERE item_id=-2").fetchone()==(0,0,None)
        assert cascade([],[-2,1])==[-2,1]


def test_fusion_ties_and_budget_after_intersections():
    sources = ([3,4],[4,3],[8],[])
    # Равная сумма для двух переставленных источников, меньший ID побеждает.
    assert rrf(sources,(1,1,1,1),60,[],budget=2)==[3,4]
    assert quotas(([1,2],[1,2,3,4],[],[]),(2,2,0,0),[6],budget=4)==[1,2,3,4]
    assert quotas(([1],[],[],[]),(1,3,2,1),[1,-2,7],budget=10)==[1,-2,7]


@pytest.mark.parametrize("offset,contact,expected", [
    (-1, -1, (1, 1, 1)),  # ровно через сутки, ещё до T
    (-1, 0, (1, 0, 0)),
    (0, 0, (0, 0, 0)),
    (0, -1, (0, 0, 1)),   # неполная экспозиция даже при известном успехе
    (1, 1, (0, 0, 0)),
])
def test_mature_conversion(offset, contact, expected):
    cut = -24 * HOUR
    with duckdb.connect() as con:
        events(con)
        con.executemany("INSERT INTO events VALUES (11,99,?,?,7,8,1)", [
            ("view", cut - 24 * HOUR + offset * 1000000),
            ("first_text_message", cut + contact * 1000000),
        ])
        sql = item_features(con, "events", cut, HOUR)
        assert con.execute(f"SELECT v,c,messages_all FROM ({sql}) WHERE item_id=99").fetchone() == expected
