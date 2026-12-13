import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recsys.baseline import generate
from recsys.slices import build_slice
from recsys.storage import database, parquet, settings
from recsys.user_history import Ranking, build_features, lists_sql

CFG=settings()
H=CFG["hour_us"]
DAY=CFG["day_us"]


def run_example(con, path, *, change_future=False):
    path.mkdir()
    rows=[
        (1,-5,"view",-12*H,1,1,1),(1,-5,"view",-12*H,1,1,1),
        (1,-5,"view",-12*H,1,1,2),  # другая версия метаданных в тот же момент
        (1,-5,"view",-6*H,1,1,1),(1,3,"view",-2*H,1,1,1),
        (1,4,"favorite",-H//2,1,1,1),(1,4,"favorite",-H//2,1,1,1),
        (1,5,"view",-H,1,1,1),  # опора
        (1,6,"favorite",-H//3,1,1,1),(1,6,"first_text_message",-H//4,1,1,1),
        (2,7,"view",-H,1,1,1),  # нет других личных кандидатов
        (3,8,"view",-36*H,1,2,1),(1,8,"view",-30*H,1,2,1),
        (1,9,"view",-30*H,3,1,1),
        (1,3,"first_text_message",1,1,1,1)]
    if change_future:
        rows=[r for r in rows if r[3]<0]+[(1,4,"first_text_message",0,2,5,9),
              (1,3,"view",0,2,7,9),(1,10,"favorite",2,3,1,1)]
        rows.reverse()
    schema=pa.schema([(n,pa.int64() if n=="event_time_offset_us" else
                       pa.string() if n=="event_type" else pa.int32())
                     for n in ("user_id","item_id","event_type","event_time_offset_us",
                               "microcat_id","region_id","location_id")])
    file=path/"events.parquet"
    pq.write_table(pa.Table.from_pylist([dict(zip(schema.names,r)) for r in rows],schema=schema),file)
    build_slice(con,file,path,"toy",0,6*H,DAY)
    build_features(con,path/"hist.parquet",0,H,DAY,batches=2)
    parquet(con,"hist",path/"hist.parquet")
    generate(con,path/"base.parquet",100,2)
    parquet(con,"base",path/"base.parquet")


@pytest.mark.parametrize("kind,expected",[
    ("recency",[3,-5]),("frequency",[-5,3]),("favorites",[4,3,-5])])
def test_orders_and_eligibility(tmp_path,kind,expected):
    with database(tmp_path,CFG) as con:
        run_example(con,tmp_path/"slice")
        row=con.execute(Ranking(kind).personal_sql("hist",100)).fetchone()
        assert row[1]==expected
        assert con.execute("SELECT item_id FROM hist ORDER BY 1").fetchall()==[(-5,),(3,),(4,)]


def test_decays_counts_ages_and_determinism(tmp_path):
    outputs=[]
    for changed in (False,True):
        path=tmp_path/str(changed)
        with database(tmp_path,CFG) as con:
            run_example(con,path,change_future=changed)
            d=con.execute("""SELECT raw_view_rows,view_rows,view_timestamps,view_seconds,
                view_decay_6,favorite_age_us,active_days FROM hist WHERE item_id=-5""").fetchone()
            assert d[:4]==(4,3,2,2)
            assert d[4]==pytest.approx(2*.25+.5)
            assert d[5:] == (None,1)
            assert con.execute("""SELECT raw_favorite_rows,favorite_rows,has_favorite,view_age_us,
                last_age_us FROM hist WHERE item_id=4""").fetchone()==(2,1,True,None,H//2)
            con.execute("CREATE TEMP TABLE personal AS "+Ranking("decay",6,5).personal_sql("hist",100))
            hybrid=con.execute(lists_sql("base","personal",100,100)+" ORDER BY request_id").fetchall()
            assert hybrid[0][1][0]==4  # избранное после времени опоры
            assert len(hybrid[0][1])==len(set(hybrid[0][1]))==4
            base2=con.execute("SELECT item_ids FROM base WHERE request_id='toy:2:1:1'").fetchone()[0]
            assert hybrid[1][1]==base2
            outputs.append((pq.read_table(path/"hist.parquet"),hybrid,pq.read_table(path/"labels.parquet")))
    assert outputs[0][0].equals(outputs[1][0])
    assert outputs[0][1]==outputs[1][1]
    assert not outputs[0][2].equals(outputs[1][2])


@pytest.mark.parametrize("quota",[5,10,100])
def test_quota_overlap_refill_and_empty_history(tmp_path,quota):
    with database(tmp_path,CFG) as con:
        con.execute("""CREATE TEMP TABLE base AS SELECT 'a' request_id,range(1,101) item_ids
            UNION ALL SELECT 'b',[3,1]""")
        con.execute("""CREATE TEMP TABLE personal AS SELECT 'a' request_id,
            list_concat([500,501,502],range(1,101)) personal""")
        rows=con.execute(lists_sql("base","personal",quota,100)+" ORDER BY request_id").fetchall()
        prefix=([500,501,502]+list(range(1,101)))[:quota]
        assert rows[0][1]==(prefix+[i for i in range(1,101) if i not in prefix])[:100]
        assert rows[1][1]==[3,1]


def test_unique_seconds_and_relative_days(tmp_path):
    with database(tmp_path,CFG) as con:
        con.execute("""CREATE TEMP TABLE requests AS SELECT 'a' request_id,1 user_id,0 anchor_item_id,
            1 microcat_id,1 region_id""")
        con.execute("""CREATE TEMP TABLE snapshot AS SELECT i item_id,1 microcat_id,1 region_id
            FROM (VALUES (0),(-2),(3)) v(i)""")
        con.execute("CREATE TEMP TABLE contacts(user_id INT,item_id INT)")
        con.execute(f"""CREATE TEMP TABLE events AS SELECT 1 user_id,i item_id,'view' event_type,
            t::BIGINT event_time_offset_us,1 microcat_id,1 region_id,1 location_id FROM
            (VALUES (-2,{-DAY-1}),(-2,{-DAY}),(-2,-2),(-2,-1),(3,-1),(3,0)) v(i,t)""")
        build_features(con,tmp_path/"features.parquet",0,H,DAY,batches=1)
        parquet(con,"hist",tmp_path/"features.parquet")
        assert con.execute("SELECT view_timestamps,view_seconds,active_days FROM hist WHERE item_id=-2").fetchone()==(4,3,2)
        assert con.execute(Ranking("recency").personal_sql("hist",100)).fetchone()[1]==[-2,3]
        assert con.execute("SELECT view_rows,last_view_us,view_age_us FROM hist WHERE item_id=3").fetchone()==(1,-1,1)
