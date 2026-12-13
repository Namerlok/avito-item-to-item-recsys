import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl
import pytest

from recsys.baseline import generate
from recsys.eligibility import eligible_rows
from recsys.evaluation import evaluate, validate_predictions
from recsys.slices import build_slice
from recsys.storage import database, parquet, settings

CFG = settings()
WINDOW = CFG["hour_us"] * CFG["anchor_hours"]
DAY = CFG["day_us"]
V, F, M = "view","favorite","first_text_message"
SCHEMA = pa.schema([("user_id",pa.int32()),("item_id",pa.int32()),("event_type",pa.string()),
                    ("event_time_offset_us",pa.int64()),("microcat_id",pa.int32()),
                    ("region_id",pa.int32()),("location_id",pa.int32())])


def event(user, item, kind, t, microcat=1, region=1, location=1):
    return dict(zip(SCHEMA.names,(user,item,kind,t,microcat,region,location)))


def history():
    old = -WINDOW-10
    return [
        event(99,2,V,old),event(99,2,V,old),event(99,2,V,old),  # популярный прежний контакт
        event(99,3,V,old),event(99,4,V,old),event(99,5,F,old),
        event(99,6,F,old,region=2),event(99,7,F,old,microcat=2),
        event(99,8,F,old,region=None),event(99,9,F,old,microcat=None),
        event(99,10,F,old,region=2),event(99,10,F,old,region=1,location=9),
        event(99,10,F,old,region=1,location=2),
        event(1,3,V,-WINDOW),event(1,4,F,-50),event(1,2,M,-10),
        event(1,-2,M,-9),event(1,-2,V,-1),event(1,1,V,-1),
        event(2,5,V,-WINDOW),event(3,3,V,-WINDOW-1),
        event(4,8,V,-1,region=None),event(5,9,V,-1,microcat=None),
        event(1,3,M,0,region=21),event(1,3,M,1),event(1,4,M,DAY-1),
        event(1,5,M,DAY),event(1,-2,M,1),event(1,2,M,2),event(1,6,M,3),
        event(1,7,M,4),event(1,8,M,5),event(1,11,M,6),event(6,3,V,0),
    ]


def write_slice(con, tmp, rows):
    tmp.mkdir(exist_ok=True)
    file = tmp / "events.parquet"
    pq.write_table(pa.Table.from_pylist(rows,schema=SCHEMA), file)
    return build_slice(con,file,tmp,"validation",0,WINDOW,DAY)


def test_temporal_rules_and_refill(tmp_path):
    with database(tmp_path, CFG) as con:
        stats = write_slice(con,tmp_path,history())
        assert stats["excluded_user_groups"] == stats["excluded_view_rows"] == 2
        assert con.execute("SELECT user_id,anchor_item_id FROM requests ORDER BY 1").fetchall()==[(1,-2),(2,5)]
        assert con.execute("SELECT region_id,location_id FROM snapshot WHERE item_id=10").fetchone()==(1,2)
        assert con.execute("SELECT view_count FROM snapshot WHERE item_id=2").fetchone()==(3,)
        assert con.execute("SELECT view_count FROM snapshot WHERE item_id=10").fetchone()==(0,)
        assert con.execute("SELECT item_id,first_message_us FROM labels ORDER BY 1").fetchall()==[(3,0),(4,DAY-1)]
        con.execute("""CREATE TEMP TABLE candidates AS SELECT q.request_id,i AS item_id
            FROM (FROM requests WHERE user_id=1) q, range(-2,12) t(i)""")
        chosen = con.execute(eligible_rows("candidates")+" ORDER BY p.item_id").fetchall()
        assert [r[1] for r in chosen]==[1,3,4,5,10]
        # Первый по популярности заблокирован. После восполнения находятся все пять.
        generate(con,tmp_path/"pred.parquet",10,2)
        parquet(con,"predictions",tmp_path/"pred.parquet")
        assert con.execute("""SELECT item_ids FROM predictions JOIN requests USING(request_id)
            WHERE user_id=1""").fetchone()[0]==[3,1,4,5,10]
        assert validate_predictions(con,10,2)>0
        generate(con,tmp_path/"small.parquet",2,2)
        parquet(con,"shortlist",tmp_path/"small.parquet")
        assert con.execute("""SELECT item_ids FROM shortlist JOIN requests USING(request_id)
            WHERE user_id=1""").fetchone()[0]==[3,1]


def test_future_mutations_leave_inputs_and_predictions_unchanged(tmp_path):
    before = [r for r in history() if r["event_time_offset_us"]<0]
    changed = before+[event(1,5,M,0,microcat=42),event(1,3,V,0,region=3),
                      event(66,400,V,1),event(1,5,V,DAY)]
    for name,rows in [("original",history()),("changed",list(reversed(changed)))]:
        path=tmp_path/name
        with database(tmp_path,CFG) as con:
            write_slice(con,path,rows)
            generate(con,path/"pred.parquet",4,2)
    for name in ("snapshot","contacts","requests","pred","labels"):
        tables=[pq.read_table(tmp_path/v/(name+".parquet")) for v in ("original","changed")]
        assert tables[0].equals(tables[1]) == (name!="labels"), name


def install_toy(con):
    con.execute("""CREATE TEMP TABLE snapshot AS SELECT i::INT item_id,1 microcat_id,1 region_id,
        10-i view_count FROM range(1,6) t(i)""")
    con.execute("""CREATE TEMP TABLE requests AS SELECT * FROM (VALUES
        ('a',1,1,1,1,15),('b',1,2,1,1,15),('c',2,1,1,1,2))
        t(request_id,user_id,anchor_item_id,microcat_id,region_id,past_events)""")
    con.execute("CREATE TEMP TABLE contacts(user_id INT,item_id INT)")
    con.execute("CREATE TEMP TABLE labels AS SELECT 'a' request_id,2 item_id")


@pytest.mark.parametrize("broken",[
    "SELECT 'a' request_id,[2,3] item_ids",  # отсутствуют b,c
    "SELECT * FROM correct UNION ALL FROM correct LIMIT 4",  # повтор запроса
    "SELECT * REPLACE ([2,2] AS item_ids) FROM correct",
    "SELECT * REPLACE ([3] AS item_ids) FROM correct",
    "SELECT * REPLACE ([3,2,4] AS item_ids) FROM correct",
    "SELECT * REPLACE ([3,2] AS item_ids) FROM correct WHERE request_id='a' UNION ALL FROM correct WHERE request_id<>'a'",
    "SELECT * REPLACE ([1,3] AS item_ids) FROM correct WHERE request_id='a' UNION ALL FROM correct WHERE request_id<>'a'",
    "SELECT * REPLACE ([2,55] AS item_ids) FROM correct WHERE request_id='a' UNION ALL FROM correct WHERE request_id<>'a'",
])
def test_reject_invalid_submissions(tmp_path,broken):
    with database(tmp_path,CFG) as con:
        install_toy(con)
        generate(con,tmp_path/"ok.parquet",2,1)
        parquet(con,"correct",tmp_path/"ok.parquet")
        con.execute(f"CREATE TEMP VIEW predictions AS {broken}")
        with pytest.raises(ValueError):
            validate_predictions(con,2,1)


def test_average_over_queries_and_all_queries_of_positive_users(tmp_path):
    with database(tmp_path,CFG) as con:
        install_toy(con)
        path=tmp_path/"pred.parquet"
        generate(con,path,2,1)
        evaluate(con,path,tmp_path,dict(CFG,ranking_k=1,candidate_k=2,batches=1))
    f=pl.read_csv(tmp_path/"metrics.tsv",separator="\t").filter(pl.col("metric")=="NDCG@1")
    assert dict(zip(f["scope"],f["value"]))==pytest.approx(dict(positive=1,all=1/3,positive_users=1/2))


def test_empty_candidate_group_is_present(tmp_path):
    with database(tmp_path,CFG) as con:
        write_slice(con,tmp_path,[event(1,-4,V,-1)])
        generate(con,tmp_path/"pred.parquet",100,2)
        parquet(con,"predictions",tmp_path/"pred.parquet")
        assert con.execute("SELECT item_ids FROM predictions").fetchall()==[([],)]
        assert validate_predictions(con,100,2)==0


def test_full_hundred_after_forty_prior_contacts(tmp_path):
    with database(tmp_path, CFG) as con:
        con.execute("""CREATE TEMP TABLE snapshot AS SELECT i::INT item_id,1 microcat_id,
            1 region_id,0 view_count FROM range(160) t(i)""")
        con.execute("""CREATE TEMP TABLE requests AS SELECT 'a' request_id,1 user_id,
            0 anchor_item_id,1 microcat_id,1 region_id""")
        # Опора входит и в контакты. Она считается одним исключением.
        con.execute("""CREATE TEMP TABLE contacts AS
            SELECT 1 user_id,i::INT item_id FROM range(41) t(i)""")
        generate(con,tmp_path/"hundred.parquet",100,2)
        parquet(con,"predictions",tmp_path/"hundred.parquet")
        assert con.execute("SELECT item_ids FROM predictions").fetchone()[0]==list(range(41,141))
        assert validate_predictions(con,100,2)==100


@pytest.mark.parametrize("ids, reason", [("[3,2]", "порядок"), ("[2,5]", "Недопустимый")])
def test_check_tied_scores_and_previous_contacts(tmp_path,ids,reason):
    with database(tmp_path,CFG) as con:
        install_toy(con)
        con.execute("UPDATE snapshot SET view_count=1")
        con.execute("INSERT INTO contacts VALUES (1,5)")
        generate(con,tmp_path/"valid.parquet",2,1)
        parquet(con,"correct",tmp_path/"valid.parquet")
        con.execute(f"""CREATE TEMP VIEW predictions AS SELECT request_id,
            CASE WHEN request_id='a' THEN {ids} ELSE item_ids END item_ids FROM correct""")
        with pytest.raises(ValueError,match=reason):
            validate_predictions(con,2,1)
