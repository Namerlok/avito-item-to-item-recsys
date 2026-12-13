import duckdb
import pyarrow.parquet as pq

from recsys.baseline import generate
from recsys.fusion import rrf


def test_catalog_only_items_fill_remaining_positions_in_signed_order(tmp_path):
    with duckdb.connect() as con:
        con.execute("""CREATE TABLE snapshot(item_id INT,microcat_id INT,region_id INT,view_count INT);
            INSERT INTO snapshot VALUES (11,1,1,5),(12,1,1,3),(-7,1,1,0),(-4,1,1,0),
                                        (15,1,1,0),(16,1,2,0);
            CREATE TABLE requests AS SELECT 'r' request_id,1 user_id,11 anchor_item_id,1 microcat_id,1 region_id;
            CREATE TABLE contacts AS SELECT 1 user_id,-4 item_id""")
        path = tmp_path/"base.parquet"
        generate(con,path,100,1)
        fallback = pq.read_table(path)["item_ids"][0].as_py()
        assert fallback==[12,-7,15]
        assert rrf(([],[12],[],[]),(4,1,1,1),60,fallback,True)==[12,-7,15]


def test_cold_item_keeps_catalog_location_and_zero_event_counts():
    from recsys.rank_features import bind_items
    with duckdb.connect() as con:
        con.execute("""CREATE TABLE global_stats AS SELECT 1 item_id,2 location_id,
            NULL::BIGINT views_24,NULL::BIGINT views_72,0 buyers_24,0 buyers_72,
            1 favorites_24,1 favorites_168,0 messages_24,0 messages_168,NULL::DOUBLE message_decay_24;
            CREATE TABLE snapshot AS FROM (VALUES (1,2,false),(-3,4,true)) t(item_id,location_id,cold)""")
        bind_items(con,include_cold=True)
        assert con.execute("FROM item_info WHERE item_id=-3").fetchone()==(-3,4,0,0,0,0,0,0,0,0,0)
        assert con.execute("SELECT favorites_24,message_decay_24 FROM item_info WHERE item_id=1").fetchone()==(1,None)


def test_read_answer_preserves_signed_ids_and_empty_list(tmp_path):
    from recsys.final_run import read_answer

    path = tmp_path/"answer.csv"
    path.write_text('request_id,item_ids\na,-7 13\nb,""\n',encoding="utf-8")
    with duckdb.connect() as con:
        read_answer(con,"answer",path)
        assert con.execute("SELECT request_id,item_ids,items FROM answer ORDER BY request_id").fetchall()==[
            ("a","-7 13",[-7,13]),("b","",[])]
