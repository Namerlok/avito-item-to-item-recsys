"""Границы графа C03 и правила совместной выдачи."""
import pytest

from recsys import contact_graph as cg, contact_source as cs
from recsys.contact_graph import SECOND as S, DAY
from recsys.storage import database, settings

VIEW = "view"
MSG = "first_text_message"


def edges(work, rows, days=0, lag=86400):
    work.mkdir()
    with database(work,settings()) as con:
        con.execute("""CREATE TABLE events(user_id INT,item_id INT,event_type VARCHAR,
            event_time_offset_us BIGINT)""")
        con.executemany("INSERT INTO events VALUES (?,?,?,?)",rows)
        con.execute("""CREATE TABLE snapshot AS SELECT i item_id,if(i=12,2,1) microcat_id,
            if(i=13,2,1) region_id FROM range(-5,17) x(i)""")
        paths = [work/(n+".parquet") for n in ("votes","audience","messages")]
        cg.build(con,0,work,paths)
        cg.graph(con,work,0,days,lag)
        return con.execute("SELECT seed,item_id,nab,na,nb,strength FROM graph ORDER BY seed,item_id").fetchall()


def test_direction_repeat_contacts_and_unique_buyer(tmp_path):
    events = [(1,1,VIEW,-100*S),(1,1,VIEW,-90*S),(1,1,VIEW,-90*S),
              (1,2,VIEW,-85*S),(1,2,MSG,-80*S),(1,3,VIEW,-70*S),(1,2,MSG,-60*S),
              (2,1,VIEW,-40*S),(2,2,MSG,-30*S)]
    assert edges(tmp_path/"one",events)==[(1,2,2,2,2,pytest.approx(2*2**(-10/1800)))]


def test_same_second_and_future(tmp_path):
    rows = [(1,1,VIEW,-3*S),(1,2,VIEW,-2*S),(1,3,VIEW,-2*S+1),
            (1,4,MSG,-2*S+2),(1,5,VIEW,-S)]
    a = edges(tmp_path/"old",rows)
    assert [r[:2] for r in a]==[(1,4)]
    assert a==edges(tmp_path/"future",rows+[(1,6,MSG,0),(1,7,VIEW,1),(1,8,MSG,S)])


def test_same_group_last_five_distinct_and_signed_ties(tmp_path):
    rows = [(5,i,VIEW,-5*S) for i in [3,-4,-1,1,2,4,5,6,7]]
    rows += [(5,i,VIEW,-4*S) for i in [12,13,16,6]]+[(5,16,MSG,-S)]
    a = edges(tmp_path/"a",rows)
    assert [r[0] for r in a]==[-4,-1,1,2,6]
    assert a==edges(tmp_path/"b",list(reversed(rows)))


@pytest.mark.parametrize("lag",cg.LAGS)
def test_inclusive_lag_window_and_earlier_views(tmp_path,lag):
    t = -7*DAY
    rows = [(1,1,VIEW,t-lag*S),(1,2,VIEW,t-lag*S-1),(1,3,MSG,t),
            (2,1,VIEW,t-lag*S-1),(2,3,MSG,t-1),(2,3,MSG,-S),
            (3,1,VIEW,-S),(4,3,MSG,-S)]
    result = edges(tmp_path/"boundary",rows,7,lag)
    assert [r[:5] for r in result]==[(1,3,1,2,2)]


def test_no_edges_for_cold_invalid_or_self_view(tmp_path):
    assert edges(tmp_path/"empty",[(1,1,VIEW,-2*S),(1,1,MSG,-S),(2,9,MSG,-S)])==[]


def test_eligible_sources_rrf_and_support(tmp_path):
    with database(tmp_path,settings()) as con:
        con.execute("CREATE TABLE requests AS SELECT 'q' request_id,8 user_id,1 anchor_item_id,1 microcat_id,1 region_id")
        con.execute("CREATE TABLE snapshot AS SELECT i item_id,1 microcat_id,1 region_id FROM range(1,8) r(i)")
        con.execute("CREATE TABLE contacts AS SELECT 8 user_id,4 item_id")
        con.execute("CREATE TABLE seeds AS SELECT * FROM (VALUES ('q',1,0),('q',2,1)) t(request_id,seed,slot)")
        con.execute("""CREATE TABLE graph AS SELECT *,1.0 strength,0.5 norm FROM
            (VALUES (1,3,2),(1,4,3),(1,5,2),(2,1,10),(2,5,1)) t(seed,item_id,nab)""")
        cs.edges(con,"B","nab",1)
        query = cs.evidence(con,"B")
        rows = con.execute(f"SELECT item_id,contact_seeds,vote_c03 FROM ({query}) ORDER BY rank_c03").fetchall()
        assert rows==[(5,2,pytest.approx(1/62+.5/61)),(3,1,pytest.approx(1/61))]
        cs.edges(con,"B","nab",2)
        query = cs.evidence(con,"B")
        assert con.execute(f"SELECT item_id FROM ({query}) ORDER BY rank_c03").fetchall()==[(3,),(5,)]


@pytest.mark.parametrize("policy",["prefix","share"])
def test_hybrid_quota_and_refill(tmp_path,policy):
    with database(tmp_path,settings()) as con:
        con.execute("""CREATE TABLE inputs AS SELECT 'r' request_id,range(1,101) AS base,
            range(1,61) AS ready,range(61,101) AS c02,[2,22,101,102,103] AS c03""")
        def result(q):
            return con.execute(cs.merge_sql(policy,q)).fetchone()[1]
        assert result(0)==list(range(1,101))
        assert result(2)==result(2)
        assert set(result(2))-set(result(0))==({101} if policy=="prefix" else {101,102})
        assert set(result(50))==set(range(1,98))|{101,102,103}
        assert result(50)[:10]==list(range(1,11))
        con.execute("UPDATE inputs SET c03=[]")
        assert result(50)==result(0)
        con.execute("UPDATE inputs SET base=[2,1],ready=[1,2],c02=[],c03=[1]")
        assert set(result(5))=={1,2}
