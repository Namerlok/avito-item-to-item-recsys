import math

import duckdb
import pytest

from recsys.covisit import (buyer_votes, graph, hybrid, prepare_seeds, proposals,
                            rank_candidates, select_edges, ticks_sql)

DAY = 86400000000


def test_window_seconds_votes_and_cosine(tmp_path):
    with duckdb.connect() as con:
        con.execute("CREATE TABLE events(user_id INT,item_id INT,event_time_offset_us BIGINT,event_type VARCHAR)")
        con.execute("CREATE TABLE snapshot AS SELECT i item_id,1 microcat_id,2 region_id FROM range(1,7) r(i)")
        data = [(1,1,-7*DAY),(1,2,-7*DAY+1800*10**6), # ровно 30 минут
                (1,1,-1),(1,2,-1),(1,2,-42),(1,2,-42), # равные секунды и дубли
                (2,1,-500000),(2,2,-500000),(3,2,-5),(4,1,-7*DAY-1),
                (5,3,-1802*10**6),(5,4,-10**6)] # 1801 секунда
        con.executemany("INSERT INTO events VALUES (?,?,?,'view')",data)
        con.execute("INSERT INTO events VALUES (1,3,-1,'favorite'),(1,6,0,'view')")
        def build(folder):
            folder.mkdir()
            stats = graph(con,folder,folder,0,DAY,False,parts=1)
            edges = con.execute("FROM read_parquet(?) ORDER BY seed,item_id",[str(folder/"graph.parquet")]).fetchall()
            audience = con.execute("SELECT item_id,buyers FROM read_parquet(?) ORDER BY item_id",
                                   [str(folder/"audience.parquet")]).fetchall()
            con.execute("DROP TABLE audience")
            con.execute("DROP TABLE located")
            return stats,edges,audience
        stats,edges,audience = before = build(tmp_path/"first")
        assert stats["buyer_pair_votes"]==2
        assert [(a,b,n) for a,b,n,*_ in edges]==[(1,2,2),(2,1,2)]
        assert all(r[3]==pytest.approx(2/math.sqrt(6)) for r in edges)
        assert audience==[(1,2),(2,3),(3,1),(4,1)]
        assert con.execute("SELECT sec FROM ("+ticks_sql(0,DAY)+") WHERE user_id=1 AND item_id=2 ORDER BY sec").fetchall()==[(-603000,),(-1,)]
        con.execute("INSERT INTO events VALUES (6,1,0,'view'),(6,2,1000000,'view')")
        assert build(tmp_path/"again")==before


def test_five_shifts_before_group_and_signed_tie_order():
    with duckdb.connect() as con:
        con.execute("""CREATE TABLE ticks AS SELECT 1 user_id,i::INT item_id,0 sec,
            CASE WHEN i IN (-1,5,6) THEN 1 ELSE 2 END microcat_id,1 region_id
            FROM (VALUES (6),(2),(-1),(4),(5),(1),(3)) t(i)""")
        buyer_votes(con)
        # При сортировке по знаковому ID пятый сосед -1 это 5, шестой — 6.
        assert con.execute("SELECT a,b FROM votes WHERE a=-1 ORDER BY b").fetchall()==[(-1,5)]
        assert con.execute("SELECT count(*) FROM votes WHERE a=5 AND b=6").fetchone()[0]==1


def test_seeds_and_filtered_rank_votes():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE requests AS SELECT 'q' request_id,1 user_id,1 anchor_item_id,4 microcat_id,5 region_id")
        con.execute("CREATE TABLE contacts AS SELECT 1 user_id,2 item_id")
        con.execute("""CREATE TABLE snapshot AS SELECT i item_id,4 microcat_id,
            CASE WHEN i=9 THEN 6 ELSE 5 END region_id FROM range(1,10) r(i)""")
        con.execute("""CREATE TABLE events AS SELECT 1 user_id,i item_id,t event_time_offset_us,'view' event_type
            FROM (VALUES (2,-2),(2,-3),(3,-5),(1,-1),(9,-1),(4,0)) e(i,t)""")
        prepare_seeds(con,"requests",0)
        assert con.execute("SELECT seed FROM seeds ORDER BY slot").fetchall()==[(1,),(2,),(3,)]
        con.execute("""CREATE TABLE neighbors AS SELECT * FROM (VALUES
            (1,2,3,.8,1,1,1),(1,4,2,.7,2,2,2),(2,1,1,.6,1,1,NULL),
            (2,4,1,.5,2,2,NULL),(2,5,1,.3,3,3,NULL)) n(seed,item_id,n_ab,cosine,r_count,r_cos,r_cos2)""")
        select_edges(con,"count",1)
        proposals(con,"B")
        rows = con.execute("SELECT item_id,supporting_seeds,anchor_link,n_ab,singleton_seeds,vote FROM ("+
                           rank_candidates(con,"B")+") ORDER BY c02_rank").fetchall()
        assert rows[0][:5]==(4,2,True,2,1) and rows[0][5]==pytest.approx(1.5/61)
        assert rows[1][:5]==(5,1,False,1,1) and rows[1][5]==pytest.approx(.5/62)
        # Никаких рёбер из единственной опоры.
        con.execute("DELETE FROM neighbors WHERE seed=1")
        select_edges(con,"count",1)
        proposals(con,"A")
        assert con.execute(rank_candidates(con,"A")).fetchall()==[]


def test_budget_protected_overlap_and_zero():
    base = list(range(100))
    ready = base[::-1]
    source = [99,98,1,101,102]
    assert hybrid(base,ready,source,0)==base
    result = hybrid(base,ready,source,2)
    assert result[:12]==ready[:10]+[1,101]
    assert 102 not in result and len(set(result))==len(result)==100
    assert hybrid([1,2],[2,1],[],10)==[2,1]


def test_sparse_features_preserve_ranks_and_missing_links():
    from recsys.covisit import feature_sql
    with duckdb.connect() as con:
        con.execute("CREATE TABLE out AS SELECT 'q' request_id,[3,7] items,[NULL,6] c01_ranks")
        con.execute("""CREATE TABLE evidence AS SELECT 'q' request_id,3 item_id,2 c02_rank,5 n_ab,
            .8 cosine,1 supporting_seeds,0 singleton_seeds,true anchor_link,5 anchor_n_ab,
            .8 anchor_cosine,2 anchor_rank,.016 vote""")
        rows = con.execute("SELECT item_id,c01_rank,c02_rank,n_ab,anchor_link,supporting_seeds FROM ("+
                           feature_sql("out","evidence")+") ORDER BY position").fetchall()
        assert rows==[(3,None,2,5,True,1),(7,6,None,None,False,0)]
