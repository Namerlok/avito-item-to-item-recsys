"""Два режима одних SQL. Восстанавливаем также входы B02, B03 и C02."""
import math

import numpy as np
import polars as pl
import pytest

from recsys import covisit, extra_features as extra, popularity, user_history
from recsys.extra_features import DAY, HOUR, GROUPS
from recsys.rank_models import check_sets, ordered_lists
from recsys.storage import database, parquet, settings


def fixture(work, cut, *, labels=False, future=False):
    work.mkdir()
    with database(work, settings()) as con:
        con.execute("""CREATE TABLE events(user_id INT,item_id INT,event_type VARCHAR,
            event_time_offset_us BIGINT,microcat_id INT,region_id INT,location_id INT)""")
        rows = [(9,2,'view',t) for t in (-7*DAY,-2*DAY,-DAY,-6*HOUR-1)]
        rows += [(7,2,'view',-6*HOUR)]*2 + [(7,1,'view',-HOUR),(7,2,'favorite',-HOUR//2),
                 (8,2,'view',-HOUR),(8,1,'view',-HOUR+1),(8,2,'view',-1),
                 (9,5,'favorite',-28*DAY),(9,6,'favorite',-28*DAY-1)]
        if future:
            rows += [(7,i,k,t) for i in (1,2,3) for t in (0,1,DAY)
                     for k in ('view','favorite','first_text_message')]
        con.executemany("INSERT INTO events VALUES (?,?,?,?,1,1,1)",
                        [(u,i,k,t+cut) for u,i,k,t in rows])
        con.execute("CREATE TABLE snapshot AS SELECT i item_id,1 microcat_id,1 region_id,"
                    "1 location_id FROM range(1,7) r(i)")
        con.execute(f"CREATE TABLE requests AS SELECT 'q' request_id,7 user_id,1 anchor_item_id,"
                    f"{cut-HOUR} anchor_view_offset_us,1 microcat_id,1 region_id")
        con.execute("CREATE TABLE contacts(user_id INT,item_id INT)")
        label = ", (i=3)::INT target" if labels else ""
        con.execute(f"CREATE TABLE original AS SELECT 'q' request_id,i item_id,i-1 hybrid_rank"
                    f"{label} FROM range(2,5) r(i)")
        con.execute("CREATE VIEW keys AS SELECT request_id,item_id,hybrid_rank FROM original")
        con.execute("CREATE TABLE stats AS "+popularity.item_features(con,'events',cut,HOUR))
        con.execute("DROP TABLE pairs")
        user_history.build_features(con,work/'h.parquet',cut,HOUR,DAY,batches=1)
        parquet(con,'personal_history',work/'h.parquet')
        con.execute("DROP TABLE ticks")
        covisit.graph(con,work,work,cut,DAY,False,parts=1)
        parquet(con,'neighbors',work/'graph.parquet')
        extra.context(con,cut)
        result = {i:{} for i in (2,3,4)}
        for name,build in extra.BUILDERS.items():
            query = build(con,cut)
            data = con.execute(f"SELECT * FROM ({query}) ORDER BY item_id")
            assert [c[0] for c in data.description] == ['request_id','item_id',*GROUPS[name]]
            values = data.fetchall()
            assert [(q,i) for q,i,*_ in values] == [('q',2),('q',3),('q',4)]
            for _,i,*row in values:
                assert all(x is None or math.isfinite(x) for x in row)
                result[i].update(zip(GROUPS[name],row,strict=True))
        return result


@pytest.fixture(scope="module")
def observed(tmp_path_factory):
    return fixture(tmp_path_factory.mktemp("time")/"train",-5*DAY,labels=True)


def test_same_features_without_labels_at_inference_and_after_future_events(tmp_path,observed):
    assert observed == fixture(tmp_path/"same",-5*DAY,future=True,labels=True)
    assert observed == fixture(tmp_path/"inference",0)


def test_windows_trends_and_dedup(observed):
    f = observed[2]
    assert (f["views_1h"],f["views_6h"],f["views_7d"]) == (2,3,7)
    assert (f["viewers_6h"],f["viewers_7d"]) == (2,3)
    assert f["trend_6h"] == pytest.approx(math.log(4/2))
    assert f["trend_24h"] == pytest.approx(math.log(6/2))
    assert f["share_6_24"] == pytest.approx(3/5)
    assert f["share_24_168"] == pytest.approx(5/7)
    assert f["observed_7d"] == 2 and f["observed_28d"] == 3
    assert f["first_age"] == 168 and f["last_age"] == 1/HOUR
    assert f["observed_days"] == 3 and f["group_viewers_24h"] == 3


def test_cold_and_tied_percentiles(observed):
    a,b = observed[3],observed[4]
    assert a["pct_views"] == b["pct_views"] == pytest.approx(4/6)
    assert a["views_per_day"] == a["viewer_ratio"] == a["observed_days"] == 0
    assert a["first_age"] is a["last_age"] is a["last_view_age"] is None
    assert a["sum_support"] is a["shared_edge"] is a["seq_overlap"] is None
    assert a["later_items"] is a["pair_span"] is None


def test_favorite_after_anchor_and_partial_overlap(observed):
    f = observed[2]
    assert f["after_anchor"] and f["gap_hours"] == .5 and f["later_items"] == 0
    assert f["pair_share"] == .5 and f["pair_span"] == 5.5
    # Оба объявления видели 7 и 8. Только 8 дал короткую последовательность.
    assert f["anchor_audience"] == 2 and f["from_anchor"] == .5
    assert f["to_anchor"] == pytest.approx(1/3) and f["seq_overlap"] == .25
    assert not f["shared_edge"] and f["sum_support"] == 1


def test_score_tie_uses_ready_rank_then_signed_id():
    frame = pl.DataFrame(dict(request_id=["q"]*4,item_id=[3,4,-1,8],ready_rank=[None,2,None,1]))
    _,lists = ordered_lists(frame,np.zeros(4))
    assert lists == [[8,4,-1,3]]
    check_sets(lists,[[3,4,-1,8]])
