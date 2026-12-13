import duckdb
import numpy as np
import pytest

from recsys.covisit import ticks_sql
from recsys.metrics import score_query
from recsys.popularity import item_features
from recsys.rank_features import FEATURES,GRAPH,batch_sql
from recsys.rank_models import check_sets,rank_order

HOUR = 3600000000


def test_graph_and_popularity_observe_the_same_slice_cutoff():
    with duckdb.connect() as con:
        con.execute("""CREATE TABLE events(user_id INT,item_id INT,event_type VARCHAR,
            event_time_offset_us BIGINT,microcat_id INT,location_id INT,region_id INT)""")
        cut = -3*24*HOUR
        con.executemany("INSERT INTO events VALUES (1,?,'view',?,1,1,1)",[(1,cut-1),(2,cut),(3,cut+1)])
        sql = item_features(con,"events",cut,HOUR)
        assert con.execute(f"SELECT item_id,views_24 FROM ({sql})").fetchall()==[(1,1)]
        assert con.execute("SELECT item_id FROM ("+ticks_sql(cut,24*HOUR)+")").fetchall()==[(1,)]


def test_identical_model_schema_at_training_and_inference():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE cohort AS SELECT 'q' request_id")
        con.execute("CREATE TABLE sources AS SELECT 'q' request_id,[3] h,[2] v,[2] m,[3] l")
        con.execute("CREATE TABLE candidates AS SELECT 'q' request_id,[3,2,4] items")
        con.execute("CREATE TABLE ready AS SELECT 'q' request_id,[2,3] ready")
        con.execute("""CREATE TABLE history_features AS SELECT 'q' request_id,3 item_id,2 view_decay_168,
            1 favorite_decay_168,2 view_decay_72,0 favorite_decay_72,4 view_seconds,2 favorite_rows,
            1 view_age_us,NULL::BIGINT favorite_age_us""")
        con.execute("""CREATE TABLE graph_features AS SELECT 'q' request_id,4 item_id,2 c02_rank,1 n_ab,
            .25 cosine,1 supporting_seeds,true anchor_link,.02 vote""")
        con.execute("""CREATE TABLE query_info AS SELECT 'q' request_id,3 location_id,2 preferred,
            100 group_size,1 history_size,1.3 anchor_age_hours""")
        con.execute("""CREATE TABLE item_info AS SELECT i item_id,3 location_id,1 views_24,2 views_72,
            1 buyers_24,2 buyers_72,1 favorites_24,2 favorites_168,0 messages_24,
            1 messages_168,0 message_decay_24 FROM range(2,5) x(i)""")
        con.execute("CREATE TABLE labels AS SELECT 'q' request_id,4 item_id")
        train = con.execute(batch_sql(con,"train_2","q","q",labels=True)).fetchdf()
        con.execute("DROP TABLE labels")
        val = con.execute(batch_sql(con,"validation","q","q",labels=False)).fetchdf()
        assert list(val.columns)==["slice_id","request_id","item_id",*FEATURES]
        np.testing.assert_equal(train[list(FEATURES)].to_numpy(),val[list(FEATURES)].to_numpy())
        graph_only = val[val.item_id==4].iloc[0]
        assert np.isnan(graph_only.ready_rank) and graph_only.protected==0 and graph_only.n_ab==1
        assert np.isnan(graph_only.view_age_hours) and graph_only.in_history==0
        assert graph_only.rrf_score==0
        assert not {"request_id","item_id","user_id","target","slice_id"} & set(FEATURES)
        assert set(GRAPH)<=set(FEATURES)


def test_ties_preserve_control_then_signed_item_and_full_idcg():
    order = rank_order(np.zeros(4),np.array([3,-5,9,1]),np.array([np.nan,np.nan,2,1]),np.ones(4))
    items = np.array([3,-5,9,1])[order].tolist()
    assert items==[1,9,-5,3]
    check_sets([items],[[9,3,1,-5]])
    with pytest.raises(ValueError):
        check_sets([[1,9,9,3]],[[9,3,1,-5]])
    assert score_query(items,{1,123})["ndcg"]==pytest.approx(1/(1+1/np.log2(3)))
    assert score_query(items,{123})["ndcg"]==0


def test_full_permutation_audit_detects_cross_group_exchange():
    from recsys.rank_models import check_permutation
    group = np.array([0,0,1,1])
    check_permutation(np.array([1,0,3,2]),group)
    for invalid in ([2,1,0,3],[1,1,3,2]):
        with pytest.raises(ValueError):
            check_permutation(np.array(invalid),group)


def test_infer_audit_uses_verified_model_digest(tmp_path, monkeypatch):
    """Проходим завершающую часть infer с готовой синтетической партией."""
    from recsys import rank_models as models

    for key in ("STORE", "REPORT", "ROOT"):
        monkeypatch.setattr(models, key, tmp_path)
    model = tmp_path / "r01a.cbm"
    model.write_bytes(b"synthetic model")
    checksum = models.digest(model)
    monkeypatch.setattr(models, "digest", lambda path: checksum if path == model else "0"*64)
    monkeypatch.setattr(models, "cutoff", lambda *args: (0, tmp_path, {}))
    monkeypatch.setattr(models, "load_model", lambda *args: None)
    monkeypatch.setattr(models.exp, "selection", lambda *args: {"ranking": {"variant": "v"}})
    scores = {k: 0. for k in models.METRICS.values()}
    models.write_json(tmp_path / "winner.json", dict(learned="r01a", kind="classifier", positive_metrics=scores))
    for tag in ("r01a", "r01b", "ablation"):
        models.write_json(tmp_path / (tag + ".json"), dict(kind="classifier", model_sha256=checksum))

    def connect(*args):
        con = duckdb.connect()
        con.execute("CREATE TABLE requests AS SELECT 'a' request_id")
        con.execute("CREATE TABLE fast AS FROM requests")
        con.execute("CREATE TABLE candidates AS SELECT 'a' request_id,[1] items")
        return con

    part = tmp_path / "inference/part_000000.parquet"
    part.parent.mkdir()
    with connect() as con:
        models.export(con, "FROM candidates", part)
    models.write_json(part.with_suffix(".json"), {"seconds": 0.})
    part.with_suffix(".done.json").touch()
    monkeypatch.setattr(models.cache, "valid", lambda *args: True)
    monkeypatch.setattr(models, "connect", connect)
    monkeypatch.setattr(models, "bind", lambda *args: None)
    monkeypatch.setattr(models, "open_inputs", lambda *args: None)
    monkeypatch.setattr(models, "evaluation_inputs", lambda *args: (None,)*4)
    monkeypatch.setattr(models.exp, "scores", lambda *args: [scores])
    monkeypatch.setattr(models, "verify", lambda *args: {})
    models.infer()
    assert models.read_json(tmp_path / "audit.json")["model_sha256"] == checksum
