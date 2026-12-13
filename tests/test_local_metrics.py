import json
from copy import deepcopy
from math import log2

import duckdb
import numpy as np
import polars as pl
import pytest

from recsys import local_metrics as local, release as r, release_output
from recsys.storage import database, write_json


def test_steps_and_model_isolation(monkeypatch):
    prepared, matrices, fits = [], [], []
    monkeypatch.setattr(r, "prepare", lambda cfg, step: prepared.append(step))
    monkeypatch.setattr(r, "matrix", lambda cfg, step, training: matrices.append((step, training)))
    monkeypatch.setattr(r, "fit", lambda cfg, kind, paths, folder: fits.append((kind, paths, folder)))
    early = ["train_1", "train_2", "train_3"]
    for step in (*early, "validation", "holdout", "classifier", "ranker"):
        local.main(step)
    assert prepared == [*early, "validation", "holdout"]
    assert matrices == [(name, True) for name in early] + [("validation", False), ("holdout", False)]
    paths = [r.WORK / "training" / (name + ".parquet") for name in early]
    assert fits == [(kind, paths, local.MODELS) for kind in ("classifier", "ranker")]
    assert local.MODELS != release_output.MODEL_DIR


@pytest.mark.parametrize("name", ["validation", "holdout"])
def test_full_cohort_and_denominators(tmp_path, name, monkeypatch):
    cfg = r.config()
    monkeypatch.setattr(local, "WORK", tmp_path)
    monkeypatch.setattr(r, "WORK", tmp_path)
    labels = pl.DataFrame({"request_id": ["a", "a", "b", "c"], "item_id": [1, 2, 4, 5]})
    labels.write_parquet(tmp_path / "labels.parquet")
    candidates = pl.DataFrame({"request_id": ["a", "b", "c", "d"], "items": [[1], [3], [], [6]]})
    candidates.write_parquet(tmp_path / "candidates.parquet")
    stats = dict(positives=3, labels=4)
    monkeypatch.setattr(r, "context", lambda *args: (-1, tmp_path, dict(stats=stats), tmp_path))
    monkeypatch.setattr(r, "dependencies", lambda *args: [])
    monkeypatch.setattr(r.inputs, "connect", lambda tmp, cfg, directory: database(tmp, cfg))

    def batches(con, step, ctx, cfg, training):
        r.parquet(con, "candidates", tmp_path / "candidates.parquet")
        selected = r.base.select_cohort(con, step, tmp_path, training=training)
        part = con.execute("SELECT request_id,len(items) FROM cohort JOIN candidates USING(request_id) "
                           "ORDER BY request_id").fetchall()
        assert part == [("a", 1), ("b", 1), ("c", 0)]
        sql = """SELECT request_id,unnest(items) item_id,1 hybrid_rank,1 ready_rank,
                 (request_id='a')::INT target FROM cohort JOIN candidates USING(request_id)"""
        return selected, [(part, sql)]

    monkeypatch.setattr(r, "batches", batches)
    monkeypatch.setattr(r, "score", lambda *args: (["a", "b"], [[1], [3]], (np.zeros(2),)*3))
    r.matrix(cfg, name, training=False)
    result = local.evaluate(cfg, name, {})
    comparison = local.compare(result, json.loads(json.dumps(result)))
    assert json.loads(json.dumps(comparison))["matched"] is True
    assert (result["queries"], result["targets"], result["rows"], result["empty"]) == (3, 4, 2, 1)
    for row in result["metrics"].values():
        assert row["NDCG@10"] == row["OracleNDCG@10"] == pytest.approx(1 / (1 + 1/log2(3)) / 3)
        assert row["Recall@10"] == row["Recall@100"] == 1/6
        assert row["HitRate@10"] == row["HitRate@100"] == 1/3


def test_empty_lists_and_missing_candidate_row():
    sample = local.Cohort(["a"], [[1]], [[]])
    for lists in local.rankings(pl.DataFrame(), {}, {}, sample).values():
        assert lists == [[]]
        assert set(r.models.evaluate(lists, sample, sample.candidates)[0].values()) == {0.}
    with duckdb.connect() as con:
        con.execute("CREATE TABLE labels AS SELECT 'a' request_id,1 item_id")
        con.execute("CREATE TABLE candidates AS SELECT 'b' request_id,[] items")
        with pytest.raises(ValueError, match="пропущена"):
            local.cohort(con)


def test_same_softmax_order_as_submission(monkeypatch):
    scores = {"classifier": np.array([0., 0., 2.]), "ranker": np.array([1., 1., 3.])}
    monkeypatch.setattr(r.models, "raw_scores", lambda model, kind, pool: scores[kind])
    frame = pl.DataFrame({"request_id": ["a"]*3, "item_id": [7, -2, 9],
                          **{k: [1., 1., 1.] for k in r.COLUMNS}})
    cfg = r.config()
    sample = local.Cohort(["a", "b"], [[9], [2]], [[7, -2, 9], []])
    orders = local.rankings(frame, scores, cfg, sample)
    table, _ = release_output.score_batch(frame, [("a", 3), ("b", 0)], scores, cfg)
    assert orders["Softmax"] == table["items"].to_pylist() == [[9, 7, -2], []]
    assert orders["AC"] == orders["AC_rank"] == [[9, -2, 7], []]


def test_report_detects_drift_and_keeps_references(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "WORK", tmp_path)
    monkeypatch.setattr(local, "MODELS", tmp_path)
    monkeypatch.setattr(local, "training_paths", lambda: [])
    for kind in r.TYPES:
        write_json(tmp_path / (kind + ".json"), dict(matrices={}))
    monkeypatch.setattr(release_output, "load_models", lambda cfg, folder: {} if folder == tmp_path else None)
    reference = r.read(r.REPORT / "holdout.json")
    actual = deepcopy(reference)
    actual["queries"] -= 1
    assert not local.compare(actual, reference)["matched"]
    actual["queries"] += 1
    actual["metrics"]["AC_rank"]["HitRate@100"] += 1e-14
    assert local.compare(actual, reference)["matched"]
    actual["metrics"]["AC"]["Recall@10"] += 1e-5
    monkeypatch.setattr(local, "evaluate", lambda cfg, name, trained:
                        actual if name == "holdout" else r.read(r.REPORT / "validation.json"))
    with pytest.raises(SystemExit, match="расходится"):
        local.report(r.config())
    result = r.read(tmp_path / "results.json")
    assert not result["matched"] and result["max_abs_diff"] == pytest.approx(1e-5)
    assert r.read(r.REPORT / "holdout.json") == reference
