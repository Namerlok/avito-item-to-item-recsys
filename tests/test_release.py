"""Интеграция фиксированной сборки без внешних кэшей и исследовательских отчётов."""

from functools import partial

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recsys import release as r, release_output as output
from recsys.storage import database, digest


def test_approved_config():
    cfg = r.config()
    assert cfg["features"] == [*r.base.FEATURES, *r.extra.GROUPS["A"], *r.extra.GROUPS["C"]]
    assert len(set(cfg["features"])) == 57 and "target" not in cfg["features"]
    assert cfg["generator"]["c02"]["winner"]["quota"] == 50
    assert cfg["ensemble"]["temperature"] == cfg["ensemble"]["alpha"] == 0.5
    for kind, loss in (("classifier", "Logloss"), ("ranker", "PairLogit")):
        params = cfg[kind]
        assert params["iterations"] == 200 and params["random_seed"] == 20261211
        assert (params["loss_function"], params["depth"], params["learning_rate"]) == (loss, 6, 0.05)


def test_softmax_groups():
    cfg = r.config()["ensemble"]
    left = np.array([4., 4., 4., -30000., 0., 50000.])
    right = np.array([-55., 0., 0., -5., 4., 0.])
    def probabilities(x):
        z = (x - x.mean()) / (x.std() + 1e-12)
        w = np.exp(2 * (z - z.max()))
        return w / w.sum()
    expected = (probabilities(left[3:]) + probabilities(right[3:])) / 2
    result = r.blend(left, right, [1, 2, 3], cfg)
    np.testing.assert_allclose(result, [1., .5, .5, *expected], atol=1e-15, rtol=0)
    with pytest.raises(ValueError):
        r.blend(left, right, [2, 3], cfg)


def test_train_inference_and_cutoff(tmp_path, monkeypatch):
    cfg = r.config()
    cfg.update(threads=1, batch_size=1)
    def forbid(*args):
        raise AssertionError("Обращение к подбору параметров")
    monkeypatch.setattr(r.inputs.exp, "selection", forbid)
    monkeypatch.setattr(r.inputs.exp, "chosen_sources", forbid)
    for module, name in [(r.inputs.popularity, "build"), (r.covisit, "graph")]:
        monkeypatch.setattr(module, name, partial(getattr(module, name), parts=1))

    def build(name, cut, future=False, cold=False):
        folder = tmp_path / (name + str(future) + str(cold))
        folder.mkdir()
        def save(file, **cols):
            table = pa.table({k: pa.array(v, type=pa.int32() if k.endswith("_id") and k != "request_id"
                                         else None) for k, v in cols.items()})
            pq.write_table(table, folder / (file + ".parquet"))

        def group(n):
            return {k: [1]*n for k in ("microcat_id", "region_id", "location_id")}

        items = [1, 2, -3] + ([4] if cold else [])
        save("snapshot", item_id=items, view_count=[1, 1, 1] + ([0] if cold else []),
             cold=[i == 4 for i in items], **group(len(items)))
        save("requests", request_id=["r"], user_id=[1], anchor_item_id=[1],
             anchor_view_offset_us=[cut - 1000000], **group(1))
        save("contacts", user_id=[2], item_id=[2])
        rows = [(1, 2, "view", -3000000), (1, -3, "view", -2000000), (1, 1, "view", -1000000)]
        if future:
            rows += [(1, 2, "first_text_message", 0), (1, -3, "view", 1), (2, 4, "favorite", 2)]
        user, item, kind, t = zip(*rows)
        save("events", user_id=user, item_id=item, event_type=kind,
             event_time_offset_us=[cut + x for x in t], **group(len(rows)))
        if name != "test":
            save("labels", request_id=["r"], item_id=[2])
        path = folder / "events.parquet"
        cfg["history_path"] = str(path)
        ctx = cut, folder, {"identity": {"history_sha256": digest(path)}}, folder / "out"
        r.inputs.generation(name, scope=ctx, cfg=cfg)
        with r.inputs.connect(folder, cfg, folder) as con:
            _, batches = r.batches(con, name, ctx, cfg, training=True)
            _, sql = next(batches)
            return pl.from_arrow(con.sql(sql).to_arrow_table())

    train = build("train_1", -5*r.extra.DAY)
    assert train.equals(build("train_1", -5*r.extra.DAY, future=True))
    test = build("test", 0)
    assert train.drop("slice_id", "target").equals(test.drop("slice_id"))
    assert test.columns == ["slice_id", "request_id", "item_id", *r.COLUMNS]
    assert test.select(r.COLUMNS).dtypes == [pl.Float32]*57
    cold = build("test", 0, future=True, cold=True).filter(pl.col("item_id") == 4)
    assert cold.select("first_age", "last_age", "views_1h", "views_per_day").row(0) == (None, None, 0, 0)


def test_training_scoring_and_csv(tmp_path):
    cfg = r.config()
    paths = []
    for name in ("train_1", "train_2"):
        ids = [name + str(i) for i in (0, 0, 1, 1, 2, 2)]
        frame = pl.DataFrame({"slice_id": [name]*6, "request_id": ids, "item_id": [7, -4]*3,
                              **{k: pl.Series([1., 2.]*3, dtype=pl.Float32) for k in r.COLUMNS},
                              "target": [1, 0, 0, 1, 0, 0]})
        paths.append(tmp_path / (name + ".parquet"))
        frame.write_parquet(paths[-1])
    folder = tmp_path / "models"
    for kind, n in (("classifier", 6), ("ranker", 4)):
        rows, groups = r.training_rows(paths, kind)
        assert rows.height == 2*n
        np.testing.assert_array_equal(groups, np.repeat(np.arange(n), 2))
        r.fit(cfg, kind, paths, folder)
    models = output.load_models(cfg, folder)
    frame = frame.drop("target").head(3).with_columns([pl.lit(1., dtype=pl.Float32).alias(k) for k in r.COLUMNS])
    part = [(ids[0], 2), (ids[2], 1), ("z", 0)]
    full, sums = output.score_batch(frame, part, models, cfg)
    assert set(sums) == {"items", "classifier", "ranker", "ensemble"}
    assert full["items"].to_pylist() == [[7, -4], [7], []]
    pieces = [output.score_batch(frame.slice(i, n), [(key, n)], models, cfg)[0]
              for i, (key, n) in zip([0, 2, 3], part, strict=True)]
    assert full.equals(pa.concat_tables(pieces))
    with pytest.raises(ValueError):
        output.score_batch(frame.head(1), part[:1], models, cfg)
    pq.write_table(full, tmp_path / "top.parquet")
    for source in output.FILES.values():
        pq.write_table(pa.table({"request_id": ["z", ids[2], ids[0]]}), tmp_path / (source + ".parquet"))
    for _ in range(2):
        with database(tmp_path, cfg) as con:
            output.csv_pair(con, tmp_path / "top.parquet", tmp_path, tmp_path)
        for file in output.FILES:
            assert (tmp_path / (file + ".csv")).read_bytes() == (
                f"request_id,item_ids\nz,\"\"\n{ids[2]},7\n{ids[0]},7 -4\n".encode())


def test_cli_no_cache(tmp_path):
    import os
    import shutil
    import subprocess

    shell = tmp_path / "scripts/reproduce_submission.sh"
    shell.parent.mkdir()
    shutil.copyfile(r.ROOT / "scripts" / shell.name, shell)
    stub = tmp_path / ".venv/bin/python"
    stub.parent.mkdir(parents=True)
    stub.write_text('#!/bin/bash\nset -eu\necho "${RECSYS_NO_CACHE:-0} $*" >> calls\n')
    stub.chmod(0o755)
    marker = tmp_path / "artifacts/release/submissions.sha256"
    marker.parent.mkdir(parents=True)
    marker.write_text(f"{digest(shell)}  scripts/{shell.name}\n")
    env = os.environ.copy()
    env.pop("RECSYS_NO_CACHE", None)
    for flags, value in (([], "0"), (["--no-cache"], "1")):
        (tmp_path / "calls").write_text("")
        subprocess.run(["bash", shell, *flags], check=True, env=env)
        commands = (tmp_path / "calls").read_text().splitlines()
        assert all(line.startswith(value + " -u scripts/") for line in commands)
        assert commands[1].endswith("build_slices.py --config configs/final.yaml")
        assert [line.split()[-1] for line in commands[:1] + commands[2:]] == [
            "verify", *r.FOLDS, "classifier", "ranker", "test", "predict", "audit"]


@pytest.mark.parametrize("change", ["order", "score", "location", "mode", "missing", "extra"])
def test_source_contract(monkeypatch, change):
    cfg = r.config()
    sources = cfg["generator"]["sources"]
    if change == "order":
        sources.reverse()
    elif change == "missing":
        sources.pop()
    elif change == "extra":
        sources.append(sources[0])
    else:
        sources[0][change] = "changed"
    monkeypatch.setattr(r, "settings", lambda path: cfg)
    with pytest.raises(ValueError, match="generator.sources"):
        r.config()
