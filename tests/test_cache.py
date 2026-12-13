"""Маленький полный генератор. Данные и повреждения остаются в tmp_path."""

from functools import partial
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recsys import cache, final_run, rank_inputs as inputs
from recsys.storage import digest


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.delenv("RECSYS_NO_CACHE", raising=False)
    cfg = inputs.settings()
    history = tmp_path/"events.parquet"
    cfg.update(history_path=str(history), threads=1)
    monkeypatch.setattr(inputs, "settings", lambda: cfg)
    for module, name in [(inputs.popularity, "build"), (inputs.covisit, "graph")]:
        monkeypatch.setattr(module, name, partial(getattr(module, name), parts=1))

    def save(name, **columns):
        table = pa.table({k: pa.array(v, type=pa.int32() if k.endswith("_id") and k!="request_id"
                                     else None) for k,v in columns.items()})
        pq.write_table(table, tmp_path/(name+".parquet"))

    group = dict(microcat_id=[1]*3, region_id=[1]*3, location_id=[1]*3)
    save("events", item_id=[1,2,3], user_id=[1]*3, event_type=["view"]*3,
         event_time_offset_us=[-3000000,-2000000,-1000000], **group)
    save("snapshot", item_id=[1,2,3], view_count=[1]*3, **group)
    save("requests", request_id=["r"], user_id=[1], anchor_item_id=[1],
         microcat_id=[1], region_id=[1], location_id=[1])
    save("contacts", user_id=[2], item_id=[2])
    dest = tmp_path/"out"
    manifest = {"identity": {"history_sha256": digest(history)}}

    def run(cut=0):
        inputs.generation("test", scope=(cut,tmp_path,manifest,dest))
        return json.loads((dest/"generation.json").read_text())["key"]
    return dest, run


def test_reuse_and_resume(sample, monkeypatch):
    dest, run = sample
    before = run()
    marker = dest/"generation.json"
    stamp = marker.stat().st_mtime_ns
    assert run() == before and marker.stat().st_mtime_ns == stamp
    (dest/"evidence.parquet").unlink()
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise InterruptedError
        patch.setattr(inputs.covisit, "prepare_seeds", interrupt)
        with pytest.raises(InterruptedError):
            run()
    assert not marker.exists() and (dest/"c01_done.json").exists()
    assert run() == before
    for damaged in ("{", "{}", '{"cut":0,"quota":50}', "null"):
        marker.write_text(damaged)
        assert run() == before
    (dest/"sources.parquet").write_bytes(b"broken")
    run()
    assert pq.read_metadata(dest/"sources.parquet").num_rows == 1
    stamp = marker.stat().st_mtime_ns
    monkeypatch.setenv("RECSYS_NO_CACHE", "1")
    run()
    assert marker.stat().st_mtime_ns != stamp


@pytest.mark.parametrize("name,column,value", [
    ("requests","request_id","changed"), ("requests","anchor_item_id",2),
    ("contacts","user_id",1), ("snapshot","view_count",7),
])
def test_changed_input_invalidates_descendants(sample, name, column, value):
    dest, run = sample
    previous = run()
    path = dest.parent/(name+".parquet")
    table = pq.read_table(path)
    values = pa.array([value]*table.num_rows, type=table[column].type)
    pq.write_table(table.set_column(table.schema.get_field_index(column),column,values), path)
    assert run() != previous
    row = pq.read_table(dest/"candidates.parquet").to_pylist()[0]
    if column=="request_id":
        assert row["request_id"] == value
    if column in ("anchor_item_id","user_id"):
        assert 2 not in row["items"]


def test_cut_generator_and_decay(sample, monkeypatch):
    dest, run = sample
    first = run()
    second = run(1)
    assert first != second
    monkeypatch.setattr(inputs.user_history, "HALF_LIVES", (6, 12, 24, 72, 168))
    third = run(1)
    assert third != second
    original = inputs.exp.selection
    def selection(name):
        config = original(name)
        if name == "c01":
            config["generator"]["spec"]["k"] = 20
        return config
    monkeypatch.setattr(inputs.exp, "selection", selection)
    assert run(1) != third


@pytest.mark.parametrize("part", ["model","graph"])
def test_changed_frozen_configuration(monkeypatch, part):
    original = final_run.read
    def changed(path):
        data = original(path)
        if path.name == "freeze.json":
            if part == "model":
                data["model"]["params"]["depth"] += 1
            else:
                data["graph"]["days"] += 1
        return data
    monkeypatch.setattr(final_run, "read", changed)
    with pytest.raises(ValueError):
        final_run.accepted_configuration()


def test_key_includes_schema_and_ranker(monkeypatch):
    key = cache.key("infer", {"depth":6}, "rank_models")
    assert key != cache.key("infer", {"depth":7}, "rank_models")
    monkeypatch.setattr(cache, "SCHEMA", 2)
    assert key != cache.key("infer", {"depth":6}, "rank_models")


def test_review_failure_and_request_set(sample):
    dest, run = sample
    before = run()
    # Состояние из ревью — старые маркеры и существующие пустые файлы.
    (dest/"generation.json").write_text('{"cut":0,"quota":50}')
    (dest/"c01_done.json").write_text('{"cut":0}')
    for name in ("sources","c01","candidates","evidence"):
        (dest/(name+".parquet")).write_bytes(b"")
    path = dest.parent/"requests.parquet"
    table = pq.read_table(path)
    other = table.set_column(0,"request_id",pa.array(["other"]))
    pq.write_table(pa.concat_tables([table,other]),path)
    assert run() != before
    assert pq.read_table(dest/"candidates.parquet")["request_id"].to_pylist() == ["other","r"]
    assert pq.read_metadata(dest/"evidence.parquet").num_rows > 0


def test_pool_checks_content_and_capacity_even_if_mtime_unchanged(tmp_path):
    import os
    import duckdb

    work = tmp_path/"work"
    work.mkdir()
    path = tmp_path/"items.parquet"
    with duckdb.connect() as con:
        con.execute("CREATE TABLE capacity AS SELECT 1 microcat_id, 2 region_id, 1 blocked")
        def pool(multiplier):
            table = pa.table(dict(item_id=list(range(105)), microcat_id=[1]*105,
                                  region_id=[2]*105, views_24=[200+i*multiplier for i in range(105)]))
            pq.write_table(table, path)
            os.utime(path, (1,1))
            inputs.parquet(con,"item_stats",path)
            name = inputs.exp.pool(con,"views_24","regional",tmp_path,work)
            return con.execute("SELECT pool FROM "+name).fetchone()[0]
        assert pool(1) == list(range(104,3,-1))
        assert pool(-1) == list(range(101))
        con.execute("UPDATE capacity SET blocked=2")
        assert pool(-1) == list(range(102))
