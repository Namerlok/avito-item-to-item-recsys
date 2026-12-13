"""Пакетный скоринг целых запросов, запись и публикация после локального аудита."""
import hashlib
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from . import cache, final_run, rank_inputs, release
from .release import WORK, TYPES, COLUMNS, read, peak
from .storage import ROOT, digest, literal, parquet, write_json

MODEL_DIR = WORK/"models"
OUTPUT = WORK/"predictions"
FILES = {"answer":"requests","answer_extra":"requests_extra"}


def load_models(cfg,folder=MODEL_DIR):
    result = {}
    for kind,cls in TYPES.items():
        path = folder/(kind+".cbm")
        info = read(path.with_suffix(".json"))
        if info["params"]!=cfg[kind] or digest(path)!=info["outputs"][path.name]:
            raise ValueError(f"Изменилась модель {kind}")
        model = cls().load_model(str(path))
        if model.feature_names_!=COLUMNS or model.tree_count_!=cfg[kind]["iterations"]:
            raise ValueError("Изменились признаки или число деревьев")
        result[kind] = model
    return result


def score_batch(frame,part,trained,cfg):
    nonempty = [(q,n) for q,n in part if n]
    result = {}
    sums = {}
    if frame.height:
        ids,lists,values = release.score(frame,trained,cfg)
        if list(zip(ids,map(len,lists)))!=nonempty:
            raise ValueError("Нарушена целостность группы")
        result = {q:items[:10] for q,items in zip(ids,lists,strict=True)}
        arrays = (frame["item_id"].to_numpy(),*values)
        sums = {k:hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                for k,v in zip(("items","classifier","ranker","ensemble"),arrays,strict=True)}
    elif nonempty:
        raise ValueError("Пропала непустая партия")
    schema = pa.schema([("request_id",pa.string()),("items",pa.list_(pa.int32()))])
    table = pa.table([[q for q,n in part],[result.get(q,[]) for q,n in part]],schema=schema)
    return table,sums


def csv_pair(con,top_path,raw,out):
    parquet(con,"top_items",top_path)
    for name,source in FILES.items():
        query = f"""SELECT q.request_id,coalesce(array_to_string(t.items,' '),'') item_ids
            FROM read_parquet({literal(raw/(source+'.parquet'))},file_row_number=true) q
            JOIN top_items t USING(request_id) ORDER BY q.file_row_number"""
        con.execute(f"COPY ({query}) TO {literal(out/(name+'.csv'))} (HEADER, DELIMITER ',')")


def predict(cfg):
    ctx = release.context(cfg,"test")
    trained = load_models(cfg)
    parts = OUTPUT/"parts"
    parts.mkdir(parents=True,exist_ok=True)
    identity = [release.dependencies(cfg,ctx),*[digest(MODEL_DIR/(k+".cbm")) for k in TYPES]]
    key = cache.key("predictions",identity,"release","release_output","rank_features","rank_models",
                    "extra_features","ensemble","rank_inputs")
    marker = OUTPUT/"complete.json"
    files = [OUTPUT/(name+".csv") for name in FILES]+[OUTPUT/"scores.json",OUTPUT/"top.parquet"]
    if cache.valid(marker,key,files):
        return
    marker.unlink(missing_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp,rank_inputs.connect(tmp,cfg,ctx[1]) as con:
        work = Path(tmp)
        _,batches = release.batches(con,"test",ctx,cfg)
        pieces,hashes = [],[]
        count = positions = 0
        for i,(part,query) in enumerate(batches):
            path = parts/f"{i:04d}.parquet"
            done = path.with_suffix(".json")
            signature = cache.fingerprint([key,i,part])
            if not cache.valid(done,signature,[path]):
                done.unlink(missing_ok=True)
                frame = pl.from_arrow(con.sql(query).to_arrow_table())
                table,sums = score_batch(frame,part,trained,cfg)
                pq.write_table(table,work/path.name,compression="zstd")
                (work/path.name).replace(path)
                cache.complete(done,signature,[path],scores=sums)
            pieces.append(literal(path))
            hashes.append(read(done)["scores"])
            count += len(part)
            positions += sum(n for q,n in part)
            if i%10==0:
                print(count,positions,flush=True)
        if count!=ctx[2]["stats"]["requests"]:
            raise ValueError("Неполный набор запросов")
        top = work/"top.parquet"
        con.execute(f"COPY (FROM read_parquet([{','.join(pieces)}]) ORDER BY request_id) TO {literal(top)} (FORMAT PARQUET)")
        csv_pair(con,top,final_run.RAW,work)
        write_json(work/"scores.json",hashes)
        for file in files:
            (work/file.name).replace(file)
    cache.complete(marker,key,files,queries=count,positions=positions,seconds=time.monotonic()-start,rss=peak())


def audit(cfg):
    ctx = release.context(cfg,"test")
    marker = OUTPUT/"complete.json"
    info = read(marker)
    if cache.outputs([OUTPUT/p for p in info["outputs"]])!=info["outputs"]:
        raise ValueError("Изменились файлы инференса")
    release.verify_raw(cfg)
    results = final_run.audit(OUTPUT,context=ctx,cfg=cfg,report=WORK/"audit.json")
    sums = []
    for name in FILES:
        path = OUTPUT/(name+".csv")
        if results[name]["sha256"]!=info["outputs"][path.name]:
            raise ValueError("CSV изменился во время проверки")
        sums.append(f"{digest(path)}  submissions/{path.name}\n")
    target = ROOT/"submissions"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        for name in FILES:
            path = OUTPUT/(name+".csv")
            staged = Path(tmp)/path.name
            shutil.copyfile(path,staged)
            if digest(staged)!=digest(path):
                raise ValueError("Ошибка копирования CSV")
        for name in FILES:
            file = name+".csv"
            prior = target/file
            if prior.exists() and digest(prior)!=digest(OUTPUT/file):
                backup = WORK/"prior"/digest(prior)/file
                backup.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(prior,backup)
                if digest(backup)!=digest(prior):
                    raise ValueError("Не удалось сохранить прежний ответ")
            (Path(tmp)/file).replace(prior)
    (WORK/"submissions.sha256").write_text("".join(sums))
    print(results,flush=True)
