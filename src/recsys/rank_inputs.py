"""Данные фиксированного генератора для одного исторического среза."""

import json
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import cache, baseline, covisit, popularity, user_history
from . import candidate_experiment as exp
from .candidate_audit import ordered_candidates, prepare, source_column
from .covisit_experiment import merged_sql
from .eligibility import query_capacity
from .fusion import reorder
from .storage import ROOT, database, digest, export, literal, open_slice, parquet, settings

TRAIN = ("train_1","train_2","train_3")
STORE = ROOT/"artifacts/r01"
REPORT = ROOT/"reports/r01"


def cutoff(name,cfg):
    if name not in (*TRAIN,"validation"):
        raise ValueError("Разрешены только train и validation")
    directory = ROOT/cfg["slice_root"]/name
    manifest = json.loads((directory/"manifest.json").read_text())
    cut = cfg["day_us"]*cfg["cutoff_days"][name]
    if manifest["params"]["cut_us"]!=cut or manifest["params"]["name"]!=name:
        raise ValueError("Несовместимая граница среза")
    return cut,directory,manifest


def connect(work,cfg,directory):
    con = database(work,cfg)
    con.execute("SET max_temp_directory_size='12GB'")
    open_slice(con,directory)
    parquet(con,"events",ROOT/cfg["history_path"])
    return con


def aggregates(name, *, scope=None, cfg=None):
    cfg = settings() if cfg is None else cfg
    cut,directory,manifest,dest = scope or (*cutoff(name,cfg),STORE/name)
    dest.mkdir(exist_ok=True,parents=True)
    history = digest(ROOT/cfg["history_path"])
    if history != manifest["identity"]["history_sha256"]:
        raise ValueError("Изменился исходный журнал событий")
    snapshot, requests, contacts = [digest(directory/(f+".parquet"))
                                    for f in ("snapshot", "requests", "contacts")]
    stages = {
        "pop": ("popularity", [history, requests, cfg["hour_us"]], ["items", "preferred"]),
        "history": ("user_history", [history, requests, contacts, cfg["hour_us"], cfg["day_us"],
                                     user_history.HALF_LIVES], ["history"]),
        "graph": ("covisit", [history, cfg["day_us"], covisit.WINDOW_DAYS, covisit.MAX_SECONDS,
                              covisit.SHIFT, covisit.DEPTH], ["graph", "audience"]),
        "base": ("baseline", [requests, contacts], ["base"]),
    }
    for step, (module, deps, files) in stages.items():
        mark = dest/(step+".json")
        paths = [dest/(f+".parquet") for f in files]
        signature = cache.key(step, [name, cut, snapshot, deps], module, "rank_inputs", "eligibility")
        if cache.valid(mark, signature, paths):
            continue
        mark.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            work = Path(tmp)
            with connect(work,cfg,directory) as con:
                if step=="pop":
                    popularity.build(con,work,dest,cut,cfg["hour_us"])
                elif step=="graph":
                    covisit.graph(con,work,dest,cut,cfg["day_us"],False)
                elif step=="history":
                    user_history.build_features(con,work/"history.parquet",cut,cfg["hour_us"],cfg["day_us"])
                    (work/"history.parquet").replace(dest/"history.parquet")
                else:
                    baseline.generate(con,work/"base.parquet",100,16)
                    (work/"base.parquet").replace(dest/"base.parquet")
        cache.complete(mark, signature, paths, cut=cut)
        print(name,step,flush=True)


def train_context(con,dest):
    parquet(con,"b01",dest/"base.parquet")
    parquet(con,"personal_features",dest/"history.parquet")
    parquet(con,"item_stats",dest/"items.parquet")
    parquet(con,"prefs",dest/"preferred.parquet")
    query_capacity(con)
    con.execute("""CREATE TEMP TABLE blocked AS SELECT x.user_id,s.microcat_id,s.region_id,list(x.item_id) prior
        FROM contacts x JOIN snapshot s USING(item_id) GROUP BY ALL""")
    con.execute("""CREATE TEMP TABLE context AS SELECT q.*,coalesce(prior,[]::INT[]) prior,
        coalesce(preferred,q.location_id) preferred FROM requests q LEFT JOIN blocked USING(user_id,microcat_id,region_id)
        LEFT JOIN prefs USING(request_id)""")


def generation(name, *, scope=None, cfg=None):
    cfg = settings() if cfg is None else cfg
    cut,directory,_,dest = scope or (*cutoff(name,cfg),STORE/name)
    aggregates(name,scope=scope,cfg=cfg)
    c01 = dest/"c01_done.json"
    files = [dest/"sources.parquet", dest/"c01.parquet"]
    parents = [digest(dest/(k+".json")) for k in ("pop", "history", "base")]
    fixed = cfg.get("generator")
    sources = fixed["sources"] if fixed else exp.chosen_sources()
    spec = fixed["c01"] if fixed else exp.selection("c01")["generator"]["spec"]
    choices = [sources,spec]
    graph = fixed["c02"]["winner"] if fixed else exp.selection("c02")["winner"]
    first = cache.key("c01", [name, cut, parents, choices], "rank_inputs", "candidate_audit",
                      "candidate_experiment", "fusion", "user_history", "eligibility", "popularity")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)
        if not cache.valid(c01, first, files):
            c01.unlink(missing_ok=True)
            with connect(work,cfg,directory) as con:
                train_context(con,dest)
                prepare(con,dest,work,sources=sources)
                cols = ",".join(f"{source_column(r)} AS {key}" for r,key in zip(sources,"vml"))
                export(con,f"SELECT request_id,h,{cols} FROM full_inputs ORDER BY request_id",work/"sources.parquet")
                schema = pa.schema([("request_id",pa.string()),("gen",pa.list_(pa.int32())),("ready",pa.list_(pa.int32()))])
                with pq.ParquetWriter(work/"c01.parquet",schema,compression="zstd") as writer:
                    for batch in ordered_candidates(con,spec,sources=sources):
                        ids,gen,h72 = zip(*batch)
                        ready = [reorder(g,h) for g,h in zip(gen,h72)]
                        writer.write_table(pa.table([ids,gen,ready],schema=schema))
                for f in ("sources.parquet","c01.parquet"):
                    (work/f).replace(dest/f)
            cache.complete(c01, first, files, cut=cut)
        marker = dest/"generation.json"
        outputs = [dest/"candidates.parquet", dest/"evidence.parquet"]
        signature = cache.key("c02", [name, cut, digest(c01), digest(dest/"graph.json"),
                                     graph], "rank_inputs", "covisit",
                              "covisit_experiment", "candidate_experiment", "eligibility")
        if cache.valid(marker, signature, outputs):
            return
        marker.unlink(missing_ok=True)
        with connect(work,cfg,directory) as con:
            parquet(con,"neighbors",dest/"graph.parquet")
            parquet(con,"c01_lists",dest/"c01.parquet")
            parquet(con,"personal_features",dest/"history.parquet")
            covisit.prepare_seeds(con,"requests",cut)
            covisit.select_edges(con,graph["order"],graph["support"])
            exp.personal(con,"requests")
            con.execute("""CREATE TEMP VIEW inputs AS SELECT q.request_id,q.gen,q.ready[:10] protected,
                coalesce(h72,[]::INT[]) h72 FROM c01_lists q LEFT JOIN personal USING(request_id)""")
            for i in range(16):
                con.execute(f"CREATE OR REPLACE TEMP TABLE input_batch AS FROM inputs WHERE hash(request_id)%16={i}")
                covisit.proposals(con,graph["mode"],i,16)
                ranked = covisit.rank_candidates(con,graph["mode"])
                con.execute("CREATE OR REPLACE TEMP TABLE features AS "+ranked)
                export(con,"SELECT request_id,items FROM ("+merged_sql(graph["quota"])+")",work/f"lists_{i}.parquet")
                export(con,"""SELECT f.* FROM features f JOIN input_batch b USING(request_id)
                    WHERE c02_rank<=100 OR list_contains(gen,item_id)""",work/f"edges_{i}.parquet")
            for prefix,file in (("lists","candidates"),("edges","evidence")):
                export(con,f"FROM read_parquet({literal(work/(prefix+'_*.parquet'))}) ORDER BY request_id",work/(file+".parquet"))
                (work/(file+".parquet")).replace(dest/(file+".parquet"))
    cache.complete(marker, signature, outputs, cut=cut, quota=graph["quota"])
