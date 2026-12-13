"""Фиксированная сборка R03. Входы — исходные данные и configs/final.yaml."""
import json
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from . import cache, covisit, ensemble, extra_features as extra, final_run
from . import rank_features as base, rank_inputs as inputs, rank_models as models
from .storage import ROOT, digest, export, literal, parquet, settings

CONFIG = ROOT/"configs/final.yaml"
WORK = ROOT/"artifacts/release"
REPORT = ROOT/"reports/release"
FOLDS = (*inputs.TRAIN,"validation","holdout")
TYPES = {"classifier":CatBoostClassifier, "ranker":CatBoostRanker}
ADDED = extra.GROUPS["A"] + extra.GROUPS["C"]
COLUMNS = [*base.FEATURES,*ADDED]
read = final_run.read


def config():
    cfg = settings(CONFIG)
    gen = cfg["generator"]
    # В признаках v, m и l соответствуют источникам по позиции.
    if gen.get("sources") != [
        dict(score="buyers_24", location="regional", mode="h100"),
        dict(score="message_decay_24", location="regional", mode="h100"),
        dict(score="views_24", location="preferred", mode="regional_h50"),
    ]:
        raise ValueError("Изменён состав или порядок generator.sources")
    graph = gen["c02"]
    # Параметры, общие с исследовательскими SQL, требуют согласованных изменений.
    required = [
        list(cfg["cutoff_days"].items())==list(zip(FOLDS,range(-5,0))),
        (cfg["day_us"],cfg["hour_us"],cfg["history_days"],cfg["history_end"])==
        (extra.DAY,extra.HOUR,28,"exclusive"),
        (cfg["anchor_hours"],cfg["target_days"],cfg["test_cut_us"])==(6,1,0),
        (cfg["candidate_k"],cfg["ranking_k"],cfg["batches"])==(100,10,16),
        cfg["features"]==COLUMNS and len(set(COLUMNS))==57,
        gen["c01"]==dict(kind="rrf",k=60,weights=[4,1,1,1],guarantee=True),
        (gen["history_hours"],gen["favorite_weight"],gen["protected"])==([168,72],3,10),
        (gen["other_seeds"],gen["vote_k"],gen["other_weight"])==(3,60,.5),
        gen["fallback"]=="views_desc_signed_item_asc" and gen["merge"]=="protected_graph_c01_then_history72",
        gen["graph_ties"]=="support_desc_signed_item_asc",
        graph==dict(depth=covisit.DEPTH,shift=covisit.SHIFT,days=covisit.WINDOW_DAYS,
                    max_seconds=covisit.MAX_SECONDS,winner=dict(mode="B",order="count",support=1,quota=50)),
        cfg["cohort"]==dict(seed=base.SEED,classifier="hits_and_equal_misses_by_hash_then_request",
                            ranker="mixed_only",order=["slice_id","request_id","hybrid_rank"]),
        cfg["ensemble"]==dict(temperature=.5,alpha=.5,epsilon=ensemble.EPS,tie="hybrid_rank",
                              single_tie=["ready_rank_nulls_last","signed_item_id"]),
        cfg["classifier"]["loss_function"]=="Logloss" and cfg["ranker"]["loss_function"]=="PairLogit",
        all(cfg[k]["random_seed"]==base.SEED for k in TYPES),
    ]
    if not all(required):
        raise ValueError("Конфигурация расходится с реализацией R03")
    return cfg


def verify_raw(cfg):
    for name,value in cfg["raw_sha256"].items():
        if digest(final_run.RAW/name)!=value:
            raise ValueError(f"Изменён вход {name}")


def context(cfg,name):
    if name not in (*FOLDS,"test"):
        raise ValueError(name)
    directory = WORK/"test_slice" if name=="test" else ROOT/cfg["slice_root"]/name
    manifest = read(directory/"manifest.json")
    cut = 0 if name=="test" else cfg["cutoff_days"][name]*cfg["day_us"]
    if manifest["params"]["name"]!=name or manifest["params"]["cut_us"]!=cut:
        raise ValueError("Неверная временная граница")
    if manifest["identity"]["history_sha256"]!=digest(ROOT/cfg["history_path"]):
        raise ValueError("Несовместимая история")
    if cache.outputs([directory/p for p in manifest["outputs"]])!=manifest["outputs"]:
        raise ValueError("Повреждён срез")
    return cut,directory,manifest,WORK/"inputs"/name


def prepare(cfg,name):
    if name=="test":
        final_run.test_slice(WORK,cfg)
    inputs.generation(name,scope=context(cfg,name),cfg=cfg)


def dependencies(cfg,ctx):
    cut,directory,manifest,store = ctx
    files = ("items","preferred","history","c01","sources","candidates","evidence")
    return [cfg,cut,manifest["outputs"],manifest["identity"]["history_sha256"],
            {k:digest(store/(k+".parquet")) for k in files}]


def bind_ac(con,cut):
    # A и C зависят лишь от объявления и T. Даже на тесте читаем журнал
    # один раз на блок, а не для каждой партии запросов.
    con.execute(f"CREATE TEMP VIEW past AS SELECT * FROM events WHERE event_time_offset_us<{cut}")
    con.execute("CREATE TEMP VIEW stats AS FROM global_stats")
    con.execute("""CREATE TEMP TABLE wanted AS SELECT DISTINCT unnest(items) item_id
        FROM candidates SEMI JOIN cohort USING(request_id)""")
    con.execute("CREATE TEMP VIEW keys AS SELECT 0 request_id,item_id FROM wanted")
    for group in "AC":
        sql = extra.BUILDERS[group](con,cut)
        cols = ",".join(f"{c}::FLOAT AS {c}" for c in extra.GROUPS[group])
        con.execute(f"CREATE TEMP TABLE block{group} AS SELECT item_id,{cols} FROM ({sql})")
    con.execute("CREATE TEMP TABLE ac AS FROM blockA JOIN blockC USING(item_id)")
    con.execute("DROP TABLE blockA")
    con.execute("DROP TABLE blockC")


def batches(con,name,ctx,cfg,training=None):
    base.bind(con,name,cfg,scope=ctx)
    if name=="test":
        con.execute("CREATE TEMP TABLE cohort AS SELECT request_id FROM requests")
        stats = {}
    else:
        stats = base.select_cohort(con,name,ctx[1],training=training)
    bind_ac(con,ctx[0])
    rows = con.execute("""SELECT request_id,len(items) FROM cohort LEFT JOIN candidates USING(request_id)
                          ORDER BY request_id""").fetchall()
    if any(n is None or n>100 for _,n in rows) or len(dict(rows))!=len(rows):
        raise ValueError("Пропуск, повтор или превышение бюджета")
    size = cfg["batch_size"]
    def iterate():
        for start in range(0,len(rows),size):
            part = rows[start:start+size]
            sql = base.batch_sql(con,name,part[0][0],part[-1][0],labels=name!="test")
            target = ",target" if name!="test" else ""
            query = f"""SELECT slice_id,request_id,item_id,{','.join(COLUMNS)}{target}
                FROM ({sql}) core JOIN ac USING(item_id) ORDER BY request_id,hybrid_rank"""
            yield part,query
    return stats,iterate()


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20


def matrix(cfg,name,*,training=True):
    ctx = context(cfg,name)
    folder = WORK/("training" if training else "evaluation")
    folder.mkdir(exist_ok=True,parents=True)
    path,marker = folder/(name+".parquet"),folder/(name+".json")
    key = cache.key("AC",[dependencies(cfg,ctx),training],"release","rank_features","extra_features","rank_inputs")
    if not cache.valid(marker,key,[path]):
        marker.unlink(missing_ok=True)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            dest = Path(tmp)/path.name
            with inputs.connect(tmp,cfg,ctx[1]) as con:
                stats,parts = batches(con,name,ctx,cfg,training)
                expected_queries = stats["selected_queries"]
                for i,(part,sql) in enumerate(parts):
                    if not training:
                        # Пустые списки участвуют в оценке, но не дают строк признаков.
                        expected_queries -= sum(n == 0 for _,n in part)
                    export(con,sql,Path(tmp)/f"batch_{i}.parquet")
                export(con,f"FROM read_parquet({literal(Path(tmp)/'batch_*.parquet')}) ORDER BY request_id,hybrid_rank",dest)
                parquet(con,"result",dest)
                observed = con.execute("""SELECT count(*),coalesce(sum(target),0),count(DISTINCT (request_id,item_id)),
                    count(DISTINCT request_id) FROM result""").fetchone()
                if observed!=(stats["matrix_rows"],stats["positive_pairs"],stats["matrix_rows"],expected_queries):
                    raise ValueError((observed,stats))
            dest.replace(path)
        cache.complete(marker,key,[path],stats=stats,seconds=time.monotonic()-start,rss=peak())
    return path


def training_rows(paths,kind):
    frames = []
    for path in paths:
        frame = pl.read_parquet(path)
        if frame["slice_id"].unique().to_list()!=[path.stem] or frame.select(COLUMNS).dtypes!=[pl.Float32]*57:
            raise ValueError("Некорректный срез или типы признаков")
        if kind=="ranker":
            y = pl.col("target")
            group = ["slice_id","request_id"]
            frame = frame.filter((y.max().over(group)>0)&(y.min().over(group)==0))
        frames.append(frame)
    data = pl.concat(frames,rechunk=True)
    _,groups = models.group_index(data)
    if groups[-1]+1!=data.select(pl.struct("slice_id","request_id").n_unique()).item():
        raise ValueError("Пересечение ключей временных срезов")
    return data,groups


def fit(cfg,kind,paths,folder):
    folder.mkdir(exist_ok=True,parents=True)
    marker,path = folder/(kind+".json"),folder/(kind+".cbm")
    hashes = {p.stem:digest(p) for p in paths}
    key = cache.key("train",[cfg,kind,list(hashes.items())],"release","rank_models","rank_features")
    if not cache.valid(marker,key,[path]):
        start = time.monotonic()
        marker.unlink(missing_ok=True)
        frame,groups = training_rows(paths,kind)
        params = cfg[kind]
        model = TYPES[kind](**params)
        pool = Pool(models.feature_array(frame,COLUMNS),frame["target"].to_numpy(),
                    feature_names=COLUMNS,thread_count=params["thread_count"],
                    group_id=groups if kind=="ranker" else None)
        tick = time.monotonic()
        model.fit(pool)
        elapsed = time.monotonic()-tick
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            tmp_path = Path(tmp)/path.name
            model.save_model(str(tmp_path))
            model.load_model(str(tmp_path))
            if model.feature_names_!=COLUMNS or model.tree_count_!=params["iterations"]:
                raise ValueError("Неверная схема обученной модели")
            tmp_path.replace(path)
        cache.complete(marker,key,[path],params=params,all_params=model.get_all_params(),features=COLUMNS,
                       rows=frame.height,positives=int(frame["target"].sum()),groups=int(groups[-1])+1,
                       trees=model.tree_count_,seed=model.random_seed_,matrices=hashes,fit_seconds=elapsed,
                       seconds=time.monotonic()-start,rss=peak())
    return TYPES[kind]().load_model(str(path))


def blend(left,right,lengths,cfg):
    if not len(left):
        return np.empty(0,dtype=np.float64)
    lengths = np.asarray(lengths)
    if (lengths<1).any() or (lengths>100).any() or lengths.sum()!=len(left) or len(left)!=len(right):
        raise ValueError("Неверные размеры групп")
    mask = np.arange(100)[None,:]<lengths[:,None]
    def probability(scores):
        x = np.full(mask.shape,np.nan,dtype=np.float64)
        x[mask] = scores
        return ensemble.softmax(ensemble.standardize(x),cfg["temperature"])[mask]
    a = cfg["alpha"]
    result = a*probability(left)+(1.-a)*probability(right)
    if not np.isfinite(result).all():
        raise ValueError("Неконечный score")
    return result


def score(frame,trained,cfg):
    pool = Pool(models.feature_array(frame,COLUMNS),feature_names=COLUMNS,thread_count=6)
    raw = [models.raw_scores(trained[k],k,pool) for k in TYPES]
    ids,group = models.group_index(frame)
    lengths = np.bincount(group)
    combined = blend(*raw,lengths,cfg["ensemble"])
    order = np.lexsort((-combined,group))
    models.check_permutation(order,group)
    lists = [v.tolist() for v in np.split(frame["item_id"].to_numpy()[order],lengths.cumsum()[:-1])]
    return ids,lists,(*raw,combined)
