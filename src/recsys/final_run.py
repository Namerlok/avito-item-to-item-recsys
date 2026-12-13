"""Фиксация решения, независимая оценка и подготовка финальных файлов."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from . import cache, covisit
from . import rank_features as features
from . import rank_inputs as inputs
from . import rank_models as models
from .storage import ROOT, database, digest, export, literal, parquet, settings, write_json

STORE = ROOT/"artifacts/final"
REPORT = ROOT/"reports/final"
RAW = ROOT/"data/raw"
FOLDS = (*inputs.TRAIN,"validation","holdout")


def read(path):
    return json.loads(path.read_text())


def scope(name):
    cfg = settings()
    if name not in ("holdout","test"):
        raise ValueError(name)
    directory = STORE/"test_slice" if name=="test" else ROOT/cfg["slice_root"]/name
    manifest = read(directory/"manifest.json")
    cut = 0 if name=="test" else -cfg["day_us"]
    if manifest["params"]["cut_us"]!=cut or manifest["params"]["name"]!=name:
        raise ValueError("Граница среза изменилась")
    return cut,directory,manifest,STORE/name


def freeze():
    winner = read(inputs.REPORT/"winner.json")
    info = read(inputs.REPORT/"r01a.json")
    model = models.load_model("r01a","classifier")
    if (winner["recommended"]!="r01a" or model.tree_count_!=200 or
        tuple(model.feature_names_)!=features.FEATURES or info["features"]!=model.feature_names_ or
        digest(inputs.STORE/"r01a.cbm")!=info["model_sha256"]):
        raise ValueError("Модель отличается от победителя R01")
    spec = dict(model=info,validation=winner["positive_metrics"],
                generator=read(ROOT/"reports/c01/selection.json")["generator"]["spec"],
                sources=[read(ROOT/f"reports/{family}/selection.json")["hybrid"] for family in ("b03","b04","b05")],
                graph={k:v for k,v in read(ROOT/"reports/c02/audit.json").items()
                       if k in ("depth","shift","days","max_seconds","winner")},
                tie_break=["score DESC","ready_rank ASC NULLS LAST","item_id ASC"])
    path = STORE/"freeze.json"
    if path.exists() and read(path)!=spec:
        raise ValueError("Изменилась зафиксированная конфигурация")
    write_json(path,spec)
    return spec


def accepted_configuration():
    """В чистой копии отчёт заменяет повторное раскрытие holdout при воспроизведении."""
    spec = read(REPORT/"freeze.json")
    evaluation = read(REPORT/"holdout.json")
    if (evaluation["model_sha256"]!=spec["model"]["model_sha256"] or
        evaluation["comparison_sha256"]!=digest(REPORT/"comparison.tsv") or
        tuple(spec["model"]["features"])!=features.FEATURES or
        spec["model"]["params"]!=read(inputs.REPORT/"r01a.json")["params"]):
        raise ValueError("Конфигурация переобучения отличается от оцененной модели")
    if spec["generator"]!=read(ROOT/"reports/c01/selection.json")["generator"]["spec"]:
        raise ValueError("Изменились параметры C01")
    for fixed,family in zip(spec["sources"],("b03","b04","b05"),strict=True):
        current = read(ROOT/f"reports/{family}/selection.json")["hybrid"]
        if any(fixed[k]!=current[k] for k in ("score","location","mode")):
            raise ValueError(f"Изменилась конфигурация {family}")
    chosen = read(ROOT/"reports/c02/selection.json")
    graph = dict(days=covisit.WINDOW_DAYS, max_seconds=covisit.MAX_SECONDS,
                 depth=covisit.DEPTH, shift=covisit.SHIFT,
                 winner=dict(mode="B", order="count", support=1, quota=50))
    if (spec["graph"] != graph or chosen["winner"] != graph["winner"]
            or chosen["graph"] != dict(order="count", support=1)):
        raise ValueError("Настройки графа расходятся с зафиксированной генерацией")
    if (spec["model"]["params"]["iterations"] != spec["model"]["selected_trees"]
            or spec["tie_break"] != ["score DESC","ready_rank ASC NULLS LAST","item_id ASC"]):
        raise ValueError("Изменилась конфигурация ранжирования")
    return spec


def generate(name):
    if (STORE/"freeze.json").exists():
        freeze()
    accepted_configuration()
    inputs.generation(name,scope=scope(name))


def holdout():
    from .history_experiment import METRICS, paired_interval, tsv
    from .metrics import score_query

    spec = freeze()
    marker = STORE/"holdout_evaluation.json"
    if marker.is_file():
        prior = read(marker)
        if (prior != read(REPORT/"holdout.json")
                or prior["comparison_sha256"] != digest(REPORT/"comparison.tsv")
                or prior["model_sha256"] != spec["model"]["model_sha256"]
                or prior["cut_us"] != scope("holdout")[0]):
            raise ValueError("Контрольная точка принадлежит другой модели")
        print("Использована сохранённая оценка holdout")
        return
    context = scope("holdout")
    _,directory,manifest,dest = context
    stats_path = REPORT/"holdout_positive.json"
    features.matrix("holdout",scope=context,destination=dest/"positive",report=stats_path,training=False)
    frame = pl.read_parquet(dest/"positive/matrix.parquet")
    model = models.load_model("r01a","classifier")
    pool = Pool(models.feature_array(frame,features.FEATURES),feature_names=list(features.FEATURES))
    keys,ranked = models.ordered_lists(frame,models.raw_scores(model,"classifier",pool))
    with tempfile.TemporaryDirectory(dir=dest) as tmp, inputs.connect(tmp,settings(),directory) as con:
        parquet(con,"labels",directory/"labels.parquet")
        parquet(con,"ready",dest/"c01.parquet")
        parquet(con,"hybrid",dest/"candidates.parquet")
        rows = con.execute("""WITH y AS (SELECT request_id,list(item_id) ys FROM labels GROUP BY request_id)
            SELECT request_id,q.user_id,y.ys,r.ready[:10],c.items FROM y JOIN requests q USING(request_id)
            JOIN ready r USING(request_id) JOIN hybrid c USING(request_id) ORDER BY request_id""").fetchall()
    if [r[0] for r in rows]!=keys or len(keys)!=manifest["stats"]["positives"]:
        raise ValueError("Изменился знаменатель оценки")
    results = []
    for row,items in zip(rows,ranked,strict=True):
        _,_,ys,top,original = row
        protected = set(top)
        control = top+[i for i in original if i not in protected]
        models.check_sets([control,items],[original,original])
        results.append([[score[k] for k in METRICS] for score in
                        (score_query(control,ys),score_query(items,ys))])
    values = np.asarray(results)
    means = values.mean(axis=0)
    if not np.array_equal(means[0,[2,5]],means[1,[2,5]]):
        raise ValueError("Изменился состав сотни")
    interval = paired_interval([r[1] for r in rows],values[:,1,0]-values[:,0,0],manifest["stats"]["users"])
    table = []
    for name in ("validation","holdout"):
        stats = read(inputs.REPORT/"validation.json" if name=="validation" else stats_path)
        data = (pl.read_csv(inputs.REPORT/"comparison.tsv",separator="\t").head(2).select(list(METRICS.values())).rows()
                if name=="validation" else means.tolist())
        for tag,metric in zip(("C01","R01a"),data,strict=True):
            table.append(dict(slice=name,model=tag,positive=stats["positive_requests"],targets=stats["targets"],
                              **dict(zip(METRICS.values(),metric))))
    tsv(table,REPORT/"comparison.tsv")
    checkpoint = dict(model_sha256=spec["model"]["model_sha256"],training_slices=list(inputs.TRAIN),
                      cut_us=context[0],bootstrap=interval,metrics=table[-2:],stats=read(stats_path),
                      comparison_sha256=digest(REPORT/"comparison.tsv"))
    write_json(REPORT/"holdout.json",checkpoint)
    write_json(marker,checkpoint)


def fit():
    spec = accepted_configuration()["model"]
    fold_stats = {}
    frames = []
    for name in FOLDS:
        if name in inputs.TRAIN:
            path = inputs.STORE/name/"matrix.parquet"
            stats = read(inputs.REPORT/(name+".json"))
        else:
            dest = STORE/"training"/name
            stats_path = dest/"cohort.json"
            context = scope(name) if name=="holdout" else None
            features.matrix(name,scope=context,destination=dest,report=stats_path,training=True)
            path = dest/"matrix.parquet"
            stats = read(stats_path)
        frame = pl.read_parquet(path,columns=["slice_id","request_id","target",*features.FEATURES])
        groups = frame.select(pl.struct("slice_id","request_id").n_unique()).item()
        if (frame["slice_id"].unique().to_list()!=[name] or groups!=stats["selected_queries"] or
            frame.height!=stats["matrix_rows"] or frame["target"].sum()!=stats["positive_pairs"] or
            stats["hit_requests"]!=stats["sampled_misses"]):
            raise ValueError(f"Ошибка выборки {name}")
        frames.append(frame.select(["target",*features.FEATURES]))
        fold_stats[name] = dict(rows=frame.height,groups=groups,hit_groups=stats["hit_requests"],
                                positives=stats["positive_pairs"],matrix_sha256=digest(path))
    data = pl.concat(frames,rechunk=True)
    del frames
    pool = Pool(models.feature_array(data,features.FEATURES),data["target"].to_numpy(),
                feature_names=list(features.FEATURES),thread_count=models.THREADS)
    model = CatBoostClassifier(**spec["params"])
    model.fit(pool)
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        path = Path(tmp)/"final.cbm"
        model.save_model(str(path))
        path.replace(STORE/path.name)
    write_json(REPORT/"training.json",dict(folds=fold_stats,rows=data.height,params=spec["params"],
                                          features=spec["features"],model_sha256=digest(STORE/"final.cbm")))


def test_slice(store=STORE, cfg=None):
    cfg = settings() if cfg is None else cfg
    dest = store/"test_slice"
    identity = {name+"_sha256":digest(RAW/(name+".parquet")) for name in ("history","catalog","requests_extra","requests")}
    files = [dest/(f+".parquet") for f in ("snapshot","contacts","requests")]
    signature = cache.key("test", [identity, 0], "final_run")
    marker = dest/"manifest.json"
    if cache.valid(marker, signature, files):
        return
    marker.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=store) as tmp:
        work = Path(tmp)
        stage = work/"slice"
        stage.mkdir()
        with database(work,cfg) as con:
            con.execute("SET max_temp_directory_size='12GB'")
            for table in ("history","catalog","requests_extra","requests"):
                parquet(con,table,RAW/(table+".parquet"))
            export(con,"""WITH counts AS (SELECT item_id,count(*) FILTER(WHERE event_type='view') view_count
                FROM history WHERE event_time_offset_us<0 GROUP BY item_id)
                SELECT c.*,coalesce(h.view_count,0) view_count,h.item_id IS NULL cold
                FROM catalog c LEFT JOIN counts h USING(item_id) ORDER BY item_id""",stage/"snapshot.parquet")
            export(con,"""SELECT DISTINCT user_id,item_id FROM history WHERE event_type='first_text_message'
                AND event_time_offset_us<0 ORDER BY user_id,item_id""",stage/"contacts.parquet")
            export(con,"""SELECT q.*,c.microcat_id,c.region_id,c.location_id FROM requests_extra q
                JOIN catalog c ON c.item_id=q.anchor_item_id ORDER BY request_id""",stage/"requests.parquet")
            parquet(con,"input_queries",stage/"requests.parquet")
            parquet(con,"snapshot",stage/"snapshot.parquet")
            n,unique,valid = con.execute("""SELECT count(*),count(DISTINCT request_id),
                count_if(region_id IS NOT NULL AND microcat_id IS NOT NULL AND anchor_view_offset_us<0)
                FROM input_queries""").fetchone()
            if (n,unique,valid)!=(539098,)*3 or con.execute("SELECT count(*) FROM (FROM requests EXCEPT FROM requests_extra)").fetchone()[0]:
                raise ValueError("Состав или атрибуты тестовых запросов изменились")
            items,cold = con.execute("SELECT count(*),count_if(cold) FROM snapshot").fetchone()
        cache.publish_slice(stage, dest, signature, files, params=dict(name="test",cut_us=0),identity=identity,
                                             stats=dict(requests=n,catalog_items=items,cold=cold))


def predict(out):
    import pyarrow as pa
    import pyarrow.parquet as pq

    metadata = read(REPORT/"training.json")
    path = STORE/"final.cbm"
    if digest(path)!=metadata["model_sha256"]:
        raise ValueError("Изменилась финальная модель")
    model = CatBoostClassifier().load_model(str(path))
    if model.feature_names_!=list(features.FEATURES) or model.tree_count_!=200:
        raise ValueError("Некорректная схема или число деревьев")
    context = scope("test")
    cfg = settings()
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        with inputs.connect(work,cfg,context[1]) as con:
            features.bind(con,"test",cfg,scope=context)
            con.execute("CREATE TEMP TABLE cohort AS SELECT request_id FROM requests")
            rows = con.execute("""SELECT q.request_id,len(c.items) FROM cohort q
                LEFT JOIN candidates c USING(request_id) ORDER BY q.request_id""").fetchall()
            keys = [r[0] for r in rows]
            lengths = dict(rows)
            if len(lengths)!=539098 or len(keys)!=len(lengths) or None in lengths.values():
                raise ValueError("Неполный набор запросов")
            schema = pa.schema([("request_id",pa.string()),("items",pa.list_(pa.int32()))])
            with pq.ParquetWriter(work/"top.parquet",schema,compression="zstd") as writer:
                for start in range(0,len(keys),6000):
                    batch = keys[start:start+6000]
                    sql = features.batch_sql(con,"test",batch[0],batch[-1],labels=False)
                    frame = pl.from_arrow(con.sql(sql).to_arrow_table())
                    selected = {}
                    if frame.height:
                        ids,group = models.group_index(frame)
                        if list(np.bincount(group))!=[lengths[key] for key in ids]:
                            raise ValueError("Признаки потеряли кандидата")
                        pool = Pool(models.feature_array(frame,features.FEATURES),feature_names=model.feature_names_,
                                    thread_count=models.THREADS)
                        scores = models.raw_scores(model,"classifier",pool)
                        items = frame["item_id"].to_numpy()
                        order = models.rank_order(group,items,frame["ready_rank"].to_numpy(),scores)
                        models.check_permutation(order,group)
                        ends = np.cumsum(np.bincount(group))
                        sorted_items = items[order]
                        selected = {key:sorted_items[lo:min(lo+10,hi)].tolist()
                                    for key,lo,hi in zip(ids,np.r_[0,ends[:-1]],ends,strict=True)}
                    if any(key not in selected and lengths[key] for key in batch):
                        raise ValueError("Пропуск непустой группы")
                    writer.write_table(pa.table([batch,[selected.get(key,[]) for key in batch]],schema=schema))
            parquet(con,"top_items",work/"top.parquet")
            for name,source in (("answer_extra","requests_extra"),("answer","requests")):
                # file_row_number берётся непосредственно из оригинального Parquet.
                query = f"""SELECT q.request_id,coalesce(array_to_string(t.items,' '),'') item_ids
                    FROM read_parquet({literal(RAW/(source+'.parquet'))},file_row_number=true) q
                    JOIN top_items t USING(request_id) ORDER BY q.file_row_number"""
                con.execute(f"COPY ({query}) TO {literal(work/(name+'.csv'))} (HEADER, DELIMITER ',')")
        files = [work/"answer.csv",work/"answer_extra.csv"]
        for file in files:
            prior = out/file.name
            if prior.exists() and digest(prior)!=digest(file):
                raise ValueError(f"В каталоге уже есть другой ответ: {prior}")
        for file in files:
            file.replace(out/file.name)


def read_answer(con,name,path):
    """Фиксированный диалект CSV также распознаёт пустой список в кавычках."""
    con.execute(f"""CREATE TEMP TABLE {name} AS SELECT request_id,coalesce(item_ids,'') item_ids,
        CASE WHEN coalesce(item_ids,'')='' THEN []::INT[] ELSE
        string_split(item_ids,' ')::INT[] END items
        FROM read_csv({literal(path)},auto_detect=false,header=true,delim=',',quote='"',escape='"',columns={{'request_id':'VARCHAR','item_ids':'VARCHAR'}})""")


def audit(out, *, context=None, cfg=None, report=None):
    from .eligibility import eligible_rows,query_capacity
    from .storage import record
    import pyarrow.parquet as pq

    ctx = context or scope("test")
    results = {}
    with tempfile.TemporaryDirectory(dir=ctx[3]) as tmp, inputs.connect(tmp,cfg or settings(),ctx[1]) as con:
        query_capacity(con)
        # Проверяем исходные контакты и атрибуты независимо от производного снимка.
        con.execute("CREATE OR REPLACE TEMP VIEW contacts AS SELECT DISTINCT user_id,item_id FROM events "
                    "WHERE event_time_offset_us<0 AND event_type='first_text_message'")
        parquet(con,"raw_catalog",RAW/"catalog.parquet")
        con.execute(f"""CREATE OR REPLACE TEMP VIEW requests AS SELECT q.*,s.region_id,s.microcat_id
            FROM read_parquet({literal(RAW/'requests_extra.parquet')}) q JOIN raw_catalog s ON s.item_id=q.anchor_item_id""")
        for name,source,short in (("answer_extra","requests_extra",13),("answer","requests",1)):
            path = out/(name+".csv")
            keys = pq.read_table(RAW/(source+".parquet"),columns=["request_id"]).column(0).to_pylist()
            with path.open(encoding="utf-8",newline="") as stream:
                reader = csv.reader(stream,strict=True)
                if next(reader)!=["request_id","item_ids"]:
                    raise ValueError("Неверный заголовок")
                for key,row in zip(keys,reader,strict=True):
                    if len(row)!=2 or row[0]!=key:
                        raise ValueError("Изменился ключ или порядок запросов")
            if len(set(keys))!=len(keys):
                raise ValueError("Повтор исходного ключа")
            read_answer(con,name,path)
            stats = record(con,f"""SELECT count(*) requests,sum(len(items)) positions,
                count_if(len(items)<10) short,min(len(items)) shortest,max(len(items)) longest,
                count_if(len(items)<>least(c.available,10) OR c.request_id IS NULL OR
                    len(items)<>len(list_distinct(items)) OR
                    coalesce(array_to_string(items,' '),'')<>item_ids) invalid,
                sum(list_count(list_filter(items,lambda i:i<0))) negative_positions
                FROM {name} a LEFT JOIN capacity c USING(request_id)""")
            if stats["invalid"] or stats["requests"]!=len(keys) or stats["negative_positions"]==0:
                raise ValueError(stats)
            con.execute(f"CREATE OR REPLACE TEMP TABLE published AS SELECT request_id,unnest(items) item_id FROM {name}")
            con.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
            valid = con.execute("SELECT count(*) FROM ("+eligible_rows("published",catalog="raw_catalog")+")").fetchone()[0]
            con.execute("SET disabled_optimizers=''")
            if valid!=stats["positions"]:
                raise ValueError("Недопустимая рекомендация в CSV")
            stats["cold_positions"] = con.execute("""SELECT count(*) FROM published
                JOIN snapshot USING(item_id) WHERE cold""").fetchone()[0]
            stats.update(bytes=path.stat().st_size,sha256=digest(path),short_expected=short)
            if (name=="answer" and stats["bytes"]>5_000_000) or stats["short"]!=short:
                raise ValueError(stats)
            results[name] = stats
        if con.execute("""SELECT count(*) FROM answer a LEFT JOIN answer_extra e USING(request_id)
            WHERE a.item_ids IS DISTINCT FROM e.item_ids""").fetchone()[0]:
            raise ValueError("Ответы двух файлов различаются")
        # Холодные объекты могут войти в сотню только через резерв B01.
        parquet(con,"hybrid",ctx[3]/"candidates.parquet")
        results["candidates"] = record(con,"""SELECT count(*) requests,sum(len(items)) positions,
            count_if(c.request_id IS NULL OR h.request_id IS NULL OR items IS NULL OR
                len(items)<>least(c.available,100) OR len(items)<>len(list_distinct(items))) invalid
            FROM hybrid h FULL JOIN capacity c USING(request_id)""")
        if results["candidates"]["requests"]!=539098 or results["candidates"]["invalid"]:
            raise ValueError("Нарушена длина или уникальность финальной сотни")
        parquet(con,"reserve",ctx[3]/"base.parquet")
        con.execute("""CREATE TEMP TABLE used_cold AS WITH used AS
            (SELECT DISTINCT unnest(items) item_id FROM hybrid)
            SELECT item_id FROM used JOIN snapshot USING(item_id) WHERE cold""")
        cold = record(con,"""WITH pairs AS (SELECT request_id,unnest(items) item_id FROM hybrid),
            found AS (SELECT p.* FROM pairs p SEMI JOIN used_cold USING(item_id))
            SELECT count(*) cold_positions,count(DISTINCT item_id) distinct_cold_items,
                count_if(NOT list_contains(r.item_ids,f.item_id) OR r.item_ids IS NULL) outside_reserve
            FROM found f LEFT JOIN reserve r USING(request_id)""")
        if cold["outside_reserve"]:
            raise ValueError("Холодный объект вне резерва B01")
        results["candidates"].update(cold)
    tag = "audit" if out==ROOT/"submissions" else "audit_repeat"
    write_json(report or REPORT/(tag+".json"),results)
    return results
