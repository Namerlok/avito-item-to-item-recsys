"""CPU CatBoost и проектная оценка перестановки фиксированного набора кандидатов."""

import gc
import json
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from . import cache
from . import candidate_experiment as exp
from .candidate_audit import verify
from .covisit_experiment import evaluation_inputs,open_inputs
from .history_experiment import METRICS,paired_interval,tsv
from .metrics import score_query
from .rank_features import FEATURES,GRAPH,SEED,batch_sql,bind
from .rank_inputs import REPORT,STORE,TRAIN,connect,cutoff
from .storage import ROOT,digest,export,literal,parquet,settings,write_json

CHECKPOINTS = (50,100,200)
THREADS = 12


def read_json(path):
    return json.loads(path.read_text())


def validation_data():
    cfg = settings()
    _,directory,_ = cutoff("validation",cfg)
    with tempfile.TemporaryDirectory(dir=STORE) as tmp,connect(tmp,cfg,directory) as con:
        open_inputs(con,cfg,ROOT/'artifacts/c02')
        s,_,ready,_ = evaluation_inputs(con,cfg)
        buyers = con.execute("SELECT count(DISTINCT user_id) FROM requests").fetchone()[0]
    return s,ready,buyers


def group_index(frame):
    # Строки идут по slice_id, request_id, hybrid_rank. request_id уже содержит имя среза.
    ids = frame["request_id"].to_arrow().dictionary_encode()
    index = ids.indices.to_numpy()
    if (np.diff(index)<0).any():
        raise ValueError("Разрыв группы ранжирования")
    return ids.dictionary.to_pylist(),index


def feature_array(frame,columns):
    return frame.select(columns).to_numpy(order="fortran").astype(np.float32,copy=False)


def rank_order(group,items,tie,score):
    if not np.isfinite(score).all():
        raise ValueError("Неконечный score")
    return np.lexsort((items,np.nan_to_num(tie,nan=np.inf),-score,group))


def ordered_lists(frame,score):
    ids,group = group_index(frame)
    items = frame["item_id"].to_numpy()
    order = rank_order(group,items,frame["ready_rank"].to_numpy(),score)
    boundaries = np.flatnonzero(np.diff(group))+1
    ranked = [a.tolist() for a in np.split(items[order],boundaries)]
    return ids,ranked


def check_sets(lists,original):
    if len(lists)!=len(original):
        raise ValueError("Изменилось число запросов")
    for a,b in zip(lists,original):
        if len(a)!=len(b) or len(set(a))!=len(a) or set(a)!=set(b):
            raise ValueError("Перестановка изменила сотню")


def evaluate(lists,s,original):
    check_sets(lists,original)
    values = np.asarray([[row[k] for k in METRICS] for row in
                        (score_query(l,y) for l,y in zip(lists,s.targets,strict=True))])
    return dict(zip(METRICS.values(),values.mean(axis=0))),values


def raw_scores(model,kind,pool,trees=0):
    args = dict(ntree_end=trees,thread_count=THREADS)
    if kind=="classifier":
        args["prediction_type"] = "RawFormulaVal"
    return model.predict(pool,**args)


def train_one(kind,columns,trees,tag,train,val,s,original,*,grid):
    args = dict(iterations=trees,depth=6,learning_rate=.05,random_seed=SEED,thread_count=THREADS,
                task_type="CPU",verbose=False,allow_writing_files=False)
    if kind=="ranker":
        group_label = pl.col("target")
        data = train.filter((group_label.max().over("request_id")>0)&(group_label.min().over("request_id")==0))
        _,groups = group_index(data)
        args["loss_function"] = "PairLogit"
        model = CatBoostRanker(**args)
    else:
        data,groups = train,None
        args["loss_function"] = "Logloss"
        model = CatBoostClassifier(**args)
    start = time.monotonic()
    pool = Pool(feature_array(data,columns),data["target"].to_numpy(),group_id=groups,
                feature_names=list(columns),thread_count=THREADS)
    model.fit(pool)
    seconds = time.monotonic()-start
    del pool
    valid = Pool(feature_array(val,columns),feature_names=list(columns),thread_count=THREADS)
    rows = []
    best_row,best_lists = None,None
    for end in CHECKPOINTS if grid else (trees,):
        ids,lists = ordered_lists(val,raw_scores(model,kind,valid,end))
        if ids!=s.ids:
            raise ValueError("Несовпадение запросов оценки")
        summary,_ = evaluate(lists,s,original)
        row = dict(model=tag,trees=end,**summary)
        rows.append(row)
        if best_row is None or row["NDCG@10"]>best_row["NDCG@10"]:
            best_row,best_lists = row,lists
    model.shrink(best_row["trees"])
    model.save_model(str(STORE/(tag+".cbm")))
    meta = dict(kind=kind,params=args,features=list(columns),selected_trees=best_row["trees"],
                training_rows=data.height,training_groups=data["request_id"].n_unique(),fit_seconds=seconds,
                model_sha256=digest(STORE/(tag+".cbm")),peak_process_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    write_json(REPORT/(tag+".json"),meta)
    tsv(rows,REPORT/(tag+"_grid.tsv"))
    print(tag,best_row,round(seconds,2),"s",flush=True)
    return best_row,best_lists


def diagnostics(s,ready,reference,lists,baseline,winner,buyers):
    delta = winner[:,0]-baseline[:,0]
    gained,lost,graph = 0,0,0
    for y,a,b,prior in zip(s.targets,reference,lists,ready):
        left,right = y.intersection(a[:10]),y.intersection(b[:10])
        gained += len(right-left)
        lost += len(left-right)
        graph += len((right-left)-set(prior))
    stats = dict(improved=int((delta>0).sum()),worse=int((delta<0).sum()),equal=int((delta==0).sum()),
                 gained=gained,lost=lost,graph_only_gained=graph,
                 bootstrap=paired_interval(s.users,delta,buyers))
    rows = []
    for segment in ("new","known","empty_history","group_gt_100000"):
        for tag,pred in (("control",reference),("model",lists)):
            vals = []
            n_targets = 0
            for i,(items,y,hist) in enumerate(zip(pred,s.targets,s.known)):
                if segment in ("new","known"):
                    y = y-hist if segment=="new" else hist
                elif not s.dims[segment][i]:
                    continue
                if y:
                    v = score_query(items,y)
                    vals.append([v[k] for k in METRICS])
                    n_targets += len(y)
            rows.append(dict(segment=segment,variant=tag,queries=len(vals),targets=n_targets,
                             **dict(zip(METRICS.values(),np.mean(vals,axis=0)))))
    tsv(rows,REPORT/"segments.tsv")
    write_json(REPORT/"diagnostics.json",stats)


def fit():
    train = pl.concat([pl.read_parquet(STORE/n/"matrix.parquet") for n in TRAIN],rechunk=True)
    val = pl.read_parquet(STORE/"validation/matrix.parquet")
    s,ready,buyers = validation_data()
    ids,group = group_index(val)
    if ids!=s.ids:
        raise ValueError("Другие группы validation")
    original = [a.tolist() for a in np.split(val["item_id"].to_numpy(),np.flatnonzero(np.diff(group))+1)]
    reference = [a[:10]+[i for i in b if i not in set(a[:10])] for a,b in zip(ready,original)]
    control,base = evaluate(reference,s,original)
    expected = read_json(ROOT/"reports/c02/full_audit.json")["positive_metrics"]
    for k in METRICS.values():
        np.testing.assert_allclose(control[k],expected[k],atol=1e-12,rtol=0)
    rows = [dict(model="control",trees=0,**control)]
    outcomes = {}
    for kind in ("classifier","ranker"):
        tag = "r01a" if kind=="classifier" else "r01b"
        row,lists = train_one(kind,FEATURES,CHECKPOINTS[-1],tag,train,val,s,original,grid=True)
        rows.append(row)
        outcomes[tag] = lists
        gc.collect()
    best = max(rows[1:],key=lambda row:row["NDCG@10"])
    tag = best["model"]
    kind = "classifier" if tag=="r01a" else "ranker"
    ablated,ab_lists = train_one(kind,[k for k in FEATURES if k not in GRAPH],best["trees"],"ablation",
                                  train,val,s,original,grid=False)
    rows.append(ablated)
    winner = best
    if ablated["NDCG@10"]>best["NDCG@10"]:
        winner = ablated
        outcomes["ablation"] = ab_lists
    for row in rows:
        for metric in ("Recall@100","OracleNDCG@10"):
            if row[metric]!=control[metric]:
                raise ValueError("Нарушена инвариантность состава сотни")
    tag = winner["model"]
    scores,values = evaluate(outcomes[tag],s,original)
    diagnostics(s,ready,reference,outcomes[tag],base,values,buyers)
    tsv(rows,REPORT/"comparison.tsv")
    write_json(REPORT/"winner.json",dict(learned=tag,full_feature_winner=best["model"],trees=winner["trees"],kind=kind,
        recommended=tag if winner["NDCG@10"]>control["NDCG@10"] else "control",positive_metrics=scores))


def load_model(tag,kind):
    model = CatBoostClassifier() if kind=="classifier" else CatBoostRanker()
    model.load_model(str(STORE/(tag+".cbm")))
    return model


def check_permutation(order,groups):
    if (len(order)!=len(groups) or not np.array_equal(groups[order],groups)
            or not np.all(np.bincount(order,minlength=len(groups))==1)):
        raise ValueError("Нарушена перестановка исходных позиций внутри запроса")


def infer():
    cfg = settings()
    _,directory,_ = cutoff("validation",cfg)
    decision = read_json(REPORT/"winner.json")
    tag,kind = decision["learned"],decision["kind"]
    metadata = read_json(REPORT/(tag+".json"))
    if metadata["model_sha256"]!=digest(STORE/(tag+".cbm")):
        raise ValueError("Изменился победитель")
    model,reloaded = (load_model(tag,kind) for _ in range(2))
    others = []
    for other in ("r01a","r01b","ablation"):
        if other!=tag:
            info = read_json(REPORT/(other+".json"))
            others.append((load_model(other,info["kind"]),info))
    dest = STORE/"inference"
    dest.mkdir(exist_ok=True)
    sources = [directory/(f+".parquet") for f in ("requests","contacts","snapshot")]
    sources += [ROOT/"artifacts"/f for f in ("c02/validation.parquet","c02/features.parquet",
                "b02/history.parquet","popularity/sources.parquet","popularity/items.parquet",
                "popularity/preferred.parquet")]
    sources.append(ROOT/"artifacts/popularity"/(exp.selection("c01")["ranking"]["variant"]+".parquet"))
    sources.extend(STORE/(name+".cbm") for name in ("r01a","r01b","ablation"))
    identity = cache.key("infer", [cfg, decision, metadata, [digest(p) for p in sources]],
                         "rank_features", "rank_models", "rank_inputs")
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        work = Path(tmp)
        with connect(work,cfg,directory) as con:
            bind(con,"validation",cfg)
            con.execute("CREATE TEMP TABLE cohort AS SELECT request_id FROM requests")
            ids = [row[0] for row in con.execute("FROM cohort ORDER BY request_id").fetchall()]
            batch_size = 6000
            started = time.monotonic()
            timings = []
            parts = []
            for i in range(0,len(ids),batch_size):
                path = dest/f"part_{i:06}.parquet"
                timing_file = path.with_suffix(".json")
                parts.append(path)
                marker = path.with_suffix(".done.json")
                signature = cache.fingerprint([identity, i, batch_size])
                if cache.valid(marker, signature, [path, timing_file]):
                    timings.append(read_json(timing_file))
                    continue
                batch_start = time.monotonic()
                batch = ids[i:i+batch_size]
                sql = batch_sql(con,"validation",batch[0],batch[-1],labels=False)
                frame = pl.from_arrow(con.sql(sql).to_arrow_table())
                keys,groups = group_index(frame)
                if keys!=batch:
                    raise ValueError("Пропуск запроса в партии")
                data = Pool(feature_array(frame,metadata["features"]),feature_names=metadata["features"],thread_count=THREADS)
                items = frame["item_id"].to_numpy()
                tie = frame["ready_rank"].to_numpy()
                stamp = time.monotonic()
                order = rank_order(groups,items,tie,raw_scores(model,kind,data))
                first = time.monotonic()
                repeat = rank_order(groups,items,tie,raw_scores(reloaded,kind,data))
                second = time.monotonic()
                if not np.array_equal(order,repeat):
                    raise ValueError("Порядок после загрузки модели изменился")
                # Проверяем каждую реально полученную перестановку по всем запросам.
                # Для контрольной десятки приоритет задаёт ready_rank, хвост берём по hybrid_rank.
                control_key = np.where(tie<=10,tie,10+frame["hybrid_rank"].to_numpy())
                check_permutation(np.lexsort((control_key,groups)),groups)
                check_permutation(order,groups)
                for other_model,info in others:
                    other_data = data if info["features"]==metadata["features"] else Pool(
                        feature_array(frame,info["features"]),feature_names=info["features"],thread_count=THREADS)
                    other_score = raw_scores(other_model,info["kind"],other_data)
                    check_permutation(rank_order(groups,items,tie,other_score),groups)
                    del other_data
                ends = np.append(0,np.cumsum(np.bincount(groups))).astype(np.int32)
                ranked = pa.ListArray.from_arrays(ends,pa.array(items[order],type=pa.int32()))
                pq.write_table(pa.table(dict(request_id=keys,items=ranked)),work/path.name,compression="zstd")
                (work/path.name).replace(path)
                timing = dict(features_and_pool_s=stamp-batch_start,winner_score_and_sort_s=first-stamp,
                              reload_score_and_sort_s=second-first,other_checks_and_write_s=time.monotonic()-second)
                write_json(timing_file,timing)
                cache.complete(marker, signature, [path, timing_file])
                timings.append(timing)
                del data,frame
            predict_seconds = time.monotonic()-started
            result = work/"validation.parquet"
            files = ",".join(map(literal, parts))
            export(con,f"FROM read_parquet([{files}]) ORDER BY request_id",result)
            parquet(con,"result",result)
            errors = con.execute("""SELECT count(*) FROM result r FULL JOIN candidates c USING(request_id)
                WHERE list_sort(c.items) IS DISTINCT FROM list_sort(r.items)""").fetchone()[0]
            if errors:
                raise ValueError(f"Изменилась сотня в {errors} запросах")
        with connect(work,cfg,directory) as con:
            open_inputs(con,cfg,ROOT/'artifacts/c02')
            s,_,_,_ = evaluation_inputs(con,cfg)
            parquet(con,"result",result)
            fast = [r[0] for r in con.execute("SELECT items FROM result SEMI JOIN fast USING(request_id) ORDER BY request_id").fetchall()]
            ref = exp.scores(fast,s)[0]
            for metric in METRICS.values():
                np.testing.assert_allclose(ref[metric],decision["positive_metrics"][metric],atol=1e-12,rtol=0)
            stats = verify(con,result,s,ref,True)
        result.replace(STORE/"ranked_validation.parquet")
    stats.update(model=tag,model_sha256=metadata["model_sha256"],output_sha256=digest(STORE/"ranked_validation.parquet"),
                 changed_sets=errors,reload_mismatches=0,batch_requests=batch_size,
                 full_permutation_queries={m:len(ids) for m in ("control","r01a","r01b","ablation")},
                 feature_predict_repeat_seconds=predict_seconds,
                 all_batch_seconds={k:sum(r[k] for r in timings) for k in timings[0]})
    write_json(REPORT/"audit.json",stats)
    for path in parts:
        path.with_suffix(".done.json").unlink()
        path.with_suffix(".json").unlink()
        path.unlink()
