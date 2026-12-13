"""Сравнение источников и семейств B02 на одной фиксированной validation."""

from dataclasses import asdict, dataclass
import json

import numpy as np
import polars as pl

from .eligibility import eligible_rows, query_capacity
from .evaluation import interval
from .metrics import discounts, score_query
from .storage import ROOT, export, parquet, record
from .storage import write_json
from .user_history import HALF_LIVES, QUOTAS, WEIGHTS, Ranking, lists_sql

METRICS = {"ndcg":"NDCG@10","recall_top":"Recall@10","recall_candidates":"Recall@100",
           "hit_top":"HitRate@10","hit_candidates":"HitRate@100","oracle":"OracleNDCG@10"}


def frame(con, sql):
    return pl.from_arrow(con.sql(sql).to_arrow_table())


def tsv(rows, path):
    pl.DataFrame(rows).write_csv(path,separator="\t")


def load_targets(con):
    return {q:set(ids) for q,ids in con.execute("""
        SELECT request_id,list(item_id) FROM labels GROUP BY request_id ORDER BY request_id""").fetchall()}


@dataclass
class Results:
    values: np.ndarray
    hits: list


def measure(con, query, targets):
    """Расчёт на положительных запросах после формирования упорядоченных списков."""
    values, hits = [], []
    expected = iter(sorted(targets))
    for batch in con.sql(f"SELECT * FROM ({query}) ORDER BY request_id").to_arrow_reader(512):
        for row in batch.to_pylist():
            q, items = row["request_id"], row["item_ids"]
            if q != next(expected):
                raise ValueError("Разные множества оцениваемых запросов")
            target = targets[q]
            metrics = score_query(items,target)
            values.append([metrics[k] for k in METRICS])
            hits.append(target.intersection(items))
    if len(values)!=len(targets):
        raise ValueError("Пропущены положительные запросы")
    return Results(np.asarray(values),hits)


def comparison(name, mode, ranking, quota, res, base, n_all):
    means=res.values.mean(axis=0)
    ref=base.values.mean(axis=0)
    delta=res.values[:,0]-base.values[:,0]
    row=dict(variant=name,mode=mode,ranking=ranking,quota=quota,positive_queries=len(delta),
             improved=int((delta>0).sum()),worse=int((delta<0).sum()),same=int((delta==0).sum()),
             same_all=int(n_all-np.count_nonzero(delta)),
             new_pairs=sum(len(a-b) for a,b in zip(res.hits,base.hits)),
             lost_pairs=sum(len(b-a) for a,b in zip(res.hits,base.hits)))
    for i,metric in enumerate(METRICS.values()):
        row[metric]=means[i]
        row["delta_"+metric]=means[i]-ref[i]
        row["relative_pct_"+metric]=100*(means[i]-ref[i])/ref[i]
    return row


def prepare_fast(con):
    con.execute("""CREATE OR REPLACE TEMP TABLE positive_ids AS SELECT DISTINCT request_id FROM labels""")
    con.execute("""CREATE OR REPLACE TEMP TABLE fast_features AS FROM personal_features
        SEMI JOIN positive_ids USING(request_id)""")
    con.execute("""CREATE OR REPLACE TEMP TABLE fast_base AS FROM b01 SEMI JOIN positive_ids USING(request_id)""")


def target_evidence(con):
    return frame(con,"""SELECT y.request_id,y.item_id,coalesce(h.view_rows,0)>0 viewed,
        coalesce(h.has_favorite,false) favorite,h.last_age_us,
        list_contains(b.item_ids,y.item_id) in_base FROM labels y
        LEFT JOIN fast_features h USING(request_id,item_id) JOIN fast_base b USING(request_id)
        ORDER BY y.request_id,y.item_id""")


def diagnostics(con, out, targets):
    con.execute("""CREATE OR REPLACE TEMP TABLE sizes AS SELECT q.request_id,
        count(h.item_id)::INT n FROM requests q LEFT JOIN personal_features h USING(request_id)
        GROUP BY q.request_id""")
    rows=[]
    for scope,relation in (("all","sizes"),("positive","sizes SEMI JOIN positive_ids USING(request_id)")):
        row=record(con,f"""SELECT count(*) queries,sum(n)::BIGINT pairs,count_if(n=0) empty,
            count_if(n>0) nonempty,count_if(n>=10) at_least_10,count_if(n>=100) at_least_100,
            avg(n) mean,median(n) p50,quantile_cont(n,.75) p75,quantile_cont(n,.9) p90,
            quantile_cont(n,.95) p95,quantile_cont(n,.99) p99,max(n) maximum FROM {relation}""")
        for key in ("empty","nonempty","at_least_10","at_least_100"):
            row[key+"_share"]=row[key]/row["queries"]
        rows.append(dict(scope=scope,**row))
    tsv(rows,out/"sizes.tsv")
    evidence=target_evidence(con)
    evidence=evidence.with_columns((pl.col("viewed")|pl.col("favorite")).alias("history"))
    evidence=evidence.with_columns((pl.col("history")|pl.col("in_base")).alias("union"))
    by_q=evidence.group_by("request_id").agg(pl.len().alias("n"),pl.col("viewed","favorite","history","in_base","union").sum())
    weights=np.r_[0,np.cumsum(discounts(10))]
    counts=by_q["n"].to_numpy()
    potential=[]
    for col in ("viewed","favorite","history","in_base","union"):
        h=by_q[col].to_numpy()
        potential.append(dict(source=col,queries=len(counts),pairs=int(h.sum()),pair_share=h.sum()/counts.sum(),
                        recall=(h/counts).mean(),hit_rate=(h>0).mean(),
                        oracle=(weights[np.minimum(10,h)]/weights[np.minimum(10,counts)]).mean()))
    tsv(potential,out/"potential.tsv")
    pair_table=evidence.group_by("history","in_base").len().sort("history","in_base")
    pair_table.with_columns((pl.col("len")/evidence.height).alias("share")).write_csv(out/"overlap.tsv",separator="\t")
    history=by_q["history"].to_numpy()>0
    base=by_q["in_base"].to_numpy()>0
    write_json(out/"query_overlap.json",dict(history_only=int((history&~base).sum()),
               b01_only=int((base&~history).sum()),both=int((history&base).sum()),
               neither=int((~history&~base).sum()),positive=len(targets)))
    return rows[0]["queries"]


def choose(rows, metric):
    # При точном равенстве — следующие критерии, затем первый проверенный вариант.
    tie=["Recall@100","NDCG@10","OracleNDCG@10"]
    keys=[metric]+[k for k in tie if k!=metric]
    return max(rows,key=lambda r:tuple(r[k] for k in keys))


def compare(con,out,cfg):
    prepare_fast(con)
    targets=load_targets(con)
    n_all=diagnostics(con,out,targets)
    ref=measure(con,"FROM fast_base",targets)
    control=pl.read_csv(ROOT/cfg["report_dir"]/"metrics.tsv",separator="\t").filter(pl.col("scope")=="positive")
    expected=dict(zip(control["metric"],control["value"]))
    np.testing.assert_allclose(ref.values.mean(axis=0),[expected[k] for k in METRICS.values()],rtol=1e-12)
    rows=[comparison("B01","control","B01",0,ref,ref,n_all)]
    rankings=[Ranking(kind) for kind in ("recency","frequency","favorites")]
    rankings += [Ranking("decay",h,w) for h in HALF_LIVES for w in WEIGHTS]
    ranking_by_name={r.name:r for r in rankings}

    def run(name,ranking,quota):
        for mode,fill in (("source",False),("hybrid",True)):
            sql=lists_sql("fast_base","ranked",quota,100,fill=fill)
            result=measure(con,sql,targets)
            rows.append(comparison(name,mode,ranking.name,quota,result,ref,n_all))

    for r in rankings:
        con.execute("CREATE OR REPLACE TEMP TABLE ranked AS "+r.personal_sql("fast_features",100))
        run(r.name,r,100)
    leader=choose([row for row in rows if row["mode"]=="hybrid"],"Recall@100")
    selected=ranking_by_name[leader["ranking"]]
    con.execute("CREATE OR REPLACE TEMP TABLE ranked AS "+selected.personal_sql("fast_features",100))
    for quota in QUOTAS:
        run(f"quota_{quota}",selected,quota)
    hybrids=[r for r in rows if r["mode"]=="hybrid"]
    winners={}
    for metric in ("Recall@100","NDCG@10","OracleNDCG@10"):
        row=choose(hybrids,metric)
        winners[metric]=dict(variant=row["variant"],ranking=asdict(ranking_by_name[row["ranking"]]),quota=row["quota"],
                             tied=[r["variant"] for r in hybrids if r[metric]==row[metric]])
    tsv(rows,out/"comparison.tsv")
    write_json(out/"selection.json",dict(quota_ranking=selected.name,winners=winners))


def audit_lists(con,ranking,quota,k,batches):
    """Независимо проверяет порядок личного префикса, порядок и полноту хвоста."""
    ids=record(con,"""SELECT count(*) n,count(DISTINCT request_id) unique_ids,
        (SELECT count(*) FROM (FROM requests ANTI JOIN predictions USING(request_id))) missing,
        (SELECT count(*) FROM (FROM predictions ANTI JOIN requests USING(request_id))) extra FROM predictions""")
    if ids["n"]!=ids["unique_ids"] or ids["missing"] or ids["extra"]:
        raise ValueError(f"Ошибки покрытия запросов: {ids}")
    where="WHERE view_rows>0" if ranking.kind in ("recency","frequency") else ""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE reference_prefix AS
        WITH ordered AS (SELECT request_id,item_id,row_number() OVER
            (PARTITION BY request_id ORDER BY {ranking.order()}) pos FROM personal_features {where}
            QUALIFY pos<={quota})
        SELECT request_id,list(item_id ORDER BY pos) prefix FROM ordered GROUP BY request_id""")
    errors=con.execute(f"""WITH lists AS (
        SELECT p.item_ids,b.item_ids pop,coalesce(h.prefix,[]::INTEGER[]) prefix,c.available
        FROM predictions p JOIN b01 b USING(request_id) JOIN capacity c USING(request_id)
        LEFT JOIN reference_prefix h USING(request_id)), positions AS (
        SELECT *,list_transform(item_ids[len(prefix)+1:], lambda x: list_position(pop,x)) tail FROM lists)
        SELECT count(*) FROM positions WHERE item_ids IS NULL OR len(item_ids)<>least({k},available)
          OR len(item_ids)<>len(list_distinct(item_ids)) OR item_ids[:len(prefix)]<>prefix
          OR len(tail)<>len(list_distinct(tail)) OR tail<>list_sort(tail)
          OR (len(tail)>0 AND list_last(tail)<>len(tail)+len(list_intersect(prefix,pop[:list_last(tail)])))""").fetchone()[0]
    if errors:
        raise ValueError(f"Ошибки длины, дублей или порядка: {errors}")
    con.execute("""CREATE OR REPLACE TEMP TABLE used_catalog AS SELECT s.* FROM snapshot s
        SEMI JOIN (SELECT DISTINCT unnest(item_ids) item_id FROM predictions) p USING(item_id)""")
    for idx in range(batches):
        con.execute(f"""CREATE OR REPLACE TEMP TABLE entries AS SELECT request_id,unnest(item_ids) item_id
            FROM predictions WHERE hash(request_id)%{batches}={idx}""")
        passed=eligible_rows("entries",catalog="used_catalog")
        if con.execute(f"SELECT (SELECT count(*) FROM entries)<>(SELECT count(*) FROM ({passed}))").fetchone()[0]:
            raise ValueError("Недопустимый кандидат при полном аудите")
    return record(con,f"""SELECT count(*) requests,sum(len(item_ids))::BIGINT positions,
        count_if(len(item_ids)={k}) full_k,count_if(len(item_ids)>=10) full_ten,
        min(len(item_ids)) shortest,(SELECT count(*) FROM used_catalog) unique_items FROM predictions""")


def paired_interval(user_ids, differences, all_users, seed=20261210, repetitions=1000):
    """Точное кластерное ресемплирование, нулевые кластеры объединены для скорости."""
    contributing, group=np.unique(user_ids,return_inverse=True)
    sizes=np.bincount(group)
    totals=np.bincount(group,weights=differences)
    rng=np.random.default_rng(seed)
    estimates=[]
    for _ in range(repetitions):
        m=rng.binomial(all_users,len(contributing)/all_users)
        drawn=rng.integers(len(contributing),size=m)
        if m:
            estimates.append(totals[drawn].sum()/sizes[drawn].sum())
    lo,hi=np.quantile(estimates,[.025,.975])
    return dict(delta=float(np.mean(differences)),lo=float(lo),hi=float(hi),
                buyers=all_users,contributing_buyers=len(contributing),seed=seed,repetitions=len(estimates))


def dimensions(con,cfg):
    data=frame(con,"""WITH sizes AS (SELECT request_id,count(*) n,bool_or(has_favorite) has_fav,
        min(last_age_us) age FROM personal_features GROUP BY request_id)
        SELECT q.request_id,q.user_id,q.microcat_id,q.past_events,c.group_size,
        coalesce(h.n,0) hist_size,coalesce(h.has_fav,false) has_fav,h.age
        FROM requests q JOIN capacity c USING(request_id) LEFT JOIN sizes h USING(request_id)
        ORDER BY request_id""")
    return data.with_columns(interval("group_size",cfg["group_size_edges"]).alias("group_bin"),
        interval("past_events",cfg["activity_edges"]).alias("activity_bin"),
        interval("hist_size",[1,5,10,30,100]).alias("history_bin"),
        pl.when(pl.col("age").is_null()).then(pl.lit("none")).otherwise(
            interval("age",[h*cfg["hour_us"] for h in (1,6,24,72,168)])).alias("nearest_age_us"))


def segments(result,ref,targets,dim,variant):
    names=["microcat_id","group_bin","activity_bin","history_bin","has_fav","nearest_age_us"]
    data=pl.DataFrame(dict(request_id=sorted(targets),base_ndcg=ref.values[:,0],ndcg=result.values[:,0],
                          base_recall=ref.values[:,2],recall=result.values[:,2]))
    all_queries=dim.join(data,on="request_id",how="left")
    groups=[]
    for name in names:
        agg=all_queries.group_by(name).agg(pl.len().alias("requests"),pl.col("ndcg").count().alias("positive"),
               pl.col("ndcg","base_ndcg","recall","base_recall").mean()).sort(name)
        for row in agg.to_dicts():
            groups.append(dict(variant=variant,dimension=name,segment=str(row.pop(name)),**row))
    return groups


def target_age(con,evidence,variant,hour):
    """Разбивает сами релевантные пары по давности кандидата, сохраняя исходные позиции."""
    pairs=evidence.with_columns(pl.when(pl.col("last_age_us").is_null()).then(pl.lit("no_history"))
        .otherwise(interval("last_age_us",[x*hour for x in (1,6,24,72,168)])).alias("age_us"))
    by_age=pairs.group_by("request_id","age_us").agg(pl.col("item_id"))
    lists={q:(a,b) for q,a,b in con.execute("""SELECT b.request_id,b.item_ids,p.item_ids FROM fast_base b
            JOIN predictions p USING(request_id)""").fetchall()}
    rows=[]
    for q,age,items in by_age.iter_rows():
        a,b=lists[q]
        left=score_query(a,items)
        right=score_query(b,items)
        rows.append(dict(variant=variant,age_us=age,pairs=len(items),base_ndcg=left["ndcg"],
                   ndcg=right["ndcg"],base_recall=left["recall_candidates"],recall=right["recall_candidates"]))
    return pl.DataFrame(rows).group_by("variant","age_us").agg(pl.len().alias("positive_queries"),
        pl.col("pairs").sum(),pl.col("base_ndcg","ndcg","base_recall","recall").mean()).sort("age_us").to_dicts()


def audit(con,work,artifacts,reports,directory,cfg):
    selection=json.loads((reports/"selection.json").read_text())["winners"]
    winners={v["variant"]:v for v in selection.values()}
    query_capacity(con)
    audited={}
    for name,spec in winners.items():
        rank=Ranking(**spec["ranking"])
        con.execute("CREATE OR REPLACE TEMP TABLE ranked AS "+rank.personal_sql("personal_features",spec["quota"]))
        result=work/(name+".parquet")
        export(con,lists_sql("b01","ranked",spec["quota"],100)+" ORDER BY request_id",result)
        parquet(con,"predictions",result)
        audited[name]=audit_lists(con,rank,spec["quota"],100,cfg["batches"])
        audited[name]["bytes"]=result.stat().st_size
    # Генерация всех победителей завершена; теперь подключаем разметку.
    parquet(con,"labels",directory/"labels.parquet")
    prepare_fast(con)
    targets=load_targets(con)
    ref=measure(con,"FROM fast_base",targets)
    dim=dimensions(con,cfg)
    pos_dim=dim.filter(pl.col("request_id").is_in(sorted(targets))).sort("request_id")
    user_ids=pos_dim["user_id"].to_numpy()
    n_users=dim["user_id"].n_unique()
    n_user_queries=dim.filter(pl.col("user_id").is_in(np.unique(user_ids).tolist())).height
    evidence=target_evidence(con)
    cmp=pl.read_csv(reports/"comparison.tsv",separator="\t")
    segs,ages,means,intervals=[],[],[],[]
    for name in winners:
        path=work/(name+".parquet")
        parquet(con,"predictions",path)
        result=measure(con,"FROM predictions SEMI JOIN positive_ids USING(request_id)",targets)
        fast=cmp.filter((pl.col("variant")==name)&(pl.col("mode")=="hybrid")).row(0,named=True)
        for idx,key in enumerate(METRICS.values()):
            value=float(result.values[:,idx].mean())
            if not np.isclose(value,fast[key],atol=1e-14,rtol=0):
                raise ValueError(f"Быстрый и полный расчёты различаются: {name}, {key}")
            means.append(dict(variant=name,scope="positive",metric=key,queries=len(targets),value=value))
            if key in ("NDCG@10","Recall@100"):
                for scope,n in (("all",dim.height),("positive_users",n_user_queries)):
                    means.append(dict(variant=name,scope=scope,metric=key,queries=n,value=value*len(targets)/n))
                if selection[key]["variant"]==name:
                    intervals.append(dict(variant=name,metric=key,**paired_interval(
                        user_ids,result.values[:,idx]-ref.values[:,idx],n_users)))
        segs.extend(segments(result,ref,targets,dim,name))
        ages.extend(target_age(con,evidence,name,cfg["hour_us"]))
    for name in winners:
        (work/(name+".parquet")).replace(artifacts/(name+".parquet"))
    tsv(segs,work/"segments.tsv")
    tsv(ages,work/"target_age.tsv")
    tsv(means,work/"full_metrics.tsv")
    tsv(intervals,work/"bootstrap.tsv")
    write_json(work/"audit.json",audited)
