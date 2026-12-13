"""Оценка добавочного покрытия графа относительно сохранённых сотен C01."""

import numpy as np

from . import candidate_experiment as exp
from .candidate_audit import verify
from .covisit import hybrid, prepare_seeds, proposals, rank_candidates, select_edges
from .fusion import reorder
from .history_experiment import METRICS, paired_interval, tsv
from .storage import ROOT, digest, export, literal, parquet, record, write_json
from .user_history import Ranking


def open_inputs(con,cfg,store):
    chosen = exp.selection("c01")
    for role,table in (("generator","c01"),("ranking","ready")):
        path = ROOT/"artifacts/popularity"/(chosen[role]["variant"]+".parquet")
        parquet(con,table,path)
    parquet(con,"neighbors",store/"graph.parquet")
    parquet(con,"events",ROOT/cfg["history_path"])


def evaluation_inputs(con,cfg):
    exp.setup(con,cfg,ROOT/"artifacts/popularity")
    s = exp.sample(con)
    parquet(con,"old_sources",ROOT/"artifacts/popularity/sources.parquet")
    rows = con.execute("""SELECT q.request_id,g.items,r.items,list_concat(z.h,z.v,z.m,z.l)
        FROM fast q JOIN c01 g USING(request_id) JOIN ready r USING(request_id)
        JOIN old_sources z USING(request_id) ORDER BY q.request_id""").fetchall()
    ids,generator,ready,sources = map(list,zip(*rows))
    if ids!=s.ids or any(set(g)!=set(r) for g,r in zip(generator,ready)):
        raise ValueError("Разные запросы или состав контрольных сотен")
    sets = {"outside_union":[],"lost_in_merge":[],"hard_remaining":[]}
    for y,src,p,g,hard in zip(s.targets,sources,s.p,generator,s.missed,strict=True):
        union = set(src).union(p)
        if not set(g)<=union:
            raise ValueError("Объект C01 вне исходных сотен")
        sets["outside_union"].append(y-union)
        sets["lost_in_merge"].append((y & union)-set(g))
        sets["hard_remaining"].append(hard-set(g))
    counts = [sum(map(len,part)) for part in sets.values()]
    if counts!=[6254,974,6889]:
        raise ValueError(f"Изменилась принадлежность целевых пар: {counts}")
    controls = exp.selection("c01")
    for role,lists in (("generator",generator),("ranking",ready)):
        row,_ = exp.scores(lists,s)
        for metric in METRICS.values():
            np.testing.assert_allclose(row[metric],controls[role][metric],atol=1e-12,rtol=0)
    return s,generator,ready,sets


def distribution(sizes):
    n = np.asarray(sizes)
    return dict(queries=len(n),nonempty=int((n>0).sum()),coverage=float((n>0).mean()),
                mean=float(n.mean()),**{name:int(v) for name,v in zip(("min","p50","p75","p90","p95","p99","max"),
                                      np.quantile(n,[0,.5,.75,.9,.95,.99,1],method="inverted_cdf"))})


def summarize(lists,s,base,sets):
    row,values = exp.scores(lists,s)
    for k in ("new_vs_b02","lost_vs_b02","from_7564"):
        row.pop(k)
    gained,lost = 0,0
    for target,items,old in zip(s.targets,lists,base,strict=True):
        hits = target.intersection(items)
        ref = target.intersection(old)
        gained += len(hits-ref)
        lost += len(ref-hits)
    row.update(new_vs_c01=gained,lost_vs_c01=lost)
    for name,pairs in sets.items():
        row[name] = sum(len(y.intersection(l)) for y,l in zip(pairs,lists))
    for segment in ("group_gt_100000","empty_history"):
        mask = s.dims[segment]
        row[segment+"_recall"] = values[mask,2].mean()
        row[segment+"_queries"] = sum(mask)
    return row,values


def fast_source(con,mode,s):
    proposals(con,mode)
    sql = rank_candidates(con,mode)
    rows = con.execute(f"""SELECT request_id,item_id,c02_rank,n_ab,singleton_seeds,supporting_seeds
        FROM ({sql}) ORDER BY request_id,c02_rank""").fetchall()
    lists = {q:[] for q in s.ids}
    target = dict(zip(s.ids,s.targets))
    sizes = dict.fromkeys(s.ids,0)
    single = dict(hit_pairs=0,all_one=0,any_one=0,edges=0,single_edges=0)
    for q,item,rank,support,ones,seeds in rows:
        sizes[q] += 1
        if rank<=100:
            lists[q].append(item)
            if item in target[q]:
                single["hit_pairs"] += 1
                single["all_one"] += support==1
                single["any_one"] += ones>0
                single["edges"] += seeds
                single["single_edges"] += ones
    for key in ("all_one","any_one"):
        single[key+"_fraction"] = single[key]/single["hit_pairs"] if single["hit_pairs"] else None
    single["single_edge_fraction"] = single["single_edges"]/single["edges"] if single["edges"] else None
    source = list(lists.values())
    return source,distribution(list(sizes.values())),single


def compare(con,cfg,report,cut):
    s,base,ready,sets = evaluation_inputs(con,cfg)
    prepare_seeds(con,"fast",cut)
    rows,dist,singles = [],[],[]
    base_row,_ = summarize(base,s,base,sets)
    ready_row,_ = summarize(ready,s,base,sets)
    rows.append(dict(mode="C01",order="control",support=0,quota=0,**base_row,
                     ndcg72=ready_row["NDCG@10"],ndcg_fixed=ready_row["NDCG@10"]))
    def grid(mode,order,support):
        select_edges(con,order,support)
        source,uncapped,single = fast_source(con,mode,s)
        tag = dict(mode=mode,order=order,support=support)
        dist.extend([dict(**tag,scope="positive",stage="eligible",**uncapped),
                     dict(**tag,scope="positive",stage="top100",**distribution(list(map(len,source))))])
        singles.append(dict(**tag,**single))
        row,_ = summarize(source,s,base,sets)
        rows.append(dict(**tag,quota=-1,**row,ndcg72=None,ndcg_fixed=None))
        for quota in (10,25,50):
            lists = [hybrid(g,r,src,quota) for g,r,src in zip(base,ready,source)]
            row,_ = summarize(lists,s,base,sets)
            personal = [reorder(l,h) for l,h in zip(lists,s.h72)]
            ndcg = exp.scores(personal,s)[0]["NDCG@10"]
            if any(l[:10]!=r[:10] for l,r in zip(lists,ready)):
                raise ValueError("Изменилась защищённая десятка")
            np.testing.assert_allclose(row["NDCG@10"],ready_row["NDCG@10"],atol=1e-12,rtol=0)
            rows.append(dict(**tag,quota=quota,**row,ndcg72=ndcg,ndcg_fixed=row["NDCG@10"]))
    def best(options):
        return max(options,key=lambda r:(r["Recall@100"],r["OracleNDCG@10"],r["ndcg72"],-r["quota"]))
    for order in ("count","cosine"):
        for support in (1,2):
            grid("A",order,support)
    graph_choice = best([r for r in rows if r["quota"]>0])
    grid("B",graph_choice["order"],graph_choice["support"])
    winner = best([r for r in rows if r["quota"]>=0])
    chosen = {k:winner[k] for k in ("mode","order","support","quota")}
    config = dict(order=graph_choice["order"],support=graph_choice["support"])
    select_edges(con,**config)
    source,_,_ = fast_source(con,winner["mode"] if winner["quota"] else "B",s)
    merged = [hybrid(g,r,src,winner["quota"]) for g,r,src in zip(base,ready,source)]
    personal = [reorder(l,h) for l,h in zip(merged,s.h72)]
    vals = exp.scores(personal,s)[1]
    ref = exp.scores(ready,s)[1]
    buyers = con.execute("SELECT count(DISTINCT user_id) FROM requests").fetchone()[0]
    intervals = [dict(metric=metric,**paired_interval(s.users,vals[:,i]-ref[:,i],buyers))
                 for metric,i in (("Recall@100",2),("OracleNDCG@10",5),("NDCG@10_72",0))]
    if winner["quota"] and (winner["order"],winner["support"])!=(config["order"],config["support"]):
        raise ValueError("Разошлись граф и победитель")
    write_json(report/"selection.json",dict(graph=config,winner=chosen,reference=exp.scores(personal,s)[0]))
    tsv(rows,report/"comparison.tsv")
    tsv(singles,report/"singletons.tsv")
    tsv(dist,report/"positive_lengths.tsv")
    tsv(intervals,report/"bootstrap.tsv")
    return dict(positive=len(s.ids),labels=sum(map(len,s.targets)),graph=config,winner=chosen)


def run(step,con,cfg,work,store,report,cut):
    open_inputs(con,cfg,store)
    if step=="compare":
        return compare(con,cfg,report,cut)
    return audit(con,cfg,work,store,report,cut)


def merged_sql(quota):
    # По одной строке на запрос, в том числе при пустой личной истории и пустом графе.
    prefix = f"list_concat(protected,list_filter(source,lambda i:NOT list_contains(protected,i))[:{quota}])"
    fixed = ("gen" if quota==0 else
             "list_concat(prefix,list_filter(gen,lambda i:NOT list_contains(prefix,i)))[:100]")
    return f"""WITH src AS (SELECT request_id,list(item_id ORDER BY c02_rank) source FROM features
            WHERE c02_rank<=100 GROUP BY request_id),
        initial AS (SELECT b.*,coalesce(src.source,[]::INT[]) source FROM input_batch b LEFT JOIN src USING(request_id)),
        chosen AS (SELECT *,{prefix} prefix FROM initial),
        filled AS (SELECT *,{fixed} fixed FROM chosen),
        hist AS (SELECT *,list_filter(h72,lambda i:list_contains(fixed,i)) front FROM filled)
        SELECT request_id,list_concat(front,list_filter(fixed,lambda i:NOT list_contains(front,i))) items,
            fixed FROM hist"""


def audit(con,cfg,work,store,report,cut,batches=16):
    selected = exp.read_json(report/"selection.json")
    mode = selected["winner"]["mode"]
    quota = selected["winner"]["quota"]
    prepare_seeds(con,"requests",cut)
    select_edges(con,**selected["graph"])
    # Размеченные запросы не подключены к этому соединению до завершения генерации.
    parquet(con,"hist_features",ROOT/"artifacts/b02/history.parquet")
    con.execute(f"""COPY (WITH personal AS (SELECT request_id,list(item_id ORDER BY
        {Ranking('decay',72,3).order()}) h72 FROM hist_features GROUP BY request_id)
        SELECT g.request_id,g.items gen,r.items[:10] protected,coalesce(h72,[]) h72,
        hash(g.request_id)%{batches} part FROM c01 g JOIN ready r USING(request_id)
        LEFT JOIN personal USING(request_id)) TO {literal(work/'inputs')}
        (FORMAT PARQUET,PARTITION_BY(part),COMPRESSION ZSTD)""")
    sizes = {"A":[],"B":[],"A_before":[],"B_before":[]}
    for repeat in range(2):
        for i in range(batches):
            con.execute(f"CREATE OR REPLACE TEMP VIEW input_batch AS FROM read_parquet({literal(work/'inputs'/f'part={i}'/'*.parquet')})")
            proposals(con,"B",i,batches)
            sql = rank_candidates(con,"B")
            con.execute("CREATE OR REPLACE TEMP TABLE reachable AS "+sql)
            if repeat==0:
                lengths = con.execute("""WITH raw AS (SELECT request_id,count(DISTINCT item_id) b,
                        count(DISTINCT item_id) FILTER(WHERE slot=0) a FROM proposed GROUP BY request_id),
                    counts AS (SELECT request_id,count(*) b,count_if(anchor_link) a FROM reachable GROUP BY request_id)
                    SELECT coalesce(c.a,0),coalesce(c.b,0),coalesce(raw.a,0),coalesce(raw.b,0)
                    FROM input_batch LEFT JOIN counts c USING(request_id) LEFT JOIN raw USING(request_id)""").fetchnumpy()
                for key,arr in zip(sizes,lengths.values()):
                    sizes[key].append(arr.astype(np.int32))
            if mode=="A":
                con.execute("""CREATE OR REPLACE TEMP VIEW selected_edges AS
                    SELECT * REPLACE(anchor_rank AS c02_rank,anchor_n_ab AS n_ab,anchor_cosine AS cosine,
                        1 AS supporting_seeds,(anchor_n_ab=1)::INT AS singleton_seeds,1.0/(60+anchor_rank) AS vote)
                    FROM reachable WHERE anchor_link""")
            else:
                con.execute("CREATE OR REPLACE TEMP VIEW selected_edges AS FROM reachable")
            con.execute("""CREATE OR REPLACE TEMP TABLE features AS WITH joined AS (
                SELECT e.*,list_position(b.gen,e.item_id)::UTINYINT c01_rank
                FROM selected_edges e JOIN input_batch b USING(request_id))
                FROM joined WHERE c02_rank<=100 OR c01_rank IS NOT NULL""")
            # Для объектов вне разреженной таблицы ранг и вес ребра отсутствуют.
            result = merged_sql(quota)
            con.execute(f"""CREATE OR REPLACE TEMP TABLE ranked_output AS SELECT r.request_id,r.items,r.fixed,
                    list_transform(r.items,lambda i:list_position(b.gen,i)::UTINYINT) c01_ranks,
                    b.protected FROM ({result}) r JOIN input_batch b USING(request_id)""")
            if con.execute("""SELECT count(*) FROM ranked_output WHERE
                NOT list_has_all(items,protected) OR list_sort(fixed)<>list_sort(items)""").fetchone()[0]:
                raise ValueError("Разные множества или потеря защищённой десятки")
            if quota and con.execute("SELECT count(*) FROM ranked_output WHERE fixed[:10]<>protected").fetchone()[0]:
                raise ValueError("Нарушена контрольная десятка C01")
            output = work/f"out_{i}.parquet"
            feature = work/f"evidence_{i}.parquet"
            if repeat==0:
                export(con,"SELECT request_id,items,c01_ranks FROM ranked_output ORDER BY request_id",output)
                export(con,"FROM features ORDER BY request_id,c02_rank",feature)
            else:
                bad = con.execute(f"""SELECT count(*) FROM ranked_output r FULL JOIN read_parquet({literal(output)}) p
                    USING(request_id) WHERE r.items IS DISTINCT FROM p.items OR r.c01_ranks IS DISTINCT FROM p.c01_ranks""").fetchone()[0]
                if bad:
                    raise ValueError("Повторная генерация изменила выдачу")
                if con.execute(f"""SELECT EXISTS(FROM ((FROM features EXCEPT ALL FROM read_parquet({literal(feature)}))
                    UNION ALL (FROM read_parquet({literal(feature)}) EXCEPT ALL FROM features)))""").fetchone()[0]:
                    raise ValueError("Повторная генерация изменила признаки")
    export(con,f"FROM read_parquet({literal(work/'evidence_*.parquet')}) ORDER BY request_id,c02_rank",work/"features.parquet")
    export(con,f"FROM read_parquet({literal(work/'out_*.parquet')}) ORDER BY request_id",work/"validation.parquet")
    # Только теперь открываем метки в общем аудите. Тот же знаменатель и тот же фильтр.
    s,base,ready,sets = evaluation_inputs(con,cfg)
    checked = verify(con,work/"validation.parquet",s,selected["reference"],True)
    result = con.execute("""SELECT items FROM output_lists SEMI JOIN fast USING(request_id) ORDER BY request_id""").fetchall()
    summary,_ = summarize([items for items, in result],s,base,sets)
    checked["positive_metrics"] = summary
    checked["identical_full_runs"] = 2
    checked["original_top10"] = control_top(con)
    checked["features"] = record(con,f"""SELECT count(*) AS n,count_if(c01_rank IS NOT NULL) also_c01,
        count_if(anchor_link) direct_anchor FROM read_parquet({literal(work/'features.parquet')})""")
    write_json(report/"full_audit.json",checked)
    rows = []
    for name in ("A","B"):
        eligible = np.concatenate(sizes[name])
        for stage,arr in (("before_personal",np.concatenate(sizes[name+"_before"])),
                          ("eligible",eligible),("top100",np.minimum(eligible,100))):
            rows.append(dict(mode=name,scope="all",stage=stage,**distribution(arr)))
    tsv(rows,report/"full_lengths.tsv")
    for filename in ("features.parquet","validation.parquet"):
        (work/filename).replace(store/filename)
    return dict(graph=selected["graph"],winner=selected["winner"],
                result_sha256=digest(store/"validation.parquet"),features_sha256=digest(store/"features.parquet"))


def control_top(con):
    return record(con,"""SELECT count(*) requests,count_if(o.items[:10]=r.items[:10]) identical_order,
        count_if(list_sort(o.items[:10])=list_sort(r.items[:10])) identical_set
        FROM output_lists o JOIN ready r USING(request_id)""")
