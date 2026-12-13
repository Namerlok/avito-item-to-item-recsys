"""Сравнение генераторов с фиксированной разметкой и общим бюджетом."""

from dataclasses import dataclass
import json
from . import cache

import numpy as np
import polars as pl

from .eligibility import eligible_pool, query_capacity
from .fusion import QUOTAS, WEIGHTS, cascade, quotas, reorder, rrf
from .history_experiment import METRICS, load_targets, paired_interval, tsv
from .metrics import discounts, score_query
from .popularity import B03, B04, build_pool
from .storage import ROOT, digest, literal, parquet, record, write_json
from .user_history import Ranking


def read_json(path):
    return json.loads(path.read_text())


def setup(con,cfg,store):
    directory = ROOT/cfg["slice_root"]/"validation"
    identity = read_json(ROOT/"reports/b02/feature_identity.json")
    for name in ("snapshot","contacts","requests"):
        if digest(directory/f"{name}.parquet")!=identity["inputs"][name]:
            raise ValueError(f"Изменён вход {name}")
    for name,path in (("item_stats",store/"items.parquet"),("prefs",store/"preferred.parquet"),
                      ("b01",ROOT/cfg["prediction_path"]),("personal_features",ROOT/"artifacts/b02/history.parquet"),
                      ("labels",directory/"labels.parquet")):
        parquet(con,name,path)
    if digest(ROOT/"artifacts/b02/history.parquet")!=identity["sha256"]:
        raise ValueError("Изменились признаки B02")
    if digest(ROOT/cfg["prediction_path"])!=read_json(ROOT/"reports/b01/generate.json")["sha256"]:
        raise ValueError("Изменился B01")
    query_capacity(con)
    # Каждый контакт связывается ровно с одним объектом снимка. Каждая группа покупателя
    # встречается в запросах один раз, поэтому дальнейшие JOIN по ключам имеют тип 1:1.
    con.execute("""CREATE TEMP TABLE blocked_groups AS
        SELECT x.user_id,s.microcat_id,s.region_id,list(x.item_id) prior
        FROM contacts x JOIN snapshot s USING(item_id) GROUP BY ALL""")
    con.execute("""CREATE TEMP TABLE context AS
        SELECT q.*,coalesce(b.prior,[]::INTEGER[]) prior,coalesce(l.preferred,q.location_id) preferred,
            c.available,c.group_size FROM requests q LEFT JOIN blocked_groups b USING(user_id,microcat_id,region_id)
            LEFT JOIN prefs l USING(request_id) JOIN capacity c USING(request_id)""")
    con.execute("CREATE TEMP TABLE fast AS FROM context SEMI JOIN labels USING(request_id)")


def pool_name(score,local):
    return ("local_" if local else "regional_")+score


def pool(con,score,loc,store,work):
    local = loc!="regional"
    name = pool_name(score,local)
    path = store/(name+".parquet")
    # Для пула из capacity существенны только пределы внутри каждой группы.
    bounds = con.execute("""SELECT microcat_id,region_id,max(blocked) FROM capacity
                            GROUP BY ALL ORDER BY 1,2""").fetchall()
    signature = cache.key("pool", [score, local, digest(store/"items.parquet"), bounds],
                          "popularity", "candidate_experiment")
    marker = path.with_suffix(".json")
    if not cache.valid(marker, signature, [path]):
        marker.unlink(missing_ok=True)
        build_pool(con,score,local,work/path.name)
        (work/path.name).replace(path)
        cache.complete(marker, signature, [path])
    parquet(con,name,path)
    return name


def list_query(table,score,loc):
    keys = "q.microcat_id=p.microcat_id AND q.region_id=p.region_id"
    if loc!="regional":
        keys += " AND p.location_id=q."+("preferred" if loc=="preferred" else "location_id")
    return f"""SELECT q.request_id,coalesce({eligible_pool('p.pool')},[]::INTEGER[]) items
        FROM {table} q LEFT JOIN {pool_name(score,loc!='regional')} p ON {keys}"""


def personal(con,table):
    con.execute(f"""CREATE OR REPLACE TEMP TABLE personal AS
        SELECT request_id,list(item_id ORDER BY {Ranking('decay',168,3).order()})[:100] h,
            list(item_id ORDER BY {Ranking('decay',72,3).order()}) h72 FROM personal_features
        SEMI JOIN {table} USING(request_id) GROUP BY request_id""")


@dataclass
class Sample:
    ids: list
    targets: list
    known: list
    h: list
    h72: list
    p: list
    reference: list
    missed: list
    users: list
    dims: dict


def sample(con):
    personal(con,"fast")
    targets = load_targets(con)
    rows = con.execute("""SELECT q.request_id,q.user_id,q.microcat_id,q.group_size,q.location_id=q.preferred,
        b.item_ids,coalesce(h,[]),coalesce(h72,[]) FROM fast q JOIN b01 b USING(request_id)
        LEFT JOIN personal USING(request_id) ORDER BY q.request_id""").fetchall()
    ids,users,micro,sizes,same,p,h,h72 = map(list,zip(*rows))
    y = [targets[q] for q in ids]
    known = [r.intersection(items) for r,items in zip(y,h72)]
    ref = [cascade(items,pop) for items,pop in zip(h,p)]
    missed = [r.difference(items,pop) for r,items,pop in zip(y,h72,p)]
    if (len(ids),sum(map(len,y)),sum(map(len,missed)))!=(7331,11445,7564):
        raise ValueError("Изменились запросы или цели")
    dims = {"empty_history":[not items for items in h],"history_100plus":[len(items)==100 for items in h],
            "group_gt_100000":[v>100000 for v in sizes],"micro_1644658512":[v==1644658512 for v in micro],
            "same_location":same,"different_location":[not v for v in same]}
    return Sample(ids,y,known,h,h72,p,ref,missed,users,dims)


def scores(lists,s):
    metrics = np.empty((len(s.ids),len(METRICS)))
    counts = dict(pairs=0,new_vs_b02=0,lost_vs_b02=0,from_7564=0)
    classes = {"new":[],"known":[]}
    for idx,(items,y,known,b,missed) in enumerate(zip(lists,s.targets,s.known,s.reference,s.missed,strict=True)):
        hits = y.intersection(items)
        ref = y.intersection(b)
        counts["pairs"] += len(hits)
        counts["new_vs_b02"] += len(hits-ref)
        counts["lost_vs_b02"] += len(ref-hits)
        counts["from_7564"] += len(hits & missed)
        for group,targets in (("known",known),("new",y-known)):
            if targets:
                classes[group].append(len(hits & targets)/len(targets))
        result = score_query(items,y)
        metrics[idx] = [result[key] for key in METRICS]
    row = dict(zip(METRICS.values(),metrics.mean(axis=0)))
    row.update(counts,positive=len(lists),mean_length=np.mean([len(x) for x in lists]))
    for key,vals in classes.items():
        row["recall_"+key] = np.mean(vals)
        row["queries_"+key] = len(vals)
    return row,metrics


def controls(con,s):
    result = []
    for name,lists,hours in (("B01",s.p,0),("B02_168",s.reference,168),
                             ("B02_72",[cascade(h[:100],p) for h,p in zip(s.h72,s.p)],72)):
        row,_ = scores(lists,s)
        directory = ROOT/"reports"
        file = directory/"b02/full_metrics.tsv" if hours else directory/"b01/metrics.tsv"
        table = pl.read_csv(file,separator="\t").filter(pl.col("scope")=="positive")
        if hours:
            table = table.filter(pl.col("variant")==f"decay_h{hours}_w3")
            path = ROOT/f"artifacts/b02/decay_h{hours}_w3.parquet"
            stored = con.execute(f"""SELECT b.item_ids FROM read_parquet({literal(path)}) b
                SEMI JOIN fast USING(request_id) ORDER BY request_id""").fetchall()
            if any(x!=y[0] for x,y in zip(lists,stored,strict=True)):
                raise ValueError("Сохранённая выдача B02 изменилась")
        for metric,value in table.select("metric","value").iter_rows():
            np.testing.assert_allclose(row[metric],value,atol=1e-12,rtol=0)
        result.append(dict(variant=name,**row))
    return result


def items_fast(con,score,loc):
    return [items for items, in con.execute("SELECT items FROM ("+list_query("fast",score,loc)+
                                                ") ORDER BY request_id").fetchall()]


def family_modes(source,s,regional=None):
    modes = {"source":source}
    if regional is not None:
        modes["with_regional"] = [cascade(a,b) for a,b in zip(source,regional)]
    for name,raw in list(modes.items()):
        prefix = "" if name=="source" else "regional_"
        modes[prefix+"b01"] = [cascade(a,p) for a,p in zip(raw,s.p)]
        for quota in (50,100):
            modes[f"{prefix}h{quota}"] = [cascade(h[:quota],a,p) for h,a,p in zip(s.h,raw,s.p)]
    return modes


def best(rows):
    return max(rows,key=lambda r:(r["Recall@100"],r["OracleNDCG@10"],r["NDCG@10"]))


def selection(name):
    return read_json(ROOT/"reports"/name/"selection.json")


def family(step,con,s,store,report,work):
    controls_rows = controls(con,s)
    tsv(controls_rows,report/"controls.tsv")
    if step=="b05":
        selected = dict.fromkeys(selection(f)[role]["score"] for f in ("b03","b04")
                                 for role in ("hybrid","standalone"))
        variants = [(score,loc) for score in selected for loc in ("anchor","preferred")]
    else:
        variants = [(score,"regional") for score in (B03 if step=="b03" else B04)]
    rows = []
    for score,loc in variants:
        pool(con,score,loc,store,work)
        raw = items_fast(con,score,loc)
        region = None
        if loc!="regional":
            pool(con,score,"regional",store,work)
            region = items_fast(con,score,"regional")
        regional_modes = family_modes(region,s) if region is not None else {}
        regional_recalls = {key:scores(lists,s)[0]["Recall@100"] for key,lists in regional_modes.items()}
        for mode,lists in family_modes(raw,s,region).items():
            summary,values = scores(lists,s)
            row = dict(score=score,location=loc,mode=mode,**summary)
            if step=="b05":
                regional_mode = "source" if mode=="with_regional" else mode.removeprefix("regional_")
                regional_equivalent = regional_modes[regional_mode]
                row["new_vs_regional"] = sum(len(y.intersection(l)-set(r)) for y,l,r in zip(s.targets,lists,regional_equivalent))
                row["delta_recall_regional"] = row["Recall@100"]-regional_recalls[regional_mode]
                for key in ("same_location","different_location","group_gt_100000"):
                    mask = s.dims[key]
                    row[key+"_n"] = sum(mask)
                    row[key+"_recall"] = values[mask,2].mean()
                    row[key+"_ndcg"] = values[mask,0].mean()
            rows.append(row)
    winners = dict(standalone=best([r for r in rows if r["mode"]=="source"]),
                   hybrid=best([r for r in rows if r["mode"].endswith(("h50","h100"))]))
    tsv(rows,report/"comparison.tsv")
    write_json(report/"selection.json",winners)
    if step=="b05":
        location_analysis(con,s,report)
    return winners


def run(step,con,cfg,store,report,work):
    setup(con,cfg,store)
    s = sample(con)
    if step in ("b03","b04","b05"):
        family(step,con,s,store,report,work)
    elif step=="c01":
        compare_fusion(con,s,store,report,work)
    else:
        from .candidate_audit import full_audit
        full_audit(con,s,store,report,work)


def location_analysis(con,s,report):
    # Ожидания взвешены числом целей запроса, как и наблюдаемая доля совпадений.
    con.execute("""CREATE TEMP TABLE loc_sizes AS SELECT microcat_id,region_id,location_id,
        count(*) n FROM snapshot GROUP BY ALL""")
    con.execute("""CREATE TEMP TABLE local_contacts AS SELECT x.user_id,s.microcat_id,s.region_id,
        s.location_id,count(*) n FROM contacts x JOIN snapshot s USING(item_id) GROUP BY ALL""")
    data = record(con,"""WITH popular AS (
        SELECT p.request_id,avg((s.location_id=q.location_id)::INT) AS p_local FROM (
          SELECT request_id,unnest(item_ids) item_id FROM b01 SEMI JOIN fast USING(request_id)) p
        JOIN snapshot s USING(item_id) JOIN fast q USING(request_id) GROUP BY p.request_id),
        dominant AS (SELECT microcat_id,region_id,max(n) n FROM loc_sizes GROUP BY ALL),
        pairs AS (SELECT y.request_id,s.location_id=q.location_id same,
          (l.n-coalesce(c.n,0)-1+list_contains(q.prior,q.anchor_item_id)::INT)/q.available chance,
          l.n=d.n dominant,p.p_local FROM labels y JOIN fast q USING(request_id)
          JOIN snapshot s ON s.item_id=y.item_id JOIN loc_sizes l ON l.location_id=q.location_id
              AND l.region_id=q.region_id AND l.microcat_id=q.microcat_id
          JOIN dominant d ON d.microcat_id=q.microcat_id AND d.region_id=q.region_id
          LEFT JOIN local_contacts c ON c.user_id=q.user_id AND c.microcat_id=q.microcat_id
              AND c.region_id=q.region_id AND c.location_id=q.location_id JOIN popular p ON p.request_id=q.request_id)
        SELECT count(*) targets,avg(same::INT) observed,avg(chance) uniform_eligible,
            avg(p_local) uniform_b01_top100,avg(dominant::INT) anchor_in_largest,
            count_if(same AND dominant)/count_if(same) largest_share_of_matches,
            avg(same::INT) FILTER(WHERE dominant) observed_dominant,
            avg(chance) FILTER(WHERE dominant) uniform_dominant,
            avg(same::INT) FILTER(WHERE NOT dominant) observed_other,
            avg(chance) FILTER(WHERE NOT dominant) uniform_other FROM pairs""")
    data.update(record(con,"""SELECT count(*) requests,count_if(preferred<>location_id) different,
        count_if(preferred<>location_id)/count(*) fraction_different FROM context"""))
    write_json(report/"locations.json",data)


def chosen_sources():
    return [selection(f)["hybrid"] for f in ("b03","b04","b05")]


def sources_fast(con,s,store,work):
    arrays = [s.h]
    for row in chosen_sources():
        score,loc = row["score"],row["location"]
        pool(con,score,loc,store,work)
        raw = items_fast(con,score,loc)
        if loc!="regional" and row["mode"].startswith("regional_"):
            pool(con,score,"regional",store,work)
            reg = items_fast(con,score,"regional")
            raw = [cascade(a,b) for a,b in zip(raw,reg)]
        arrays.append(raw)
    return list(zip(*arrays))


def fuse(spec,sources,pop,history72=()):
    if spec["kind"]=="control":
        return cascade(history72[:100] if spec["hours"]==72 else sources[0],pop)
    if spec["kind"]=="quotas":
        result = quotas(sources,spec["limits"],pop)
    else:
        result = rrf(sources,spec["weights"],spec["k"],pop,spec["guarantee"])
    return reorder(result,history72) if spec.get("reorder") else result


def spec_name(spec):
    if spec["kind"]=="control":
        return f"B02_{spec['hours']}"
    if spec["kind"]=="quotas":
        name = "q_"+"_".join(map(str,spec["limits"]))
    else:
        name = f"rrf_{spec['k']}_"+"_".join(map(str,spec["weights"]))
        if spec["guarantee"]:
            name += "_keep10"
    return name+("_order72" if spec.get("reorder") else "")


def predictions(spec,sources,s):
    return [fuse(spec,src,p,h72) for src,p,h72 in zip(sources,s.p,s.h72)]


def compare_fusion(con,s,store,report,work):
    ctrl = controls(con,s)
    src = sources_fast(con,s,store,work)
    specs = [dict(kind="quotas",limits=q) for q in QUOTAS]
    specs += [dict(kind="rrf",k=k,weights=w,guarantee=g) for k in (10,60)
              for w in WEIGHTS for g in (False,True)]
    rows = []
    by_name = {}
    def evaluate(spec):
        lists = predictions(spec,src,s)
        row,_ = scores(lists,s)
        name = spec_name(spec)
        rows.append(dict(variant=name,**row))
        by_name[name] = spec
        return lists
    for spec in specs:
        evaluate(spec)
    generator = best(rows)
    before = predictions(by_name[generator["variant"]],src,s)
    after = evaluate(dict(by_name[generator["variant"]],reorder=True))
    if any(set(a)!=set(b) for a,b in zip(before,after)):
        raise ValueError("Изменился состав сотни")
    for metric in ("Recall@100","OracleNDCG@10"):
        if rows[-1][metric]!=generator[metric]:
            raise ValueError("Изменилась метрика множества")
    all_rows = ctrl[1:]+rows
    for hours in (168,72):
        by_name[f"B02_{hours}"] = dict(kind="control",hours=hours)
    winners = {}
    for key,metric in (("generator","Recall@100"),("oracle","OracleNDCG@10"),("ranking","NDCG@10")):
        candidates = all_rows if key=="ranking" else all_rows[:-1]
        control = ctrl[2 if key=="ranking" else 1]
        row = max(candidates,key=lambda r:(r[metric],r["Recall@100"],r["OracleNDCG@10"],r["NDCG@10"]))
        if row[metric]<=control[metric]:
            row = control
        winners[key] = dict(spec=by_name[row["variant"]],**row)
    tsv(ctrl,report/"controls.tsv")
    tsv(rows,report/"comparison.tsv")
    write_json(report/"selection.json",winners)
    study = []
    best_spec = by_name[generator["variant"]]
    for j,key in enumerate("HVML"):
        without = [tuple([] if i==j else x for i,x in enumerate(parts)) for parts in src]
        lists = predictions(best_spec,without,s)
        row,_ = scores(lists,s)
        study.append(dict(removed=key,**row,**{"delta_"+m:row[m]-generator[m] for m in
                                                ("NDCG@10","Recall@100","OracleNDCG@10")}))
    tsv(study,report/"ablation.tsv")
    weights = discounts(10)
    def ceiling(history):
        recall,oracle,hits,sizes = [],[],0,[]
        for parts,h,p,y in zip(src,history,s.p,s.targets):
            union = set(p).union(h,*parts[1:])
            found = len(union & y)
            hits += found
            sizes.append(len(union))
            recall.append(found/len(y))
            oracle.append(sum(weights[:found])/sum(weights[:len(y)]))
        return dict(positive=len(src),targets=sum(map(len,s.targets)),hits=hits,
                    mean_candidates=np.mean(sizes),recall=np.mean(recall),oracle=np.mean(oracle))
    union = ceiling(s.h)
    union["with_uncapped_history"] = ceiling(s.h72)
    write_json(report/"union.json",union)
    ref = {hours:scores(predictions(dict(kind="control",hours=hours),src,s),s)[1] for hours in (72,168)}
    segments,intervals = [],[]
    buyers = con.execute("SELECT count(DISTINCT user_id) FROM context").fetchone()[0]
    for key,row in winners.items():
        _,values = scores(predictions(row["spec"],src,s),s)
        hours = 72 if key=="ranking" else 168
        for segment,mask in s.dims.items():
            segments.append(dict(winner=key,variant=row["variant"],segment=segment,positive=sum(mask),
                **{prefix+metric:array[mask,i].mean() for prefix,array in (("b02_",ref[hours]),("",values))
                   for i,metric in enumerate(METRICS.values())}))
        if key in ("ranking","generator"):
            i = 0 if key=="ranking" else 2
            intervals.append(dict(winner=key,metric=list(METRICS.values())[i],control=hours,
                **paired_interval(s.users,values[:,i]-ref[hours][:,i],buyers)))
    tsv(segments,report/"segments.tsv")
    tsv(intervals,report/"bootstrap.tsv")
