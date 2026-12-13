"""Одна схема признаков для уже сформированных сотен всех четырёх срезов."""

import json
import tempfile
from pathlib import Path

from .rank_inputs import REPORT,STORE,TRAIN,connect,cutoff
from .storage import ROOT,digest,export,literal,parquet,record,settings,write_json

SEED = 20261211
GRAPH = ("c02_rank","n_ab","cosine","supporting_seeds","anchor_link","graph_vote")
FEATURES = ("ready_rank","hybrid_rank","protected","h_rank","v_rank","m_rank","l_rank",
            "h_score","v_score","m_score","l_score","rrf_score","history72","history168",
            "view_seconds","favorite_rows","view_age_hours","favorite_age_hours","in_history",
            "views_24","views_72","buyers_24","buyers_72","favorites_24","favorites_168",
            "messages_24","messages_168","message_decay_24","same_anchor_location",
            "same_preferred_location","group_size","history_size","anchor_age_hours",*GRAPH)


def bind(con,name,cfg,*,scope=None):
    cut,directory,_,dest = scope or (*cutoff(name,cfg),STORE/name)
    if name=="validation" and scope is None:
        c02 = ROOT/"artifacts/c02"
        pop = ROOT/"artifacts/popularity"
        info = json.loads((ROOT/"reports/c02/audit.json").read_text())
        edge_info = json.loads((ROOT/"reports/c02/graph.json").read_text())
        b02 = json.loads((ROOT/"reports/b02/feature_identity.json").read_text())
        if any(m["cut"]!=cut for m in (info,edge_info)) or b02["cut_us"]!=cut:
            raise ValueError("Артефакты относятся к другой границе")
        if digest(c02/"validation.parquet")!=info["result_sha256"] or digest(c02/"features.parquet")!=info["features_sha256"]:
            raise ValueError("Изменились артефакты C02")
        if digest(directory/"snapshot.parquet")!=edge_info["snapshot_sha256"]:
            raise ValueError("Изменился каталог validation")
        ready = json.loads((ROOT/"reports/c01/selection.json").read_text())["ranking"]["variant"]
        paths = dict(candidates=c02/"validation.parquet",graph_features=c02/"features.parquet",
                     history_features=ROOT/"artifacts/b02/history.parquet",sources=pop/"sources.parquet")
        con.execute(f"CREATE TEMP VIEW ready AS SELECT request_id,items ready FROM read_parquet({literal(pop/(ready+'.parquet'))})")
    else:
        if json.loads((dest/"generation.json").read_text())["cut"]!=cut:
            raise ValueError("Сотни относятся к другой границе")
        pop = dest
        paths = dict(candidates=dest/"candidates.parquet",graph_features=dest/"evidence.parquet",
                     history_features=dest/"history.parquet",sources=dest/"sources.parquet")
        parquet(con,"ready",dest/"c01.parquet")
    for key,path in paths.items():
        parquet(con,key,path)
    parquet(con,"global_stats",pop/"items.parquet")
    parquet(con,"prefs",pop/"preferred.parquet")
    con.execute(f"""CREATE TEMP TABLE query_info AS WITH groups AS (
        SELECT microcat_id,region_id,count(*) group_size FROM snapshot GROUP BY ALL),
        sizes AS (SELECT request_id,count(*) history_size FROM history_features GROUP BY request_id)
        SELECT q.request_id,q.user_id,q.location_id,coalesce(p.preferred,q.location_id) preferred,
            group_size,coalesce(history_size,0) history_size,({cut}-q.anchor_view_offset_us)/3600000000.0 anchor_age_hours
        FROM requests q JOIN groups USING(microcat_id,region_id) LEFT JOIN sizes USING(request_id)
        LEFT JOIN prefs p USING(request_id)""")
    bind_items(con,include_cold=name=="test")


def bind_items(con,*,include_cold):
    signals = ("views_24","views_72","buyers_24","buyers_72","favorites_24","favorites_168",
               "messages_24","messages_168","message_decay_24")
    con.execute(f"""CREATE TEMP TABLE item_info AS SELECT item_id,location_id,{','.join(signals)}
        FROM global_stats""")
    if include_cold:
        # Каждый объект без событий уже помечен при соединении журнала с каталогом.
        zeros = ",".join(f"0 AS {column}" for column in signals)
        con.execute(f"""INSERT INTO item_info BY NAME SELECT item_id,location_id,{zeros}
            FROM snapshot WHERE cold""")


def select_cohort(con,name,directory,*,training=None):
    parquet(con,"labels",directory/"labels.parquet")
    con.execute("""CREATE TEMP TABLE group_counts AS WITH y AS (
        SELECT request_id,list(item_id) ys FROM labels GROUP BY request_id)
        SELECT c.request_id,len(c.items) n,coalesce(len(ys),0) targets,
            coalesce(len(list_intersect(c.items,ys)),0) hits FROM candidates c LEFT JOIN y USING(request_id)""")
    stats = record(con,"""SELECT count(*) requests,count_if(targets>0) positive_requests,
        sum(targets)::BIGINT targets,count_if(hits>0) hit_requests,sum(hits)::BIGINT positive_pairs,
        count_if(hits>0 AND hits<n) mixed_groups,sum(n)::BIGINT candidate_rows FROM group_counts""")
    if training is False or (training is None and name=="validation"):
        con.execute("CREATE TEMP TABLE cohort AS SELECT request_id FROM group_counts WHERE targets>0")
    else:
        con.execute(f"""CREATE TEMP TABLE cohort AS SELECT request_id FROM group_counts WHERE hits>0
            UNION ALL (SELECT request_id FROM group_counts WHERE hits=0
            ORDER BY hash(request_id,{SEED}),request_id LIMIT {stats['hit_requests']})""")
    stats.update(record(con,"""SELECT count(*) selected_queries,sum(n)::BIGINT matrix_rows,
        count_if(hits=0) sampled_misses,sum(n) FILTER(WHERE hits>0 AND hits<n)::BIGINT ranker_rows
        FROM group_counts SEMI JOIN cohort USING(request_id)"""))
    return stats


def batch_sql(con,name,low,high,*,labels):
    interval = f"request_id BETWEEN {literal(low)} AND {literal(high)}"
    con.execute(f"CREATE OR REPLACE TEMP TABLE batch_ids AS FROM cohort WHERE {interval}")
    for source,table in (("history_features","hb"),("graph_features","gb")):
        con.execute(f"""CREATE OR REPLACE TEMP TABLE {table} AS FROM {source}
            SEMI JOIN batch_ids USING(request_id) WHERE {interval}""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE flat AS WITH input AS (
        SELECT c.request_id,c.items,z.h,z.v,z.m,z.l,r.ready FROM
            (FROM candidates WHERE {interval}) c SEMI JOIN batch_ids USING(request_id)
        JOIN (FROM sources WHERE {interval}) z USING(request_id) JOIN (FROM ready WHERE {interval}) r USING(request_id))
        SELECT request_id,unnest(items) item_id,generate_subscripts(items,1) hybrid_rank,
        {','.join(f'unnest(list_transform(items,lambda i:list_position({key},i))) {key}_rank' for key in ('ready','h','v','m','l'))}
        FROM input""")
    expressions = """f.*,coalesce(ready_rank<=10,false) protected,
        CASE WHEN h_rank IS NOT NULL THEN h.view_decay_168+3*h.favorite_decay_168 END h_score,
        CASE WHEN v_rank IS NOT NULL THEN i.buyers_24 END v_score,
        CASE WHEN m_rank IS NOT NULL THEN i.message_decay_24 END m_score,
        CASE WHEN l_rank IS NOT NULL THEN i.views_24 END l_score,
        coalesce(4.0/(60+h_rank),0)+coalesce(1.0/(60+v_rank),0)+
        coalesce(1.0/(60+m_rank),0)+coalesce(1.0/(60+l_rank),0) rrf_score,
        h.view_decay_72+3*h.favorite_decay_72 history72,h.view_decay_168+3*h.favorite_decay_168 history168,
        coalesce(h.view_seconds,0) view_seconds,coalesce(h.favorite_rows,0) favorite_rows,
        h.view_age_us/3600000000.0 view_age_hours,h.favorite_age_us/3600000000.0 favorite_age_hours,
        h.item_id IS NOT NULL in_history,
        coalesce(i.views_24,0) views_24,coalesce(i.views_72,0) views_72,i.buyers_24,i.buyers_72,
        i.favorites_24,i.favorites_168,i.messages_24,i.messages_168,coalesce(i.message_decay_24,0) message_decay_24,
        i.location_id=q.location_id same_anchor_location,i.location_id=q.preferred same_preferred_location,
        q.group_size,q.history_size,q.anchor_age_hours,g.c02_rank,g.n_ab,g.cosine,
        coalesce(g.supporting_seeds,0) supporting_seeds,coalesce(g.anchor_link,false) anchor_link,g.vote graph_vote"""
    label_col = ",(y.item_id IS NOT NULL)::UTINYINT target" if labels else ""
    label_join = "LEFT JOIN labels y USING(request_id,item_id)" if labels else ""
    cols = ",".join(f"{key}::FLOAT AS {key}" for key in FEATURES)
    return f"""WITH signals AS (SELECT {expressions}{label_col}
        FROM flat f JOIN item_info i USING(item_id) JOIN query_info q USING(request_id)
        LEFT JOIN hb h USING(request_id,item_id) LEFT JOIN gb g USING(request_id,item_id) {label_join})
        SELECT {literal(name)} slice_id,request_id,item_id,{cols}{',target' if labels else ''}
        FROM signals ORDER BY request_id,hybrid_rank"""


def matrix(name,*,scope=None,destination=None,report=None,training=None):
    cfg = settings()
    _,directory,_,source = scope or (*cutoff(name,cfg),STORE/name)
    dest = destination or source
    dest.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)
        with connect(work,cfg,directory) as con:
            bind(con,name,cfg,scope=scope)
            stats = select_cohort(con,name,directory,training=training)
            ids = [r[0] for r in con.execute("FROM cohort ORDER BY request_id").fetchall()]
            for i in range(0,len(ids),2048):
                sub = ids[i:i+2048]
                export(con,batch_sql(con,name,sub[0],sub[-1],labels=True),work/f"part_{i}.parquet")
            file = work/"matrix.parquet"
            export(con,f"FROM read_parquet({literal(work/'part_*.parquet')}) ORDER BY request_id,hybrid_rank",file)
            actual = con.execute(f"SELECT count(*),sum(target),count(DISTINCT (request_id,item_id)) FROM read_parquet({literal(file)})").fetchone()
            if actual!=(stats["matrix_rows"],stats["positive_pairs"],stats["matrix_rows"]):
                raise ValueError(f"Неполная матрица {actual}, {stats}")
            file.replace(dest/file.name)
    write_json(report or REPORT/(name+".json"),stats)


def verify_inputs(name):
    from .eligibility import eligible_rows,query_capacity
    cfg = settings()
    cut,directory,manifest = cutoff(name,cfg)
    with tempfile.TemporaryDirectory(dir=STORE) as tmp,connect(tmp,cfg,directory) as con:
        bind(con,name,cfg)
        query_capacity(con)
        counts = record(con,"""SELECT count(*) requests,count(DISTINCT c.request_id) unique_requests,
            count_if(c.request_id IS NULL OR a.request_id IS NULL OR c.items IS NULL
                OR len(c.items)<>least(100,a.available) OR len(list_distinct(c.items))<>len(c.items)) invalid
            FROM candidates c FULL JOIN capacity a USING(request_id)""")
        if counts["invalid"] or counts["unique_requests"]!=manifest["stats"]["requests"] or counts["requests"]!=counts["unique_requests"]:
            raise ValueError(counts)
        parquet(con,"examples",STORE/name/"matrix.parquet")
        con.execute("CREATE TEMP TABLE checked AS SELECT request_id,item_id FROM examples")
        expected = con.execute("SELECT count(*) FROM checked").fetchone()[0]
        con.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
        n = con.execute("SELECT count(*) FROM ("+eligible_rows("checked")+")").fetchone()[0]
        if n!=expected:
            raise ValueError("Недопустимый кандидат в матрице")
        counts["checked_matrix_pairs"] = n
        if name=="validation":
            # Независимая сверка всей суточной популярности и границы B03.
            con.execute("SET disabled_optimizers=''")
            counts["buyer_count_mismatches"] = con.execute(f"""WITH day_views AS (
                SELECT item_id,count(DISTINCT user_id) n FROM events WHERE event_type='view' AND
                event_time_offset_us>={cut-cfg['day_us']} AND event_time_offset_us<{cut} GROUP BY item_id)
                SELECT count(*) FROM global_stats FULL JOIN day_views USING(item_id)
                WHERE buyers_24 IS DISTINCT FROM coalesce(n,0)""").fetchone()[0]
            if counts["buyer_count_mismatches"]:
                raise ValueError("Не совпали суточные покупатели validation")
    write_json(REPORT/(name+"_input_checks.json"),counts)
