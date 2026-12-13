"""Направленные переходы по отсортированной истории. Метки запросов не нужны."""
import json
import resource
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import cache
from .rank_inputs import connect, cutoff
from .storage import ROOT, digest, export, parquet, record, settings

SECOND = 1_000_000
DAY = 86400 * SECOND
LAGS = (1800, 21600, 86400)
WINDOWS = (7, 14, 0)  # 0 означает всю доступную историю
HALF = 1800
WORK = ROOT/"artifacts/c03"
OUT = ROOT/"reports/c03"


def read(path):
    return json.loads(path.read_text())


def transitions(rows):
    """Поток отсортирован по группе покупателя, секунде, типу, -item_id и времени."""
    previous = None
    recent = {}
    for user, micro, region, item, t, is_view in rows:
        key = user, micro, region
        if key != previous:
            recent.clear()
            previous = key
        if is_view:
            recent.pop(item, None)
            recent[item] = t
            if len(recent) > 6:
                del recent[next(iter(recent))]
            continue
        taken = 0
        for seed in reversed(recent):
            v = recent[seed]
            if seed == item or v//SECOND >= t//SECOND or t-v > DAY:
                continue
            yield user, seed, item, t, t-v
            taken += 1
            if taken == 5:
                break


def build(con, cut, tmp, outputs):
    votes, audience, messages = outputs
    con.execute(f"""CREATE TEMP TABLE firsts AS
        SELECT user_id,item_id,min(event_time_offset_us) t FROM events
        WHERE event_type='first_text_message' AND event_time_offset_us<{cut}
        GROUP BY user_id,item_id""")
    export(con,"FROM firsts ORDER BY item_id,user_id",messages)
    con.execute("""CREATE TEMP TABLE buying AS SELECT f.*,microcat_id,region_id
        FROM firsts f JOIN snapshot USING(item_id)
        WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL""")
    # Одна запись на (покупатель, группа), никакого произведения просмотров и сообщений.
    con.execute("""CREATE TEMP TABLE spans AS SELECT user_id,microcat_id,region_id,
        min(t) start_t,max(t) end_t FROM buying GROUP BY ALL""")
    stats = record(con,f"""SELECT count(*) contacts,count_if(t>={cut-7*DAY}) n7,
                            count_if(t>={cut-14*DAY}) n14 FROM firsts""")
    print("contact bounds",stats,flush=True)
    con.execute(f"""CREATE TEMP VIEW views AS SELECT user_id,item_id,event_time_offset_us t
        FROM events WHERE event_type='view' AND event_time_offset_us<{cut}""")
    cursor = con.execute(f"""WITH sequence AS (
        SELECT user_id,microcat_id,region_id,item_id,t,false is_view FROM buying
        UNION ALL
        SELECT user_id,microcat_id,region_id,item_id,t,true FROM views JOIN snapshot USING(item_id)
        JOIN spans USING(user_id,microcat_id,region_id) WHERE t>=start_t-{DAY} AND t<end_t)
        SELECT * FROM sequence ORDER BY user_id,microcat_id,region_id,
            (t//1000000-(t%1000000<0)::INT),is_view,item_id DESC,t""")
    def stream():
        while batch := cursor.fetchmany(65536):
            yield from batch
    schema = pa.schema([("user_id",pa.int32()),("seed",pa.int32()),("item_id",pa.int32()),
                        ("t",pa.int64()),("gap",pa.int64())])
    with pq.ParquetWriter(votes,schema,compression="zstd") as writer:
        buf = []
        def flush():
            writer.write_table(pa.table(list(zip(*buf)),schema=schema))
            buf.clear()
        for row in transitions(stream()):
            buf.append(row)
            if len(buf)==65536:
                flush()
        if buf:
            flush()
    parquet(con,"votes",votes)
    stats.update(record(con,"SELECT count(*) votes,count_if(seed=item_id OR gap<=0) invalid FROM votes"))
    assert not stats["invalid"] and stats["votes"]<=5*stats["contacts"]
    # Последнее наблюдение каждой пары достаточно для любого правого окна аудитории.
    counts = [f"count_if(last_t>={cut-d*DAY-l*SECOND})::INT AS a_{d}_{l}"
              for d in WINDOWS if d for l in LAGS]
    export(con,f"""WITH latest AS (SELECT item_id AS seed,user_id,max(t) last_t FROM views
        SEMI JOIN (SELECT DISTINCT seed FROM votes) v ON views.item_id=v.seed GROUP BY 1,2)
        SELECT seed,count(*)::INT a_all,{','.join(counts)} FROM latest GROUP BY seed ORDER BY seed""",audience)
    return stats


def fold_inputs(name):
    cfg = settings()
    cut, directory, manifest = cutoff(name,cfg)
    history = digest(ROOT/cfg["history_path"])
    assert history==manifest["identity"]["history_sha256"]
    return cfg,cut,directory,[name,cut,history,digest(directory/"snapshot.parquet")]


def prepare(name):
    cfg,cut,directory,deps = fold_inputs(name)
    dest = WORK/name
    dest.mkdir(parents=True,exist_ok=True)
    outputs = [dest/(s+".parquet") for s in ("votes","audience","messages")]
    marker = dest/"stream.json"
    key = cache.key("stream",deps,"contact_graph","rank_inputs")
    if not cache.valid(marker,key,outputs):
        start = time.monotonic()
        marker.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            stage = [Path(tmp)/p.name for p in outputs]
            with connect(tmp,cfg,directory) as con:
                stats = build(con,cut,tmp,stage)
            for src,path in zip(stage,outputs,strict=True):
                src.replace(path)
        cache.complete(marker,key,outputs,stats=stats,cut=cut,seconds=time.monotonic()-start,
                       rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    print(name,read(marker)["stats"],flush=True)
    return dest


def graph(con,dest,cut,days,lag):
    assert lag in LAGS and days in WINDOWS
    for table in ("votes","messages","audience"):
        parquet(con,table,dest/(table+".parquet"))
    where = f"t>={cut-days*DAY}" if days else "true"
    na = f"a_{days}_{lag}" if days else "a_all"
    # Единственный первый контакт по паре гарантирует один голос покупателя.
    con.execute(f"""CREATE OR REPLACE TEMP TABLE graph AS WITH edges AS (
        SELECT seed,item_id,count(*)::INT nab,
        fsum(pow(2.0,-gap/{HALF*SECOND}) ORDER BY user_id) strength
        FROM votes WHERE {where} AND gap<={lag*SECOND} GROUP BY seed,item_id),
        buyers AS (SELECT item_id,count(*)::INT nb FROM messages WHERE {where} GROUP BY item_id)
        SELECT seed,item_id,nab,{na} na,nb,strength,nab/sqrt({na}::DOUBLE*nb) norm,
        nab/sqrt(nb) adjusted FROM edges JOIN audience USING(seed) JOIN buyers USING(item_id)""")
    result = record(con,"""SELECT count(*) edges,count(DISTINCT seed) sources,count(DISTINCT item_id) targets,
        sum(nab)::BIGINT votes,count_if(nab=1) singleton,count_if(nab>least(na,nb)) invalid FROM graph""")
    assert not result["invalid"]
    result.update(record(con,"""SELECT avg(n) mean_degree,median(n) median_degree,
        quantile_disc(n,.90) p90,quantile_disc(n,.99) p99,max(n) max_degree FROM
        (SELECT seed,count(*) n FROM graph GROUP BY seed)"""))
    return result
