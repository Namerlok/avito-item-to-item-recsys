"""Граф коротких последовательностей просмотров. Все времена до границы среза."""

from .eligibility import eligible_rows
from .fusion import cascade
from .storage import export, literal, record

DEPTH = 128
SHIFT = 5
WINDOW_DAYS = 7
MAX_SECONDS = 1800


def ticks_sql(cut, day, sample=False):
    sample_filter = "AND hash(user_id)%100=0" if sample else ""
    return f"""SELECT DISTINCT user_id,item_id,
        (event_time_offset_us//1000000-(event_time_offset_us%1000000<0)::INT) AS sec
        FROM events WHERE event_type='view' AND event_time_offset_us>={cut-WINDOW_DAYS*day}
        AND event_time_offset_us<{cut} {sample_filter}"""


def buyer_votes(con):
    # Сдвиги считаются в общей последовательности покупателя, до проверки группы.
    # Неизвестная группа тоже занимает позицию в этой последовательности.
    nexts = ",".join(f"lead({col},{i}) OVER w AS {col}{i}" for i in range(1,SHIFT+1)
                     for col in ("item_id","sec","microcat_id","region_id"))
    con.execute(f"""CREATE OR REPLACE TEMP TABLE shifted AS SELECT *,{nexts} FROM ticks
        WINDOW w AS (PARTITION BY user_id ORDER BY sec,item_id)""")
    parts = [f"""SELECT user_id,least(item_id,item_id{i}) a,greatest(item_id,item_id{i}) b
        FROM shifted WHERE item_id<>item_id{i} AND sec{i}-sec<={MAX_SECONDS}
        AND microcat_id=microcat_id{i} AND region_id=region_id{i}""" for i in range(1,SHIFT+1)]
    con.execute("CREATE OR REPLACE TEMP TABLE votes AS SELECT DISTINCT user_id,a,b FROM ("+
                " UNION ALL ".join(parts)+")")
    con.execute("DROP TABLE shifted")


def graph(con,work,store,cut,day,sample,parts=32):
    parts = 1 if sample else parts
    con.execute("CREATE TEMP TABLE observed AS "+ticks_sql(cut,day,sample))
    con.execute("""CREATE TEMP TABLE located AS SELECT o.*,s.microcat_id,s.region_id FROM observed o
        LEFT JOIN snapshot s USING(item_id)""")
    con.execute("DROP TABLE observed")
    stats = record(con,"SELECT count(*) ticks,count(DISTINCT user_id) buyers,count(DISTINCT item_id) items FROM located")
    con.execute("""CREATE TEMP TABLE audience AS SELECT item_id,count(DISTINCT user_id)::INT buyers
        FROM located GROUP BY item_id""")
    votes = 0
    for i in range(parts):
        con.execute(f"CREATE OR REPLACE TEMP VIEW ticks AS FROM located WHERE hash(user_id)%{parts}={i}")
        buyer_votes(con)
        votes += con.execute("SELECT count(*) FROM votes").fetchone()[0]
        export(con,"SELECT a,b,count(*)::INT n FROM votes GROUP BY a,b",work/f"votes_{i}.parquet")
        con.execute("DROP TABLE votes")
    stats.update(buyer_pair_votes=votes,shift_upper_bound=SHIFT*stats["ticks"])
    if sample:
        stats.update(record(con,f"SELECT count(*) edges,count_if(n=1) singleton FROM read_parquet({literal(work/'votes_0.parquet')})"))
        return stats
    # Теперь единственный ключ агрегации — неориентированная пара. После редукции
    # в каждом пользовательском блоке суммируются непересекающиеся множества голосов.
    con.execute(f"""COPY (SELECT *,hash(a)%{parts} part FROM read_parquet({literal(work/'votes_*.parquet')}))
        TO {literal(work/'edge_parts')} (FORMAT PARQUET,PARTITION_BY(part),COMPRESSION ZSTD)""")
    counts = [0,0]
    for i in range(parts):
        con.execute(f"""CREATE OR REPLACE TEMP TABLE edges AS SELECT a,b,sum(n)::INT n_ab
            FROM read_parquet({literal(work/'edge_parts'/f'part={i}'/'*.parquet')}) GROUP BY a,b""")
        n,single = con.execute("SELECT count(*),count_if(n_ab=1) FROM edges").fetchone()
        counts[0] += n
        counts[1] += single
        export(con,"""SELECT e.*,n_ab/sqrt(x.buyers::DOUBLE*y.buyers) cosine
            FROM edges e JOIN audience x ON x.item_id=e.a JOIN audience y ON y.item_id=e.b""",work/f"scored_{i}.parquet")
    stats.update(edges=counts[0],singleton_edges=counts[1])
    path = literal(work/'scored_*.parquet')
    con.execute(f"""COPY (WITH directed AS (SELECT a AS seed,b AS item_id,n_ab,cosine FROM read_parquet({path})
        UNION ALL SELECT b,a,n_ab,cosine FROM read_parquet({path})) SELECT *,hash(seed)%{parts} part FROM directed)
        TO {literal(work/'directed')} (FORMAT PARQUET,PARTITION_BY(part),COMPRESSION ZSTD)""")
    for i in range(parts):
        export(con,f"""WITH ranked AS (SELECT seed,item_id,n_ab,cosine,
            row_number() OVER(PARTITION BY seed ORDER BY n_ab DESC,item_id) r_count,
            row_number() OVER(PARTITION BY seed ORDER BY cosine DESC,n_ab DESC,item_id) r_cos,
            count_if(n_ab>=2) OVER(PARTITION BY seed ORDER BY cosine DESC,n_ab DESC,item_id
                ROWS UNBOUNDED PRECEDING) r2 FROM read_parquet({literal(work/'directed'/f'part={i}'/'*.parquet')}))
            SELECT seed,item_id,n_ab,cosine,
                (CASE WHEN r_count<={DEPTH} THEN r_count END)::USMALLINT r_count,
                (CASE WHEN r_cos<={DEPTH} THEN r_cos END)::USMALLINT r_cos,
                (CASE WHEN n_ab>=2 AND r2<={DEPTH} THEN r2 END)::USMALLINT r_cos2
            FROM ranked WHERE r_count<={DEPTH} OR r_cos<={DEPTH} OR (n_ab>=2 AND r2<={DEPTH})
            ORDER BY seed,item_id""",work/f"neighbors_{i}.parquet")
    export(con,f"FROM read_parquet({literal(work/'neighbors_*.parquet')}) ORDER BY seed,item_id",work/"graph.parquet")
    export(con,"FROM audience ORDER BY item_id",work/"audience.parquet")
    for name in ("graph","audience"):
        (work/f"{name}.parquet").replace(store/f"{name}.parquet")
    return stats


def prepare_seeds(con,scope,cut):
    """Кроме опоры берём до трёх просмотренных объектов, включая прежние контакты."""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE user_views AS
        SELECT user_id,item_id,max(event_time_offset_us) last_view FROM events
        SEMI JOIN {scope} USING(user_id) WHERE event_type='view' AND event_time_offset_us<{cut}
        GROUP BY user_id,item_id""")
    con.execute("""CREATE OR REPLACE TEMP TABLE seed_locations AS
        SELECT v.*,s.microcat_id,s.region_id FROM user_views v JOIN snapshot s USING(item_id)""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE seeds AS
        SELECT request_id,anchor_item_id AS seed,0 AS slot FROM {scope}
        UNION ALL SELECT q.request_id,v.item_id AS seed,row_number() OVER(PARTITION BY q.request_id
            ORDER BY v.last_view DESC,v.item_id)::INT AS slot FROM seed_locations v
        JOIN {scope} q USING(user_id,microcat_id,region_id) WHERE v.item_id<>q.anchor_item_id
        QUALIFY slot<=3""")
    con.execute("DROP TABLE seed_locations")
    con.execute("DROP TABLE user_views")


def select_edges(con,order,support):
    if order not in ("count","cosine") or support not in (1,2):
        raise ValueError("Неизвестная конфигурация графа")
    rank = "r_count" if order=="count" else ("r_cos" if support==1 else "r_cos2")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE edges AS SELECT seed,item_id,n_ab,cosine,{rank} AS raw_rank
        FROM neighbors WHERE n_ab>={support} AND {rank} IS NOT NULL
        AND seed IN (SELECT DISTINCT seed FROM seeds)""")


def proposals(con,mode,batch=0,batches=1):
    if mode not in ("A","B"):
        raise ValueError(mode)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE proposed AS
        SELECT s.request_id,s.slot,e.* FROM
        (FROM seeds WHERE hash(request_id)%{batches}={batch} AND (slot=0 OR {mode=='B'})) s
        JOIN edges e USING(seed)""")


def rank_candidates(con,mode):
    allowed = eligible_rows("proposed","p.*")
    previous = con.execute("SELECT current_setting('disabled_optimizers')").fetchone()[0]
    con.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE allowed AS "+allowed)
    finally:
        con.execute("SET disabled_optimizers=?",[previous])
    # Ранг в голосовании сжимается после персональных исключений.
    order = "vote DESC,n_ab DESC,item_id" if mode=="B" else "anchor_rank"
    return f"""WITH per_seed AS (
        SELECT *,row_number() OVER(PARTITION BY request_id,slot ORDER BY raw_rank) r FROM allowed),
        combined AS (
        SELECT request_id,item_id,max(n_ab) n_ab,max(cosine) cosine,
            count(*)::UTINYINT supporting_seeds,count_if(n_ab=1)::UTINYINT singleton_seeds,bool_or(slot=0) anchor_link,
            max(n_ab) FILTER(WHERE slot=0) anchor_n_ab,max(cosine) FILTER(WHERE slot=0) anchor_cosine,
            min(r) FILTER(WHERE slot=0) anchor_rank,
            fsum((CASE WHEN slot=0 THEN 1.0 ELSE 0.5 END)/(60+r) ORDER BY slot) vote
        FROM per_seed GROUP BY request_id,item_id)
        SELECT *,row_number() OVER(PARTITION BY request_id ORDER BY {order})::USMALLINT c02_rank
        FROM combined"""


def hybrid(generator,ready,source,quota):
    if not quota:
        return list(generator)
    protected = ready[:10]
    used = set(protected)
    prefix = [i for i in source if i not in used][:quota]
    return cascade(protected,prefix,generator)


def feature_sql(output, evidence):
    """SQL для выбранных запросов. output можно заранее ограничить по request_id."""
    return f"""WITH candidates AS (
        SELECT request_id,unnest(items) item_id,generate_subscripts(items,1) AS position,
            unnest(c01_ranks) c01_rank FROM {output})
        SELECT p.*,e.c02_rank,e.n_ab,e.cosine,coalesce(e.supporting_seeds,0) supporting_seeds,
            coalesce(e.singleton_seeds,0) singleton_seeds,coalesce(e.anchor_link,false) anchor_link,
            e.anchor_n_ab,e.anchor_cosine,e.anchor_rank,e.vote
        FROM candidates p LEFT JOIN {evidence} e USING(request_id,item_id)"""
