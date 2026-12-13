"""Агрегаты до границы и ограниченные пулы региональной и локальной популярности."""

from .storage import export, literal

HOURS = (24, 72, 168)
ALPHAS = (20, 100, 500)
B03 = [f"{kind}_{h}" for kind in ("views", "buyers") for h in (*HOURS, "all")]
B03 += [f"view_decay_{h}" for h in HOURS]
B04 = [f"{kind}_{h}" for kind in ("messages", "favorites") for h in (*HOURS, "all")]
B04 += [f"message_decay_{h}" for h in HOURS] + [f"conversion_{a}" for a in ALPHAS]


def windows(time, cut, hour, body, prefix):
    return [f"{body} FILTER (WHERE {time}>={cut-h*hour}) AS {prefix}_{h}" for h in HOURS]


def decays(time, cut, hour, prefix):
    return [f"fsum(pow(2.0,-({cut}-{time})/{hour*h}) ORDER BY {time}) AS {prefix}_{h}"
            for h in HOURS]


def item_features(con, source, cut, hour):
    day = 24 * hour
    con.execute(f"""CREATE OR REPLACE TEMP TABLE observations AS
        SELECT DISTINCT user_id,item_id,event_type,event_time_offset_us AS t,
                        microcat_id,region_id,location_id FROM {source}
        WHERE event_time_offset_us < {cut}""")
    con.execute("""CREATE OR REPLACE TEMP TABLE pairs AS SELECT item_id,user_id,
        min(t) FILTER(WHERE event_type='view') first_view,
        max(t) FILTER(WHERE event_type='view') last_view,
        min(t) FILTER(WHERE event_type='first_text_message') first_message,
        max(t) FILTER(WHERE event_type='favorite') last_favorite
        FROM observations GROUP BY item_id,user_id""")
    views = ["count(*)::INTEGER AS views_all", *windows("t",cut,hour,"count(*)","views"),
             *decays("t",cut,hour,"view_decay")]
    signals = []
    for name,time in (("buyers","last_view"),("favorites","last_favorite"),("messages","first_message")):
        signals += [f"count({time}) AS {name}_all", *windows(time,cut,hour,"count(*)",name)]
    signals += decays("first_message",cut,hour,"message_decay")
    mature = f"first_view<{cut-day} AND (first_message IS NULL OR first_message>first_view)"
    signals += [f"count(*) FILTER(WHERE {mature}) AS v", f"count(*) FILTER(WHERE {mature} AND first_message<=first_view+{day}) AS c"]
    return f"""WITH views AS (SELECT item_id,{','.join(views)} FROM observations
        WHERE event_type='view' GROUP BY item_id), signals AS (
        SELECT item_id,{','.join(signals)} FROM pairs GROUP BY item_id)
        SELECT signals.*,views.* EXCLUDE(item_id) FROM signals LEFT JOIN views USING(item_id)"""


def preferred_sql():
    return """WITH locations AS (SELECT q.request_id,p.location_id,
        count(*) AS n,max(p.last_view) last_view FROM past_locations p
        JOIN requests q USING(user_id,microcat_id,region_id)
        WHERE p.location_id IS NOT NULL GROUP BY q.request_id,p.location_id)
        SELECT request_id,location_id AS preferred FROM locations
        QUALIFY row_number() OVER(PARTITION BY request_id ORDER BY n DESC,last_view DESC,location_id)=1"""


def build(con, work, destination, cut, hour, parts=16):
    # Один проход по истории. Разбиение по объявлению сохраняет вместе дубли и пары.
    parts_dir = work/"partitioned"
    con.execute(f"""COPY (SELECT *,hash(item_id)%{parts} AS part FROM events
        WHERE event_time_offset_us<{cut}) TO {literal(parts_dir)}
        (FORMAT PARQUET,PARTITION_BY(part),COMPRESSION ZSTD)""")
    for idx in range(parts):
        source = f"read_parquet({literal(parts_dir/f'part={idx}'/'*.parquet')})"
        sql = item_features(con,source,cut,hour)
        export(con,sql,work/f"items_{idx}.parquet")
        # Одна строка на ранее просмотренный пользователем объект, включая опору и контакты.
        con.execute("""CREATE OR REPLACE TEMP TABLE query_views AS
            SELECT p.user_id,p.item_id,p.last_view FROM pairs p SEMI JOIN requests USING(user_id)
            WHERE p.last_view IS NOT NULL""")
        export(con,"""SELECT p.*,s.microcat_id,s.region_id,s.location_id FROM query_views p
            JOIN snapshot s USING(item_id)""",work/f"locations_{idx}.parquet")
    con.execute(f"CREATE TEMP VIEW past_locations AS FROM read_parquet({literal(work/'locations_*.parquet')})")
    export(con,preferred_sql()+" ORDER BY request_id",work/"preferred.parquet")
    conversions = [f"""CASE WHEN group_v>0 THEN
        (c+{a}*(group_c::DOUBLE/group_v))/(v+{a}) END AS conversion_{a}""" for a in ALPHAS]
    export(con,f"""WITH stats AS (
        SELECT s.item_id,s.microcat_id,s.region_id,s.location_id,i.* EXCLUDE(item_id),
            sum(c) OVER g AS group_c,sum(v) OVER g AS group_v
        FROM read_parquet({literal(work/'items_*.parquet')}) i JOIN snapshot s USING(item_id)
        WINDOW g AS (PARTITION BY microcat_id,region_id))
        SELECT *,{','.join(conversions)} FROM stats ORDER BY item_id""",work/"items.parquet")
    for name in ("items","preferred"):
        (work/f"{name}.parquet").replace(destination/f"{name}.parquet")


def build_pool(con, score, local, path):
    if score not in B03+B04:
        raise ValueError(score)
    keys = "microcat_id,region_id" + (",location_id" if local else "")
    support = " AND v>0" if score.startswith("conversion_") else ""
    # Верхняя граница взята по региону, в том числе для локального пула.
    export(con,f"""WITH bounds AS (SELECT microcat_id,region_id,100+max(blocked) lim
        FROM capacity GROUP BY ALL), ranked AS (
        SELECT {keys},item_id,row_number() OVER(PARTITION BY {keys}
            ORDER BY {score} DESC,item_id) pos,lim FROM item_stats
        JOIN bounds USING(microcat_id,region_id) WHERE {score}>0{support})
        SELECT {keys},list(item_id ORDER BY pos) AS pool FROM ranked
        WHERE pos<=lim GROUP BY {keys} ORDER BY {keys}""",path)
