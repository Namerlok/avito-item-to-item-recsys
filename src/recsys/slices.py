"""Исторический каталог, локальные запросы и независимая разметка."""

from .eligibility import eligible_rows
from .storage import export, literal, parquet, record


def build_slice(con, history, directory, name, cut, anchor_window, horizon):
    directory.mkdir(parents=True, exist_ok=True)
    parquet(con, "events", history)
    con.execute(f"CREATE TEMP VIEW past AS FROM events WHERE event_time_offset_us < {cut}")
    # Одна строка на наблюдавшуюся версию. Сумма просмотров охватывает все версии.
    con.execute("""
        CREATE TEMP TABLE versions AS
        SELECT item_id, microcat_id, region_id, location_id, max(event_time_offset_us) last_seen_us,
               count_if(event_type='view') views
        FROM past GROUP BY ALL
    """)
    export(con, """
        SELECT item_id, microcat_id, region_id, location_id, last_seen_us,
               sum(views) OVER (PARTITION BY item_id)::BIGINT view_count
        FROM versions
        QUALIFY row_number() OVER (PARTITION BY item_id ORDER BY last_seen_us DESC,
            region_id ASC NULLS LAST, microcat_id ASC NULLS LAST, location_id ASC NULLS LAST)=1
        ORDER BY item_id
    """, directory / "snapshot.parquet")
    con.execute("DROP TABLE versions")
    parquet(con, "snapshot", directory / "snapshot.parquet")
    export(con, """SELECT DISTINCT user_id,item_id FROM past WHERE event_type='first_text_message'
        ORDER BY user_id,item_id""", directory / "contacts.parquet")
    parquet(con, "contacts", directory / "contacts.parquet")
    con.execute(f"""CREATE TEMP TABLE recent AS
        SELECT h.user_id,h.item_id,h.event_time_offset_us,s.microcat_id,s.region_id,s.location_id
        FROM past h JOIN snapshot s USING(item_id)
        WHERE h.event_type='view' AND h.event_time_offset_us >= {cut-anchor_window}""")
    counts = record(con, """SELECT count(*) recent_views,
        count_if(microcat_id IS NULL OR region_id IS NULL) excluded_view_rows,
        count(DISTINCT (user_id,microcat_id,region_id))
          FILTER (WHERE microcat_id IS NULL OR region_id IS NULL) excluded_user_groups
        FROM recent""")
    export(con, f"""WITH chosen AS (
        SELECT * FROM recent WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY user_id,microcat_id,region_id
            ORDER BY event_time_offset_us DESC,item_id)=1
    ), activity AS (SELECT user_id,count(*) past_events FROM past GROUP BY user_id)
    SELECT concat_ws(':',{literal(name)},user_id,microcat_id,region_id) request_id,
        user_id,item_id AS anchor_item_id,event_time_offset_us AS anchor_view_offset_us,
        microcat_id,region_id,location_id,past_events
    FROM chosen JOIN activity USING(user_id) ORDER BY request_id""", directory / "requests.parquet")
    parquet(con, "requests", directory / "requests.parquet")
    # Будущее открывается здесь. Ранний контакт исключит пару общим фильтром.
    con.execute(f"""CREATE TEMP TABLE proposals AS
        WITH future AS (SELECT user_id,item_id,min(event_time_offset_us) first_message_us
            FROM events WHERE event_type='first_text_message'
                AND event_time_offset_us >= {cut} AND event_time_offset_us < {cut+horizon}
            GROUP BY user_id,item_id)
        SELECT q.request_id,f.item_id,f.first_message_us
        FROM future f JOIN snapshot s USING(item_id)
        JOIN requests q USING(user_id,microcat_id,region_id)""")
    valid = eligible_rows("proposals", "p.request_id,p.item_id,p.first_message_us")
    export(con, valid + " ORDER BY p.request_id,p.item_id", directory / "labels.parquet")
    parquet(con, "labels", directory / "labels.parquet")
    counts.update(record(con, """SELECT
        (SELECT count(*) FROM snapshot) catalog_items,
        (SELECT count(*) FROM contacts) prior_contacts,
        (SELECT count(*) FROM requests) requests,
        (SELECT count(DISTINCT user_id) FROM requests) users,
        (SELECT count(DISTINCT request_id) FROM labels) positives,
        (SELECT count(*) FROM labels) labels"""))
    if con.execute(f"""SELECT
        (SELECT count(*)-count(DISTINCT item_id) FROM snapshot)
        + (SELECT count(*) FILTER(WHERE last_seen_us >= {cut}) FROM snapshot)
        + (SELECT count(*)-count(DISTINCT request_id) FROM requests)
        + (SELECT count(*) FILTER(WHERE anchor_view_offset_us NOT BETWEEN {cut-anchor_window} AND {cut-1}) FROM requests)
        + (SELECT count(*)-count(DISTINCT (request_id,item_id)) FROM labels)
        + (SELECT count(*) FILTER(WHERE first_message_us NOT BETWEEN {cut} AND {cut+horizon-1}) FROM labels)
    """).fetchone()[0]:
        raise ValueError("Нарушена структура временного среза")
    invalid_anchors = con.execute("""SELECT count(*) FROM requests q LEFT JOIN snapshot s
        ON q.anchor_item_id=s.item_id WHERE s.item_id IS NULL OR q.microcat_id IS NULL
        OR q.region_id IS NULL OR q.region_id IS DISTINCT FROM s.region_id
        OR q.microcat_id IS DISTINCT FROM s.microcat_id""").fetchone()[0]
    checked_labels = con.execute(f"SELECT count(*) FROM ({eligible_rows('labels')})").fetchone()[0]
    if invalid_anchors or checked_labels != counts["labels"]:
        raise ValueError("Недопустимая опора или целевая метка")
    return counts
