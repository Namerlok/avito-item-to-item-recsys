"""SQL дополнительных признаков. На входе только ключи сотни и источники на T."""

from .covisit import prepare_seeds

HOUR = 3600000000
DAY = 24 * HOUR
GROUPS = {
    "A": "views_1h views_6h views_7d viewers_6h viewers_7d trend_6h trend_24h share_6_24 share_24_168 viewer_ratio",
    "B": "pct_views pct_contacts pct_viewers group_share local_share anchor_ratio anchor_log_diff",
    "C": "first_age last_age last_view_age last_fav_age last_msg_age observed_days span_hours views_per_day",
    "D": "pair_days pair_span user_items_6h user_items_24h group_items pair_share location_share after_anchor gap_hours later_items",
    "E": "anchor_audience from_anchor to_anchor seq_overlap sum_support avg_support best_neighbor shared_edge",
    "R": "observed_7d observed_28d viewed_24h group_viewers_24h density_24h",
}
GROUPS = {k:v.split() for k,v in GROUPS.items()}


def context(con, cut):
    con.execute(f"""CREATE TEMP VIEW past AS SELECT * FROM events WHERE event_time_offset_us<{cut}""")
    con.execute("""CREATE TEMP TABLE scope AS SELECT * FROM requests SEMI JOIN keys USING(request_id)""")
    con.execute("""CREATE TEMP TABLE wanted AS SELECT DISTINCT item_id FROM keys""")
    con.execute("""CREATE TEMP TABLE pairs AS SELECT k.*,q.user_id,q.anchor_item_id,q.anchor_view_offset_us,
        q.microcat_id,q.region_id,s.location_id FROM keys k JOIN scope q USING(request_id)
        JOIN snapshot s USING(item_id)""")
    con.execute("""CREATE TEMP VIEW volume AS SELECT s.item_id,s.region_id,s.microcat_id,s.location_id,
        coalesce(i.views_24,0) v,coalesce(i.buyers_24,0) u,coalesce(i.messages_24,0) m
        FROM snapshot s LEFT JOIN stats i USING(item_id)""")


def dynamics(con, cut):
    # Как в B03, удаляем точные повторы всех полей события.
    return f"""WITH ticks AS (SELECT DISTINCT * FROM past SEMI JOIN wanted USING(item_id)
        WHERE event_type='view' AND event_time_offset_us>={cut-2*DAY}),
        recent AS (SELECT item_id,count_if(event_time_offset_us>={cut-HOUR}) v1,
        count_if(event_time_offset_us>={cut-6*HOUR}) v6,
        count_if(event_time_offset_us>={cut-12*HOUR} AND event_time_offset_us<{cut-6*HOUR}) prev6,
        count_if(event_time_offset_us<{cut-DAY}) prev24,
        count(DISTINCT user_id) FILTER(WHERE event_time_offset_us>={cut-6*HOUR}) u6
        FROM ticks GROUP BY item_id),
        counts AS (SELECT item_id,coalesce(v1,0) views_1h,coalesce(v6,0) views_6h,
        coalesce(views_168,0) views_7d,coalesce(u6,0) viewers_6h,coalesce(buyers_168,0) viewers_7d,
        coalesce(prev6,0) p6,coalesce(prev24,0) p24,coalesce(views_24,0) v,coalesce(buyers_24,0) u
        FROM wanted LEFT JOIN recent USING(item_id) LEFT JOIN stats USING(item_id))
        SELECT request_id,item_id,views_1h,views_6h,views_7d,viewers_6h,viewers_7d,
        ln((views_6h+1)/(p6+1)) trend_6h,ln((v+1)/(p24+1)) trend_24h,
        views_6h/greatest(1,v) share_6_24,v/greatest(1,views_7d) share_24_168,
        u/greatest(1,v) viewer_ratio FROM keys JOIN counts USING(item_id)"""


def relative(con, cut):
    # Частотная таблица даёт одинаковую эмпирическую CDF всем объектам с одним значением.
    con.execute("CREATE TEMP TABLE volumes AS FROM volume WHERE region_id IS NOT NULL AND microcat_id IS NOT NULL")
    group = "microcat_id,region_id"
    for col in "vmu":
        con.execute(f"""CREATE TEMP TABLE dist_{col} AS WITH hist AS (
            SELECT {group},{col},count(*) n FROM volumes GROUP BY ALL)
            SELECT {group},{col},sum(n) OVER (PARTITION BY {group} ORDER BY {col}) /
                sum(n) OVER (PARTITION BY {group}) pct_{col} FROM hist""")
    return f"""WITH totals AS (SELECT {group},sum(v) total FROM volumes GROUP BY ALL),
        loc AS (SELECT {group},location_id,sum(v) local_total FROM volumes GROUP BY ALL),
        ranked AS (SELECT item_id,v,pct_v,pct_m,pct_u,v/greatest(total,1) group_share,
            v/greatest(local_total,1) local_share FROM volumes SEMI JOIN wanted USING(item_id)
            JOIN dist_v USING({group},v) JOIN dist_u USING({group},u) JOIN dist_m USING({group},m)
            JOIN totals USING({group}) JOIN loc USING({group},location_id))
        SELECT p.request_id,p.item_id,pct_v pct_views,pct_m pct_contacts,pct_u pct_viewers,
            group_share,local_share,(r.v+1)/(a.v+1) anchor_ratio,
            ln(r.v+1)-ln(a.v+1) anchor_log_diff
        FROM pairs p JOIN ranked r USING(item_id) JOIN volumes a ON a.item_id=p.anchor_item_id"""


def ages(con, cut):
    return f"""WITH times AS (SELECT item_id,min(event_time_offset_us) t0,max(event_time_offset_us) t1,
        max(event_time_offset_us) FILTER(WHERE event_type='view') tv,
        max(event_time_offset_us) FILTER(WHERE event_type='favorite') tf,
        max(event_time_offset_us) FILTER(WHERE event_type='first_text_message') tm,
        count(DISTINCT (({cut}-event_time_offset_us-1)//{DAY})) days_seen
        FROM past SEMI JOIN wanted USING(item_id) GROUP BY item_id)
        SELECT request_id,item_id,({cut}-t0)/{HOUR} first_age,({cut}-t1)/{HOUR} last_age,
        ({cut}-tv)/{HOUR} last_view_age,({cut}-tf)/{HOUR} last_fav_age,({cut}-tm)/{HOUR} last_msg_age,
        coalesce(days_seen,0) observed_days,(t1-t0)/{HOUR} span_hours,
        coalesce(views_all,0)/greatest(1,(t1-t0)/{DAY}) views_per_day
        FROM keys LEFT JOIN times USING(item_id) LEFT JOIN stats USING(item_id)"""


def personal(con, cut):
    con.execute("""CREATE TEMP TABLE visits AS SELECT user_id,item_id,max(event_time_offset_us) last_view,
        count(*) n FROM (SELECT DISTINCT * FROM past SEMI JOIN scope USING(user_id)
        WHERE event_type='view') GROUP BY user_id,item_id""")
    # Для момента t берём ближайший строго более поздний просмотр и размер его суффикса.
    con.execute("""CREATE TEMP TABLE timeline AS SELECT user_id,last_view,
        sum(count(*)) OVER(PARTITION BY user_id ORDER BY last_view DESC) remaining
        FROM visits GROUP BY user_id,last_view""")
    con.execute("""CREATE TEMP TABLE interactions AS SELECT h.request_id,h.item_id,h.active_days,h.first_us,
        h.last_us,h.view_rows,coalesce(t.remaining,0) n_later
        FROM personal_history h JOIN scope q USING(request_id)
        ASOF LEFT JOIN timeline t ON q.user_id=t.user_id AND h.last_us<t.last_view""")
    return f"""WITH users AS (SELECT user_id,count_if(last_view>={cut-6*HOUR}) n6,
        count_if(last_view>={cut-DAY}) n24 FROM visits GROUP BY user_id),
        located AS (SELECT q.request_id,s.location_id,count(*) cnt,sum(n) loc_views
        FROM visits JOIN snapshot s USING(item_id) JOIN scope q USING(user_id,microcat_id,region_id)
        GROUP BY q.request_id,s.location_id),
        sizes AS (SELECT request_id,sum(cnt) total_items,sum(loc_views) total FROM located GROUP BY request_id)
        SELECT p.request_id,p.item_id,coalesce(h.active_days,0) pair_days,
        (h.last_us-h.first_us)/{HOUR} pair_span,coalesce(n6,0) user_items_6h,coalesce(n24,0) user_items_24h,
        coalesce(total_items,0) group_items,coalesce(h.view_rows,0)/greatest(total,1) pair_share,
        coalesce(loc_views,0)/greatest(total,1) location_share,
        coalesce(h.last_us>p.anchor_view_offset_us,false) after_anchor,
        (h.last_us-p.anchor_view_offset_us)/{HOUR} gap_hours,h.n_later later_items
        FROM pairs p LEFT JOIN interactions h USING(request_id,item_id)
        LEFT JOIN users USING(user_id) LEFT JOIN sizes USING(request_id)
        LEFT JOIN located USING(request_id,location_id)"""


def graph(con, cut):
    prepare_seeds(con,"scope",cut)
    # Не более 4 x 128 строк на запрос. Только тот же порядок count, что и у C02-B.
    con.execute("""CREATE TEMP TABLE links AS SELECT request_id,slot,item_id,n_ab,r_count
        FROM seeds JOIN (SELECT seed,item_id,n_ab,r_count FROM neighbors WHERE r_count IS NOT NULL)
        USING(seed)""")
    return """WITH edges AS (SELECT request_id,item_id,max(n_ab) FILTER(WHERE slot=0) ab,
        sum(n_ab) sum_support,avg(n_ab) avg_support,min(r_count) best_neighbor,
        bool_or(n_ab>=2) shared_edge FROM links GROUP BY request_id,item_id)
        SELECT p.request_id,p.item_id,coalesce(a.buyers,0) anchor_audience,
        ab/nullif(a.buyers,0) from_anchor,ab/nullif(b.buyers,0) to_anchor,
        ab/nullif(a.buyers+b.buyers-ab,0) seq_overlap,
        sum_support,avg_support,best_neighbor,shared_edge
        FROM pairs p LEFT JOIN edges USING(request_id,item_id)
        LEFT JOIN audience a ON p.anchor_item_id=a.item_id LEFT JOIN audience b ON p.item_id=b.item_id"""


def catalog(con, cut):
    return f"""WITH last_seen AS (SELECT item_id,max(event_time_offset_us) t
        FROM past WHERE event_time_offset_us>={cut-28*DAY} GROUP BY item_id),
        sizes AS (SELECT microcat_id,region_id,count_if(t>={cut-7*DAY}) observed_7d,
        count(t) observed_28d,count_if(v>0) viewed_24h,sum(v) total FROM volume
        LEFT JOIN last_seen USING(item_id) GROUP BY microcat_id,region_id),
        viewers AS (SELECT microcat_id,region_id,count(DISTINCT user_id) n FROM
        (SELECT DISTINCT user_id,item_id FROM past WHERE event_type='view'
            AND event_time_offset_us>={cut-DAY}) JOIN snapshot USING(item_id)
        GROUP BY microcat_id,region_id)
        SELECT request_id,item_id,observed_7d,observed_28d,viewed_24h,
        coalesce(n,0) group_viewers_24h,total/greatest(1,observed_7d) density_24h
        FROM pairs JOIN sizes USING(microcat_id,region_id) LEFT JOIN viewers USING(microcat_id,region_id)"""


BUILDERS = dict(A=dynamics,B=relative,C=ages,D=personal,E=graph,R=catalog)
