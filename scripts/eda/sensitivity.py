"""Проверки повторов, правого цензурирования и приближения активности."""

from common import connect, emit, measured

con = connect()
with measured("sensitivity"):
    con.execute("""create or replace temp table last_seen as select i,max(t) t from events group by i""")
    emit(con,"recency_proxy","""select w.days,count(*) observed,count(c.item_id) in_catalog
        from (values (1),(7),(28)) w(days) join last_seen s on s.t>=-86400*w.days
        left join catalog c on c.item_id=s.i group by 1 order by 1""")
    emit(con,"unknown_geo","""select location_id,count(*) n from catalog
        where region_id is null group by 1 order by 2 desc""")
    emit(con,"strict_repeat","""select count(*) pairs_with_view,count_if(first_t<last_t) repeated_seconds
        from (select s.u,s.i,min(h.t) first_t,max(h.t) last_t from message_stats s
        join events h on h.u=s.u and h.i=s.i and h.e=1 and h.t<s.fm group by s.u,s.i)""")
    for col in ("fv","ff"):
        emit(con,"user_conversion_"+col,f"""select count(*) users,count_if(converted) converted
            from (select u,bool_or(coalesce(fm>{col} and fm<={col}+86400,false)) converted
            from pairs where {col}+86400<0 and (fm is null or fm>{col}) group by u)""")
    emit(con,"view_only_once","""select count_if(v>1) repeated_raw,count_if(fv<lv) repeated_distinct_seconds
        from pairs where v>0""")
    emit(con,"user_overlap","""select count(distinct s.u) small_users,
        count(distinct e.u) extra_users_with_additional_queries,
        count(e.request_id) extra_queries_for_small_users_excluding_small
        from (select distinct u from rq where small) s
        left join (from rq where not small) e on s.u=e.u""")
