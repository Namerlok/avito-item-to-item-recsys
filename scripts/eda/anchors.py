"""Проверка условий выбора опоры и точный размер допустимой выдачи."""

from common import connect, distribution, emit, measured, records, save

con = connect()
with measured("anchor_context"):
    # Для сравнения с опорой из последних 6 ч достаточно максимумов этого окна.
    # Более ранние просмотры не могут оказаться позже опоры.
    con.execute("""create or replace temp table recent as
        from events where t>=-21600""")
    con.execute("""create or replace temp table recent_views as
        select u,i,m,r,t,listed,count(*) occurrences from recent where e=1 group by all""")
    con.execute("""create or replace temp table contacts as select p.u,c.microcat_id m,c.region_id r,
        count(*) contacted from pairs p join catalog c on p.i=c.item_id
        where p.msgs>0 group by all""")
    con.execute("""create or replace table anchor_info as
        with umax as (select u,max(t) last_event,max(t) filter(where e=1) last_view,
          max(t) filter(where e=1 and listed) last_listed from recent group by 1),
        mmax as (select u,m,max(t) last_m from recent_views group by 1,2),
        gmax as (select u,m,r,max(t) last_g,max(t) filter(where listed) last_ag
          from recent_views group by 1,2,3),
        matches as (select u,i,t,sum(occurrences) hits from recent_views group by 1,2,3)
        select q.*, us.u is not null in_history,p.n pair_events,p.lv,p.fm,
          s.n item_events,coalesce(mt.hits,0) hits,um.last_event,um.last_view,um.last_listed,
          mm.last_m,gm.last_g,gm.last_ag,
          case when q.size is null then 0 else
            q.size-1-coalesce(ct.contacted,0)+(p.fm is not null)::int end remaining
        from rq q left join user_stats us on q.u=us.u
        left join pairs p on q.u=p.u and q.i=p.i
        left join item_stats s on q.i=s.i
        left join matches mt on q.u=mt.u and q.i=mt.i and q.t=mt.t
        left join umax um on q.u=um.u
        left join mmax mm on q.u=mm.u and q.m=mm.m
        left join gmax gm on q.u=gm.u and q.m=gm.m and q.r=gm.r
        left join contacts ct on q.u=ct.u and q.m=ct.m and q.r=ct.r""")
    emit(con,"anchor_rule_pool","""with v as (
        select u,i,max(t) t from recent_views where listed and r is not null group by 1,2),
        eligible as (select v.*, p.fm from v left join pairs p using(u,i))
        select count(*) distinct_viewed_pairs,count_if(fm is null) uncontacted,
          count(q.request_id) matching_extra,count_if(q.request_id is not null and fm is null) matching_uncontacted
        from eligible left join rq q using(u,i,t)""")
    for table, cond in (("requests","small"), ("requests_extra","true")):
        con.execute(f"create or replace temp view q as from anchor_info where {cond}")
        keys = {"per_user":"u","per_anchor":"i","per_user_group":"u,m,r"}
        d={}
        for name,key in keys.items():
            d[name]=records(con,f"""select {distribution('n')},sum(n) filter(where n=1) singleton_queries
                 from (select count(*) n from q group by {key})""")[0]
        d["remaining"]=records(con,f"select {distribution('remaining')} from q")[0]
        save(table+"_multiplicity",d)
        emit(con,table+"_rules","""select count(*) n,count_if(m is not null) in_catalog,
            count_if(r is null) missing_region,count_if(in_history) in_history,
            count_if(hits>0) exact_view,count_if(hits>1) duplicate_view,
            count_if(pair_events=1) only_pair_event,count_if(item_events=1) only_item_event,
            count_if(fm is not null) contacted,count_if(fm<t) contacted_before_view,
            count_if(hits>0 and t=last_view) last_view,count_if(hits>0 and t=last_listed) last_listed,
            count_if(hits>0 and t=last_m) last_microcat,count_if(hits>0 and t=last_g) last_group,
            count_if(hits>0 and t=last_ag) last_active_group,count_if(hits>0 and t=lv) last_pair,
            count_if(t<last_event) later_event,count_if(t>=-3600) h1,count_if(t>=-21600) h6,
            count_if(size<11) under11,count_if(size<101) under101,
            count_if(remaining<10) cannot10,count_if(remaining<100) cannot100 from q""")
