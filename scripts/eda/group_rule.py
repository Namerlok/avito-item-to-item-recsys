"""Сверка последнего просмотра в группе по атрибутам финального каталога."""

from common import connect, emit, measured

con = connect()
with measured("anchor_catalog_rule"):
    con.execute("""create or replace temp table v as
        select u,i,c.microcat_id m,c.region_id r,max(t) t from events
        join catalog c on i=c.item_id where e=1 and t>=-21600 and c.region_id is not null
        group by all""")
    con.execute("""create or replace temp table latest as
        select u,m,r,t,i,count(*) over(partition by u,m,r) ties,
        row_number() over(partition by u,m,r order by i) pick
        from (from v qualify t=max(t) over(partition by u,m,r))""")
    for name,cond in (("requests","small"),("requests_extra","true")):
        emit(con,name+"_catalog_rule",f"""select count(*) n,count_if(k.i is not null) latest,
            count_if(k.ties>1) tied_queries,count_if(k.pick=1) deterministic
            from (from rq where {cond}) q left join latest k using(u,i,t,m,r)""")
    emit(con,"group_rule_pool","""select count_if(pick=1) eligible_groups,
        count(distinct u) eligible_users,count_if(pick=1 and ties>1) tied_groups,
        count(q.request_id) matched_any_tie,count_if(pick=1 and q.request_id is not null) matched_pick
        from latest left join rq q using(u,i,t,m,r)""")
