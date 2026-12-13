"""Точные показатели поведения и сообщений с разбиением по покупателю."""

from common import WORK, connect, distribution, emit, measured, records, save

con = connect()
(WORK / "pairs").mkdir(exist_ok=True)
with measured("user_partitions"):
    duplicate_rows = 0
    for shard in range(32):
        con.execute(f"create or replace temp table h as from events where shard={shard}")
        duplicate_rows += con.execute("""select coalesce(sum(n-1),0) from
            (select count(*) n from h group by u,i,t,e,m,l,r having count(*)>1)""").fetchone()[0]
        con.execute("""create or replace temp table p as select u,i,count(*)::int n,
            count_if(e=1)::int v,count_if(e=2)::int f,count_if(e=3)::int msgs,
            min(t) filter(where e=1) fv,min(t) filter(where e=2) ff,
            min(t) filter(where e=3) fm, max(t) filter(where e=1) lv
            from h group by u,i""")
        con.execute(f"copy p to '{WORK / 'pairs' / f'{shard}.parquet'}' (format parquet,compression zstd)")
        def append(name, query):
            verb = f"create or replace table {name} as" if shard == 0 else f"insert into {name}"
            con.execute(f"{verb} {query}")

        append("user_stats", """with geo as (select u,count(distinct m) mc,
            count(distinct r) reg,count(distinct l) loc from h group by u)
            select u,sum(n)::bigint n,sum(v)::bigint views,count_if(v>0) viewed,
            sum(f)::bigint favs,sum(msgs)::bigint msgs, mc,reg,loc from p join geo using(u)
            group by u,mc,reg,loc""")
        append("message_stats", """select p.u,p.i,p.fm,p.msgs,
            count_if(e=1 and t<fm)::int prior_v,count_if(e=2 and t<fm)::int prior_f,
            count_if(e<>3 and t=fm)::int ties,
            fm-min(t) filter(where e=1 and t<fm) from_first,
            fm-max(t) filter(where e=1 and t<fm) from_last,
            fm-max(t) filter(where e=2 and t<fm) from_fav
            from h join (select * from p where msgs>0) p using(u,i) group by p.u,p.i,fm,p.msgs""")
    save("history_duplicates", {"extra_rows":int(duplicate_rows)})
    con.execute(f"create or replace view pairs as from read_parquet('{WORK / 'pairs/*.parquet'}')")
with measured("user_summaries"):
    emit(con,"history_total","""select count(*) pairs, sum(n)::bigint events,
        sum(v)::bigint views,sum(f)::bigint favorites,sum(msgs)::bigint messages from pairs""")
    emit(con,"user_types","""select count(*) users,count_if(views>0) viewers,
        count_if(favs>0) favoriters,count_if(msgs>0) senders from user_stats""")
    stats = {col:records(con, f"select {distribution(col)} from user_stats")[0]
             for col in ("n","viewed","favs","msgs","mc","reg","loc")}
    stats["views_per_viewed_pair"] = records(con, f"""select {distribution('v')},count_if(v>1) repeated
        from pairs where v>0""")[0]
    save("behavior",stats)
    emit(con,"heavy","""with ordered as (select *,row_number() over(order by n desc,u) pos,
        count(*) over() total,viewed*(viewed-1)//2 possible_pairs from user_stats)
        select count(*) users,sum(n)::bigint events,sum(possible_pairs)::bigint pairs,
        count_if(pos<=ceil(total*.001)) heavy_users,
        sum(n) filter(where pos<=ceil(total*.001))::bigint heavy_events,
        sum(possible_pairs) filter(where pos<=ceil(total*.001))::bigint heavy_pairs,
        min(n) filter(where pos<=ceil(total*.001)) threshold,
        max(viewed) max_viewed from ordered""")
    emit(con,"messages","""select count(*) pairs,sum(msgs)::bigint n_messages,
        count_if(msgs>1) repeated_pairs,count_if(prior_v>0) viewed,
        count_if(prior_f>0) favorited,count_if(prior_v>1) repeat_views,
        count_if(prior_v+prior_f=0) no_prior,count_if(ties>0) tied
        from message_stats""")
    msg = {}
    for col in ("prior_v","from_first","from_last","from_fav"):
        msg[col]=records(con,f"select {distribution(col)} from message_stats")[0]
        if col!="prior_v":
            msg[col]["bins"]=records(con,f"""select
            count_if({col}<=60) s60,count_if({col}<=300) s300,count_if({col}<=1800) s1800,
            count_if({col}<=3600) s3600,count_if({col}<=21600) s21600,
            count_if({col}<=86400) s86400,count_if({col}>86400) over24h from message_stats""")[0]
    save("message_intervals",msg)
    for col in ("fv","ff"):
        emit(con,"conversion_"+col,f"""select count(*) exposed,
            count_if({col}+86400>=0) censored,
            count_if({col}+86400<0 and fm<={col}) prior_or_tied,
            count_if({col}+86400<0 and (fm is null or fm>{col})) eligible,
            count_if({col}+86400<0 and fm>{col} and fm<={col}+86400) converted
            from pairs where {col} is not null""")
