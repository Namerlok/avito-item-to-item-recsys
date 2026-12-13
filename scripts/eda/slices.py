"""Описательный аудит будущих сообщений на трёх полных суточных окнах.

Таблица будущих сообщений используется только в измерении покрытия.
Запросы и свойства объявлений фиксируются до открытия окна меток.
"""

from common import connect, measured, records, save

con = connect()
day = 86400
results = []
for days_before_end in (3, 2, 1):
    cut = -day * days_before_end
    with measured(f"historical_slice_day_{-days_before_end}"):
        # Отдельная проекция исключает доступ к признаку попадания в финальный каталог.
        con.execute(f"""create or replace temp view past as select u,i,m,r,l,t,e
            from events where t<{cut}""")
        con.execute(f"""create or replace temp table versions as
            select i,m,r,l,max(t) last_seen,count_if(e=1 and t>={cut}-7*86400)::int pop
            from past group by all""")
        con.execute("""create or replace temp table snapshot as
            with s as (select *,sum(pop) over(partition by i)::int views7
              from versions qualify row_number() over(partition by i order by
              last_seen desc,r nulls last,m,l)=1)
            select i,m,r,l,last_seen,views7,rank() over
              (partition by m,r order by views7 desc) pos,
              count(*) over(partition by m,r) group_size from s""")
        # Единица запроса — покупатель и группа по состоянию на границу.
        con.execute(f"""create or replace temp table anchors as select h.u,h.i,s.m,s.r,s.l,h.t
            from past h join snapshot s using(i)
            where h.e=1 and h.t>={cut}-21600 and s.r is not null
            qualify row_number() over(partition by h.u,s.m,s.r order by h.t desc,h.i)=1""")
        con.execute(f"""create or replace temp table future_msgs as
            select u,i,fm from message_stats where fm>={cut} and fm<{cut}+86400""")
        # Один запрос на группу, одно первое сообщение на (u,i).
        con.execute("""create or replace temp table positives as select a.u,s.i,a.m,a.r,
            a.l anchor_l,s.l target_l,s.views7,s.pos,s.group_size
            from future_msgs f join snapshot s using(i)
            join anchors a on a.u=f.u and a.m=s.m and a.r=s.r where a.i<>s.i""")
        con.execute("""create or replace temp table evidence as
            select p.u,p.i,count(h.t) n,count_if(h.e=1) v,count_if(h.e=2) fav,
            max(h.t) filter(where h.e=1) last_view from positives p
            left join past h on p.u=h.u and p.i=h.i group by p.u,p.i""")
        summary = records(con,f"""select count(*) positives,count_if(v>0) viewed,
            count_if(v>1) repeated,count_if(fav>0) favorited,count_if(n=0) new_to_user,
            count_if(last_view>={cut}-3600) h1,count_if(last_view>={cut}-21600) h6,
            count_if(last_view>={cut}-86400) h24,count_if(last_view>={cut}-259200) h72,
            count_if(anchor_l=target_l) same_location,count_if(pos<=100) top100_ties,
            count_if(pos<=ceil(group_size*.1)) top_decile_ties,
            avg(views7) avg_views7,median(views7) median_views7,
            median(pos::double/group_size) median_relative_rank
            from positives join evidence using(u,i)""")[0]
        summary.update(records(con,"""select count(*) snapshot_size,count_if(r is null) unknown_region,
            median(views7) snapshot_median_views7 from snapshot""")[0])
        summary.update(records(con,"""select count(*) anchors,count(distinct u) anchor_users,
            count_if(n=0) empty, max(n) max_targets, avg(n) avg_targets from
            (select a.u,a.m,a.r,count(p.i) n from anchors a left join positives p
            using(u,m,r) group by all)""")[0])
        summary["target_counts"]=records(con,"""select n,count(*) queries from
            (select a.u,a.m,a.r,count(p.i) n from anchors a left join positives p using(u,m,r)
            group by all) group by n order by n""")
        # Отдельный ретроспективный аудит: для неизвестных до T объектов
        # группу можно установить только постфактум по самому событию сообщения.
        summary.update(records(con,f"""with audit as (select f.u,f.i,h.m,h.r
            from future_msgs f join events h on h.u=f.u and h.i=f.i and h.t=f.fm and h.e=3
            where h.t>={cut} and h.t<{cut}+86400
            qualify row_number() over(partition by f.u,f.i order by h.r nulls last,h.m,h.l)=1)
            select count(*) audit_matched,count_if(s.i is null) audit_global_new
            from audit x join anchors a on a.u=x.u and a.m=x.m and a.r=x.r
            left join snapshot s on s.i=x.i where x.i<>a.i""")[0])
        summary["future_first_pairs"]=con.execute("select count(*) from future_msgs").fetchone()[0]
        summary["cut_seconds"]=cut
        assert summary["positives"]==sum(k["n"]*k["queries"] for k in summary["target_counts"])
        assert summary["anchors"]==sum(k["queries"] for k in summary["target_counts"])
        results.append(summary)
        save("slices",results)
