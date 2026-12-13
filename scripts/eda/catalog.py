"""Пересечение каталогов, устойчивость атрибутов и аудит популярности."""

from common import OUT, connect, distribution, emit, measured

con = connect()
with measured("item_metadata"):
    # Сохраняем число событий каждой наблюдаемой версии метаданных.
    con.execute("""create or replace table item_versions as select i,m,l,r,
        count(*)::int n from events group by all""")
    con.execute("""create or replace table item_stats as select i,count(*)::int users,
        sum(n)::bigint n,count_if(v>0)::int viewers,count_if(f>0)::int favoriters,
        count_if(msgs>0)::int senders from pairs group by i""")
    emit(con,"item_types",f"""select {distribution('users')}, count_if(viewers>0) viewed,
        count_if(favoriters>0) favorited,count_if(senders>0) contacted from item_stats""")
    emit(con,"catalog_overlap","""select count_if(c.item_id is null) history_only,
       count_if(s.i is null) catalog_only,count_if(c.item_id is not null and s.i is not null) common
       from catalog c full join item_stats s on c.item_id=s.i""")
    emit(con,"meta_conflicts","""with flags as (
        select v.i,sum(n) n,
          sum(n) filter(where v.m is distinct from c.microcat_id) cm,
          sum(n) filter(where v.l is distinct from c.location_id) cl,
          sum(n) filter(where v.r is distinct from c.region_id) cr
        from item_versions v join catalog c on c.item_id=v.i group by v.i)
        select sum(n)::bigint shared_events,count_if(cm>0) items_m,count_if(cl>0) items_l,
        count_if(cr>0) items_r,coalesce(sum(cm),0)::bigint events_m,
        coalesce(sum(cl),0)::bigint events_l,coalesce(sum(cr),0)::bigint events_r from flags""")
    emit(con,"meta_changes","""with f as (select i,count(*) variants,
       min(m) is distinct from max(m) or (count(m)>0 and count(m)<count(*)) chm,
       min(l) is distinct from max(l) or (count(l)>0 and count(l)<count(*)) chl,
       min(r) is distinct from max(r) or (count(r)>0 and count(r)<count(*)) chr
       from item_versions group by i)
       select count_if(variants>1) changed,count_if(chm) microcat,count_if(chl) loc,
       count_if(chr) region,max(variants) max_variants from f""")
    emit(con,"history_location","""select count(*) locations,count_if(n>1) multiregion,
        count_if(missing>0) with_unknown from (select l,count(distinct r) n,
        count_if(r is null) missing from item_versions group by l)""")
    emit(con,"catalog_location_missing","""select count_if(known>0 and missing>0) mixed,
        count_if(known=0) entirely_unknown from (select location_id,count(region_id) known,
        count_if(region_id is null) missing from catalog group by 1)""")
    emit(con,"known_groups",f"""select {distribution('size')},count_if(size<11) under11,
       count_if(size<101) under101 from catalog_groups where region_id is not null""")
    con.execute(f"""copy (from catalog_groups order by microcat_id,region_id)
         to '{OUT / 'catalog_groups.tsv'}' (header,delimiter '\t')""")
