"""Проверка полей, временная сетка и размеры групп каталога."""

import pyarrow.parquet as pq

from common import HOUR, TABLES, connect, distribution, emit, measured, records, save

con = connect()
with measured("overview"):
    profiles = {}
    for table in TABLES:
        schema = pq.ParquetFile(f"data/raw/{table}.parquet").schema_arrow
        fields = ["count(*) n"]
        for field in schema:
            col = field.name
            fields.append(f"count(*)-count({col}) null_{col}")
            if col.endswith("_id") and col != "request_id":
                for tag, cond in [("negative", "<0"), ("zero", "=0"), ("minus_one", "=-1")]:
                    fields.append(f"count_if({col}{cond}) {tag}_{col}")
            if col in ("request_id", "event_type"):
                fields.append(f"count_if(trim({col})='') empty_{col}")
        profiles[table] = dict(schema={f.name: str(f.type) for f in schema},
                               **records(con, f"select {','.join(fields)} from {table}")[0])
    save("profiles", profiles)
    emit(con, "time_extent", """select min(event_time_offset_us) lo, max(event_time_offset_us) hi,
        count_if(event_time_offset_us>=0) nonnegative, count_if(event_time_offset_us%1000000<>0) subsecond
        from history""")
    emit(con, "hours", f"""select floor(event_time_offset_us/{HOUR})::integer as hour,
        event_type, count(*) n from history group by all order by 1,2""")
    emit(con, "seconds", """with ticks as (select distinct event_time_offset_us t from history),
        gaps as (select t-lag(t) over(order by t) gap from ticks)
        select count(*) occupied_ticks, max(gap)/1e6 max_gap_s, count_if(gap>60e6) gaps_over_min from gaps""")
    con.execute("""create or replace table catalog_groups as select microcat_id,region_id,count(*) size
                   from catalog group by all""")
    emit(con, "catalog_summary", """select count(*) n, count(distinct item_id) items,
        count(distinct microcat_id) microcats,count(distinct location_id) locations,
        count(distinct region_id) regions from catalog""")
    emit(con, "catalog_groups_stats", f"""select {distribution('size')}, count_if(size<11) under11,
         count_if(size<101) under101 from catalog_groups""")
    emit(con, "big_groups", "from catalog_groups order by size desc,microcat_id,region_id limit 10")
    emit(con, "location", """select count(*) locations,count_if(n>1) multiregion,max(n) max_regions
        from (select location_id,count(distinct region_id) n from catalog group by 1)""")
    for table in ("requests", "requests_extra"):
        emit(con, table+"_hours", f"""select floor(anchor_view_offset_us/{HOUR})::integer as hour,
            count(*) n from {table} group by all order by 1""")
        emit(con, table+"_age", f"""select min(anchor_view_offset_us) lo, max(anchor_view_offset_us) hi,
            {distribution(f'(-anchor_view_offset_us/{HOUR})')} from {table}""")
    emit(con, "subset", """select (select count(*) from (from requests except all from requests_extra)) missing""")
