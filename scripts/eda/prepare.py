"""Разбиение по пользователям для точных агрегаций и контроля памяти."""

from common import WORK, connect, emit, measured

con = connect()
with measured("prepare"):
    valid = con.execute("""select count(*) from history where event_time_offset_us%1000000<>0
       or event_type not in ('view','favorite','first_text_message') or event_type is null""").fetchone()[0]
    assert valid == 0
    assert con.execute("select count(*)=count(distinct item_id) from catalog").fetchone()[0]
    con.execute(f"""copy (select h.user_id u,h.item_id i,
      (event_time_offset_us//1000000)::int t,
      (case event_type when 'view' then 1 when 'favorite' then 2 else 3 end)::tinyint e,
      h.microcat_id m,h.location_id l,h.region_id r,c.item_id is not null listed,
      (hash(h.user_id)%32)::int shard from history h left join catalog c using(item_id))
      to '{WORK / "shards"}' (format parquet, partition_by(shard),overwrite_or_ignore,
      compression zstd, row_group_size 122880)""")
    con.execute(f"""create or replace view events as select * from read_parquet(
        '{WORK / 'shards/shard=*/*.parquet'}',hive_partitioning=true)""")
    con.execute("""create or replace table rq as
        select x.request_id, x.user_id u, x.anchor_item_id i,
          (x.anchor_view_offset_us//1000000)::int t, c.microcat_id m,c.region_id r,
          c.location_id l, g.size, s.request_id is not null small, hash(x.user_id)%32 shard
        from requests_extra x left join catalog c on c.item_id=x.anchor_item_id
        left join catalog_groups g using(microcat_id,region_id)
        left join requests s using(request_id)""")
    for table in ('requests','requests_extra'):
        emit(con, table+'_keys', f"""select count(*) n,count(distinct request_id) ids,
        count(distinct user_id) users,count(distinct anchor_item_id) anchors,
        count(distinct (user_id,anchor_item_id)) pairs,count(distinct (request_id,user_id,
            anchor_item_id,anchor_view_offset_us)) unique_rows from {table}""")
