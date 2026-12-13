"""B01: число строк просмотров до границы, затем знаковый item_id."""

import pyarrow.parquet as pq

from .eligibility import eligible_rows, query_capacity


def generate(con, destination, k, batches):
    query_capacity(con)
    # Даже если все исключения стоят в начале группы, первых k+blocked достаточно.
    con.execute(f"""CREATE OR REPLACE TEMP TABLE pool AS
        WITH bounds AS (
            SELECT microcat_id,region_id,{k}+max(blocked) lim FROM capacity GROUP BY ALL
        )
        SELECT s.*,row_number() OVER (PARTITION BY microcat_id,region_id
            ORDER BY view_count DESC,item_id ASC) AS group_position
        FROM snapshot s JOIN bounds USING (microcat_id,region_id)
        QUALIFY group_position<=lim""")
    writer = None
    try:
        for index in range(batches):
            con.execute(f"""CREATE OR REPLACE TEMP TABLE batch AS
                FROM capacity WHERE hash(request_id)%{batches}={index}""")
            con.execute(f"""CREATE OR REPLACE TEMP VIEW b01_proposals AS
                SELECT q.request_id,p.item_id,p.group_position
                FROM batch q JOIN pool p USING (microcat_id,region_id)
                WHERE p.group_position <= {k}+q.blocked""")
            allowed = eligible_rows("b01_proposals", "p.request_id,p.item_id,p.group_position", catalog="pool")
            # Формат сохраняет также запросы с недоступными кандидатами.
            reader = con.sql(f"""WITH allowed AS ({allowed}), ranked AS (
                SELECT request_id,list(item_id ORDER BY group_position)[:{k}] item_ids
                FROM allowed GROUP BY request_id)
                SELECT b.request_id,coalesce(r.item_ids,[]::INTEGER[]) item_ids
                FROM batch b LEFT JOIN ranked r USING(request_id) ORDER BY b.request_id
            """).to_arrow_reader(8192)
            if writer is None:
                writer = pq.ParquetWriter(destination, reader.schema, compression="zstd")
            for chunk in reader:
                writer.write_batch(chunk)
    finally:
        if writer is not None:
            writer.close()
