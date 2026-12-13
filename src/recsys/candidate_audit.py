"""Полная генерация и аудит победителей пакетами с ограничением памяти."""

from hashlib import sha256
import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import candidate_experiment as exp
from .eligibility import eligible_rows
from .fusion import reorder
from .history_experiment import METRICS
from .storage import ROOT, export, literal, parquet, record, write_json


def filled(left,right):
    return f"list_concat({left},list_filter({right},lambda i:NOT list_contains({left},i)))[:100]"


def prepare(con,store,work,*,sources=None):
    winners = ([{"hybrid": row} for row in sources] if sources is not None
               else [exp.selection(f) for f in ("b03","b04","b05")])
    keys = sorted({(r["score"],loc) for rows in winners for r in rows.values()
                   for loc in (r["location"],"regional")})
    exp.personal(con,"context")
    columns = ["q.request_id","coalesce(h,[]::INTEGER[]) h","coalesce(h72,[]::INTEGER[]) h72","b.item_ids p"]
    joins = ["JOIN b01 b USING(request_id)","LEFT JOIN personal USING(request_id)"]
    for index,(score,loc) in enumerate(keys):
        exp.pool(con,score,loc,store,work)
        alias = f"s{index}"
        # Один список на запрос. Избегаем одновременного раскрытия нескольких источников.
        export(con,exp.list_query("context",score,loc)+" ORDER BY request_id",work/(alias+".parquet"))
        columns.append(f"{alias}.items AS {score}_{loc}")
        joins.append(f"JOIN read_parquet({literal(work/(alias+'.parquet'))}) {alias} USING(request_id)")
    sql = f"SELECT {','.join(columns)} FROM context q {' '.join(joins)} ORDER BY q.request_id"
    export(con,sql,work/"inputs.parquet")
    parquet(con,"full_inputs",work/"inputs.parquet")
    return winners


def source_column(row):
    col = row["score"]+"_"+row["location"]
    if row["mode"].startswith("regional_"):
        return filled(col,row["score"]+"_regional")
    return col


def family_prediction(row):
    col = source_column(row)
    if row["mode"]=="source":
        return col
    quota = int(row["mode"].split("h")[-1])
    return filled(filled(f"h[:{quota}]",col),"p")


def verify(con,path,s,ref,fixed):
    parquet(con,"output_lists",path)
    stats = record(con,"""SELECT count(*) requests,count(DISTINCT request_id) unique_requests,
        sum(len(items))::BIGINT positions,min(len(items)) shortest,max(len(items)) longest,
        count_if(len(items)=100) full_100 FROM output_lists""")
    invalid = con.execute(f"""SELECT count(*) FROM output_lists o FULL JOIN capacity c USING(request_id)
        WHERE o.request_id IS NULL OR c.request_id IS NULL OR items IS NULL
          OR len(list_distinct(items))<>len(items)
          OR len(items){'<>' if fixed else '>'}least(100,c.available)""").fetchone()[0]
    if invalid or stats["requests"]!=591198 or stats["unique_requests"]!=591198:
        raise ValueError(f"Длина, повторы или пропущенные запросы: {stats}")
    # Одна партия содержит не более 100 позиций на запрос. Порядок соединений:
    # сначала запрос по request_id, затем объект по item_id, потом прежний контакт.
    original = con.execute("SELECT current_setting('disabled_optimizers')").fetchone()[0]
    con.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
    try:
        for i in range(16):
            con.execute(f"""CREATE OR REPLACE TEMP TABLE audit_entries AS
                SELECT request_id,unnest(items) item_id FROM output_lists WHERE hash(request_id)%16={i}""")
            sql = eligible_rows("audit_entries")
            if con.execute(f"SELECT (SELECT count(*) FROM audit_entries)<>(SELECT count(*) FROM ({sql}))").fetchone()[0]:
                raise ValueError("Недопустимый кандидат")
    finally:
        con.execute("SET disabled_optimizers=?",[original])
    lists = [items for items, in con.execute("""SELECT items FROM output_lists SEMI JOIN fast
        USING(request_id) ORDER BY request_id""").fetchall()]
    row,_ = exp.scores(lists,s)
    for key in (*METRICS.values(),"pairs","from_7564","recall_known","recall_new","mean_length"):
        np.testing.assert_allclose(row[key],ref[key],atol=1e-12,rtol=0)
    stats["positive_metrics"] = row
    return stats


def ordered_candidates(con,spec,*,sources=None):
    src = exp.chosen_sources() if sources is None else sources
    columns = ",".join(source_column(r) for r in src)
    cur = con.execute(f"SELECT request_id,h,{columns},p,h72 FROM full_inputs ORDER BY request_id")
    while batch:=cur.fetchmany(512):
        result = []
        for q,h,v,m,l,p,h72 in batch:
            items = exp.fuse(spec,(h,v,m,l),p,h72)
            result.append((q,items,h72))
        yield result


def write_winners(con,selected,store,work):
    # Победители с одной и той же исходной конфигурацией проходят RRF один раз.
    groups = {}
    for row in selected.values():
        spec = dict(row["spec"])
        spec.pop("reorder",None)
        key = exp.spec_name(spec)
        groups.setdefault(key,(spec,{}))[1][row["variant"]] = row
    schema = pa.schema([("request_id",pa.string()),("items",pa.list_(pa.int32()))])
    outputs = {}
    for spec,variants in groups.values():
        hashes = {}
        for repeat in range(2):
            current = {name:sha256() for name in variants}
            writers = {}
            try:
                if repeat==0:
                    writers = {name:pq.ParquetWriter(work/(name+".parquet"),schema,compression="zstd")
                               for name in variants}
                for batch in ordered_candidates(con,spec):
                    ids = [r[0] for r in batch]
                    for name,row in variants.items():
                        arrays = [reorder(items,h72) if row["spec"].get("reorder") else items for _,items,h72 in batch]
                        if row["spec"].get("reorder") and any(set(a)!=set(b[1]) for a,b in zip(arrays,batch)):
                            raise ValueError("Состав сотни изменился")
                        table = pa.table([ids,arrays],schema=schema)
                        # Однозначное кодирование UTF-8 ключей и int32 списков с границами строк.
                        for col in table.columns:
                            for buf in col.chunk(0).buffers():
                                if buf is not None:
                                    current[name].update(struct.pack("<I",buf.size))
                                    current[name].update(buf)
                        if repeat==0:
                            writers[name].write_table(table)
            finally:
                for writer in writers.values():
                    writer.close()
            if repeat==0:
                hashes = {k:h.hexdigest() for k,h in current.items()}
            elif any(h.hexdigest()!=hashes[k] for k,h in current.items()):
                raise ValueError("Повторная генерация изменила выдачу")
        for name in variants:
            path = store/(name+".parquet")
            (work/path.name).replace(path)
            outputs[name] = (path,hashes[name])
    return outputs


def check_controls(con,report):
    result = {}
    for hours in (168,72):
        prefix = "h" if hours==168 else "h72[:100]"
        path = ROOT/f"artifacts/b02/decay_h{hours}_w3.parquet"
        stats = record(con,f"""WITH rebuilt AS (SELECT request_id,{filled(prefix,"p")} items FROM full_inputs)
            SELECT count(*) n,count_if(items IS DISTINCT FROM item_ids) differences FROM rebuilt
            FULL JOIN read_parquet({literal(path)}) USING(request_id)""")
        if stats["n"]!=591198 or stats["differences"]:
            raise ValueError(f"Контроль B02 {hours}/3 изменился")
        result[str(hours)] = stats
    write_json(report/"controls_audit.json",result)


def full_audit(con,s,store,report,work):
    winners = prepare(con,store,work)
    check_controls(con,report)
    results = {}
    for family,rows in zip(("b03","b04","b05"),winners):
        for role,row in rows.items():
            path = work/"family.parquet"
            expr = family_prediction(row)
            export(con,f"SELECT request_id,{expr} items FROM full_inputs ORDER BY request_id",path)
            results[family+"_"+role] = verify(con,path,s,row,role=="hybrid")
            path.unlink()
        write_json(report/(family+"_audit.json"),{k:v for k,v in results.items() if k.startswith(family)})
    selected = exp.selection("c01")
    outputs = write_winners(con,selected,store,work)
    for name,(path,checksum) in outputs.items():
        ref = next(r for r in selected.values() if r["variant"]==name)
        results[name] = dict(**verify(con,path,s,ref,True),ordered_sha256=checksum,bytes=path.stat().st_size)
    # Факторизованное хранение рангов. Порядок в массиве задаёт ранг после исключений.
    # Значения score разделяются всеми запросами группы и читаются из items.parquet.
    cols = ",".join(f"{source_column(row)} AS {key}" for row,key in zip(exp.chosen_sources(),"vml"))
    export(con,f"SELECT request_id,h,{cols} FROM full_inputs ORDER BY request_id",work/"sources.parquet")
    (work/"sources.parquet").replace(store/"sources.parquet")
    write_json(report/"audit.json",results)
