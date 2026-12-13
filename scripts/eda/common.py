"""Общие настройки, запись агрегатов и измерение ресурсов EDA."""

import json
import os
import resource
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import duckdb
import psutil

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("RECSYS_EDA_WORK", ROOT / "data/interim/eda"))
OUT = Path(os.environ.get("RECSYS_EDA_OUTPUT", ROOT / "reports/eda"))
HOUR = 3_600_000_000
DAY = 24 * HOUR
TABLES = ("catalog", "history", "requests", "requests_extra")


def connect():
    os.chdir(ROOT)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WORK / "analysis.duckdb"))
    con.execute("SET memory_limit='8GB'")
    con.execute("SET threads=6")
    con.execute("SET max_temp_directory_size='12GB'")
    con.execute(f"SET temp_directory='{WORK / 'spill'}'")
    con.execute("SET preserve_insertion_order=false")
    for name in TABLES:
        con.execute(f"CREATE OR REPLACE VIEW {name} AS FROM read_parquet('data/raw/{name}.parquet')")
    return con


def save(name, value):
    path = OUT / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def records(con, sql):
    cur = con.execute(sql)
    names = [col[0] for col in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


def emit(con, name, sql):
    save(name, records(con, sql))


def distribution(column):
    return f"""count({column}) n, min({column}) minimum, avg({column}) mean,
        median({column}) p50, quantile_cont({column},.75) p75,
        quantile_cont({column},.90) p90, quantile_cont({column},.95) p95,
        quantile_cont({column},.99) p99, max({column}) maximum"""


@contextmanager
def measured(name):
    start = time.monotonic()
    stop = threading.Event()
    proc = psutil.Process()
    peak = [proc.memory_info().rss]

    def poll():
        while not stop.wait(.25):
            peak[0] = max(peak[0], proc.memory_info().rss)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        row = dict(section=name, seconds=round(time.monotonic()-start, 2),
                   rss_gib=round(peak[0]/2**30, 3),
                   process_highwater_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 3))
        print(row, flush=True)
        with (OUT / "resources.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
