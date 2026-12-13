"""Файлы рабочих срезов и подключение к DuckDB."""

import hashlib
import tempfile
from functools import lru_cache
import json
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[2]


def settings(path=ROOT / "configs/validation.yaml"):
    return yaml.safe_load(Path(path).read_text())


def digest(path):
    path = Path(path)
    stat = path.stat()
    return _digest(path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=512)
def _digest(path, *version):
    # Повторное чтение в том же процессе нужно лишь после изменения файла.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def database(work, config):
    con = duckdb.connect()
    con.execute("SET threads = ?", [config["threads"]])
    con.execute("SET memory_limit = ?", [config["memory_limit"]])
    con.execute("SET temp_directory = ?", [str(Path(work) / "spill")])
    con.execute("SET max_temp_directory_size='12GB'")
    con.execute("SET preserve_insertion_order = false")
    return con


def parquet(con, name, path):
    con.execute(f"CREATE OR REPLACE TEMP VIEW {name} AS FROM read_parquet({literal(path)})")


def export(con, query, path):
    con.execute(f"COPY ({query}) TO {literal(path)} (FORMAT PARQUET, COMPRESSION ZSTD)")


def record(con, query):
    cur = con.execute(query)
    return dict(zip([c[0] for c in cur.description], cur.fetchall()[0]))


def write_json(path, data):
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(content)
        staged.replace(path)


def open_slice(con, directory, *, labels=False):
    for name in ("snapshot", "requests", "contacts"):
        parquet(con, name, directory / f"{name}.parquet")
    if labels:
        parquet(con, "labels", directory / "labels.parquet")
