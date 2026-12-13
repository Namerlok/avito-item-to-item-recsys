"""Контрольные точки одного последовательного запуска. Маркер публикуется последним."""

import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

from .storage import ROOT, digest, write_json

SCHEMA = 1


def fingerprint(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def key(stage, dependencies, *modules):
    code = {name: digest(Path(__file__).with_name(name + ".py"))
            for name in ("cache", "storage", *modules)}
    return fingerprint(dict(schema=SCHEMA, stage=stage, dependencies=dependencies,
                            code=code, lock=digest(ROOT / "requirements.lock.txt")))


def outputs(paths):
    result = {}
    for path in paths:
        if path.suffix == ".parquet":
            pq.read_metadata(path)
        if not path.stat().st_size:
            raise ValueError(f"Пустой файл {path}")
        result[path.name] = digest(path)
    return result


def valid(marker, signature, paths):
    if os.environ.get("RECSYS_NO_CACHE") == "1":
        return False
    try:
        data = json.loads(marker.read_text())
        return (isinstance(data, dict) and data.get("key") == signature
                and data.pop("checksum", None) == fingerprint(data)
                and data.get("outputs") == outputs(paths))
    except (OSError, ValueError):
        return False


def complete(marker, signature, paths, **metadata):
    data = dict(**metadata, key=signature, outputs=outputs(paths))
    write_json(marker, dict(**data, checksum=fingerprint(data)))


def publish_slice(stage, target, signature, files, **metadata):
    target.mkdir(exist_ok=True, parents=True)
    for path in files:
        (stage / path.name).replace(path)
    complete(target / "manifest.json", signature, files, **metadata)
