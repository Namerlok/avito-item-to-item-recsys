"""Сверка двух сборок или сравнение с сохранённой выдачей v1.0.1."""

import argparse
import csv
import filecmp
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recsys import release as r
from recsys.release_output import FILES
from recsys.storage import ROOT, digest, write_json


def answers(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows) != ["request_id", "item_ids"]:
            raise ValueError(path)
        for key, items in rows:
            yield key, items.split()


def diff_lists(left, right):
    counts = Counter(dict(changed=0, changed_sets=0, changed_first=0, changed_positions=0,
                          replaced=0, intersection=0, jaccard=0.))
    lengths = Counter()
    for (q, a), (key, b) in zip(answers(left), answers(right), strict=True):
        if q != key or len(a) != len(b):
            raise ValueError(f"Изменились ключи или длина списка {q}")
        x, y = set(a), set(b)
        lengths[len(a)] += 1
        counts["changed"] += a != b
        counts["changed_sets"] += x != y
        counts["changed_first"] += a[:1] != b[:1]
        counts["changed_positions"] += sum(u != v for u, v in zip(a, b, strict=True))
        counts["replaced"] += len(y - x)
        counts["intersection"] += len(x & y)
        counts["jaccard"] += len(x & y) / len(x | y) if x else 1.
    n = sum(lengths.values())
    return dict(counts, lengths=dict(lengths), requests=n,
                means={k: counts[k]/n for k in ("changed", "changed_sets", "changed_first",
                                                "intersection", "jaccard")})


def control(directory):
    old = r.read(ROOT / "reports/final/audit.json")
    current = r.read(r.WORK / "audit.json")
    result = {}
    for key in FILES:
        left, right = (p / (key + ".csv") for p in (directory, ROOT / "submissions"))
        if digest(left) != old[key]["sha256"] or digest(right) != current[key]["sha256"]:
            raise ValueError(f"Нет подтверждённого аудита {key}")
        result[key] = diff_lists(left, right)
        for name, info in (("old", old[key]), ("new", current[key])):
            result[key][name] = dict(sha256=info["sha256"], cold=info["cold_positions"],
                                     cold_share=info["cold_positions"]/info["positions"])
    write_json(r.REPORT / "comparison.json", result)


def compare_models(kind, roots):
    data, metadata, models, checksums = [], [], [], []
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "export.json"
        for root in roots:
            src = root / "models" / (kind + ".cbm")
            checksums.append(digest(src))
            model = r.TYPES[kind]().load_model(str(src))
            models.append(model)
            model.save_model(str(path), format="json")
            obj = r.read(path)
            metadata.append(obj.pop("model_info"))
            data.append(obj)
    a, b = models
    if (data[0] != data[1] or a.get_all_params() != b.get_all_params()
            or a.get_borders() != b.get_borders() or a.get_scale_and_bias() != b.get_scale_and_bias()):
        raise ValueError(f"Изменились деревья или параметры {kind}")
    for method in ("get_leaf_values", "get_leaf_weights", "get_tree_leaf_counts"):
        np.testing.assert_array_equal(getattr(a, method)(), getattr(b, method)())
    x, y = metadata
    return dict(cbm_sha256=checksums, numeric_equal=True,
                metadata_changes=sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k)))


def verify(clean):
    roots = [r.WORK, clean / "artifacts/release"]
    if digest(r.CONFIG) != digest(clean / "configs/final.yaml"):
        raise ValueError("Разные конфигурации")
    candidates = {}
    for name in (*r.FOLDS, "test"):
        a, b = [root / "inputs" / name / "candidates.parquet" for root in roots]
        same = filecmp.cmp(a, b, shallow=False)
        if not same and not pl.read_parquet(a).equals(pl.read_parquet(b)):
            raise ValueError(f"Расхождение списков кандидатов {name}")
        candidates[name] = dict(byte_equal=same, sha256=[digest(a), digest(b)])
    matrices = {}
    for name in r.FOLDS:
        a, b = [root / "training" / (name + ".parquet") for root in roots]
        same = filecmp.cmp(a, b, shallow=False)
        if not same:
            x, y = map(pl.read_parquet, (a, b))
            if x.schema != y.schema or not x.equals(y):
                raise ValueError(f"Расхождение обучающих строк {name}")
        matrices[name] = dict(byte_equal=same, sha256=[digest(a), digest(b)])
    models = {k: compare_models(k, roots) for k in r.TYPES}
    scores = [root / "predictions/scores.json" for root in roots]
    hashes = r.read(scores[0])
    if not filecmp.cmp(*scores, shallow=False) or len(hashes) != 90:
        raise ValueError("Расхождение оценок или порядка кандидатов")
    if any(set(row) != {"items", *r.TYPES, "ensemble"} for row in hashes):
        raise ValueError("Неполная проверка численных оценок")
    if r.read(roots[0] / "audit.json") != r.read(roots[1] / "audit.json"):
        raise ValueError("Расхождение аудита")
    files = {}
    for key in FILES:
        name = key + ".csv"
        a, b = [p / "submissions" / name for p in (ROOT, clean)]
        for path in [b, *(p / "predictions" / name for p in roots)]:
            if not filecmp.cmp(a, path, shallow=False):
                raise ValueError(f"Разные файлы {path}")
        files[key] = dict(byte_equal=True, sha256=digest(b), **diff_lists(a, b))
    write_json(r.REPORT / "reproduction.json",
               dict(candidates=candidates, matrices=matrices, models=models, batches=len(hashes),
                    scores_sha256=digest(scores[0]), csv=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--control", type=Path, help="Каталог с двумя CSV v1.0.1")
    args.add_argument("--clean", type=Path, help="Корень второй сборки")
    options = parser.parse_args()
    if options.control:
        control(options.control)
    else:
        verify(options.clean)
