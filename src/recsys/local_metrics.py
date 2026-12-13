"""Локальная оценка R03 на всех запросах с целями, включая промахи генератора."""
import sys
import tempfile
from dataclasses import dataclass

import polars as pl

from . import release as r, release_output
from .history_experiment import METRICS
from .storage import ROOT, database, digest, parquet, write_json

WORK = ROOT / "artifacts/metrics"
MODELS = WORK / "models"
EVALUATION = ("validation", "holdout")
METHODS = ("AC", "AC_rank", "Softmax")
ATOL = 1e-12


@dataclass
class Cohort:
    ids: list
    targets: list
    candidates: list


def cohort(con):
    rows = con.execute("""
        WITH y AS (SELECT request_id, list(item_id) targets FROM labels GROUP BY request_id)
        SELECT request_id, targets, items FROM y LEFT JOIN candidates USING(request_id)
        ORDER BY request_id
    """).fetchall()
    if not rows or any(items is None for _, _, items in rows):
        raise ValueError("Нет целей или пропущена строка кандидатов")
    return Cohort(*map(list, zip(*rows)))


def rankings(frame, trained, cfg, sample):
    # В матрице отсутствуют только запросы с пустым списком кандидатов.
    expected = [q for q, items in zip(sample.ids, sample.candidates, strict=True) if items]
    if not expected and frame.is_empty():
        return {key: [[] for _ in sample.ids] for key in METHODS}
    if frame.is_empty():
        raise ValueError("Пропали строки признаков")
    ids, ensemble, (left, right, _) = r.score(frame, trained, cfg)
    if ids != expected:
        raise ValueError("Нарушен состав или порядок запросов оценки")
    results = {}
    for key, lists in zip(METHODS, (r.models.ordered_lists(frame, left)[1],
                                   r.models.ordered_lists(frame, right)[1], ensemble), strict=True):
        by_id = dict(zip(ids, lists, strict=True))
        results[key] = [by_id.get(q, []) for q in sample.ids]
    return results


def evaluate(cfg, name, trained):
    cut, directory, manifest, store = r.context(cfg, name)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp, database(tmp, cfg) as con:
        parquet(con, "labels", directory / "labels.parquet")
        parquet(con, "candidates", store / "candidates.parquet")
        sample = cohort(con)
    queries, targets = len(sample.ids), sum(map(len, sample.targets))
    stats = manifest["stats"]
    if (queries, targets) != (stats["positives"], stats["labels"]):
        raise ValueError(f"{name} — число запросов или целей расходится с манифестом")
    path = r.WORK / "evaluation" / (name + ".parquet")
    frame = pl.read_parquet(path)
    orders = rankings(frame, trained, cfg, sample)
    # evaluate проверяет перестановку сотни и вызывает score_query с полными метками.
    metrics = {k: r.models.evaluate(order, sample, sample.candidates)[0] for k, order in orders.items()}
    return dict(cut=cut, queries=queries, targets=targets, rows=frame.height,
                empty=sum(not items for items in sample.candidates), matrix_sha256=digest(path),
                labels_sha256=digest(directory / "labels.parquet"), metrics=metrics)


def compare(actual, reference):
    counts = {key: actual[key] - reference[key] for key in ("queries", "targets", "rows")}
    errors = {k: {m: abs(actual["metrics"][k][m] - reference["metrics"][k][m])
                  for m in METRICS.values()} for k in METHODS}
    # Сравнение numpy.float64 даёт numpy.bool_, который не поддерживается JSON.
    maximum = float(max(max(row.values()) for row in errors.values()))
    return dict(count_deltas=counts, abs_diff=errors, max_abs_diff=maximum,
                matched=not any(counts.values()) and maximum <= ATOL)


def training_paths():
    return [r.WORK / "training" / (name + ".parquet") for name in r.inputs.TRAIN]


def report(cfg):
    matrices = {path.stem: digest(path) for path in training_paths()}
    for kind in r.TYPES:
        if r.read(MODELS / (kind + ".json"))["matrices"] != matrices:
            raise ValueError(f"{kind} — несовместимые обучающие срезы")
    trained = release_output.load_models(cfg, MODELS)
    slices = {name: evaluate(cfg, name, trained) for name in EVALUATION}
    for name, result in slices.items():
        path = r.REPORT / (name + ".json")
        result["reference_sha256"] = digest(path)
        result["comparison"] = diff = compare(result, r.read(path))
        print(name, "запросов", result["queries"], "целей", result["targets"], "строк", result["rows"])
        for method, row in result["metrics"].items():
            print(method, " ".join(f"{key}={value:.17g}" for key, value in row.items()))
        if not diff["matched"]:
            print("Расхождения", diff)
    maximum = max(s["comparison"]["max_abs_diff"] for s in slices.values())
    matched = all(s["comparison"]["matched"] for s in slices.values())
    output = WORK / "results.json"
    write_json(output, dict(config_sha256=digest(r.CONFIG), matrices=matrices,
                            models={k: digest(MODELS / (k + ".cbm")) for k in trained},
                            slices=slices, atol=ATOL, max_abs_diff=maximum, matched=matched))
    print("Максимальное абсолютное расхождение", maximum, "при допуске", ATOL, output)
    if not matched:
        raise SystemExit("Локальная оценка расходится с эталоном")


def main(step):
    cfg = r.config()
    if step in r.FOLDS:
        r.prepare(cfg, step)
        r.matrix(cfg, step, training=step in r.inputs.TRAIN)
    elif step in r.TYPES:
        r.fit(cfg, step, training_paths(), MODELS)
    elif step == "evaluate":
        report(cfg)
    else:
        raise ValueError(step)


if __name__ == "__main__":
    main(sys.argv[1])
