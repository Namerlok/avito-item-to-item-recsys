"""Построение и повторное использование полных временных срезов."""

import argparse
import json
import resource
import sys
import tempfile
import time

import polars as pl
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recsys import cache
from recsys.slices import build_slice
from recsys.storage import ROOT, database, digest, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/validation.yaml")
    parser.add_argument("--slice", action="append", dest="names")
    args = parser.parse_args()
    cfg = settings(args.config)
    root = ROOT / cfg["slice_root"]
    root.mkdir(parents=True, exist_ok=True)
    history = ROOT / cfg["history_path"]
    identity = {"history_sha256": digest(history),
                "builder": {f: digest(ROOT / "src/recsys" / f)
                            for f in ("slices.py", "eligibility.py", "storage.py")}}
    for name in args.names or cfg["cutoff_days"]:
        target = root / name
        params = dict(name=name, cut_us=cfg["cutoff_days"][name]*cfg["day_us"],
                      anchor_window_us=cfg["anchor_hours"]*cfg["hour_us"],
                      horizon_us=cfg["target_days"]*cfg["day_us"])
        files = [target/(f+".parquet") for f in ("snapshot","contacts","requests","labels")]
        signature = cache.key("slice", [params, identity, digest(__file__)], "slices", "eligibility")
        marker = target/"manifest.json"
        if cache.valid(marker, signature, files):
            print(f"{name}: готовый срез", flush=True)
            continue
        marker.unlink(missing_ok=True)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(dir=root, prefix=".build-") as tmp:
            working = Path(tmp)
            stage = working / "slice"
            with database(working, cfg) as con:
                stats = build_slice(con, history, stage, name, params["cut_us"],
                                    params["anchor_window_us"], params["horizon_us"])
            manifest = dict(params=params, identity=identity, stats=stats,
                            bytes={p.name:p.stat().st_size for p in sorted(stage.glob("*.parquet"))},
                            seconds=round(time.monotonic()-start, 3),
                            process_peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
            cache.publish_slice(stage, target, signature, files, **manifest)
            print(name, stats, flush=True)

    if "report_dir" not in cfg:
        return
    rows = []
    for name in cfg["cutoff_days"]:
        path = root / name / "manifest.json"
        if path.is_file():
            info = json.loads(path.read_text())
            rows.append(dict(slice=name, cut_us=info["params"]["cut_us"], **info["stats"],
                             **{f.split(".")[0]+"_bytes":n for f,n in info["bytes"].items()},
                             seconds=info["seconds"], process_peak_gib=info["process_peak_gib"]))
    report_dir = ROOT / cfg["report_dir"]
    report_dir.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=report_dir) as tmp:
        table = Path(tmp) / "slices.tsv"
        pl.DataFrame(rows).write_csv(table, separator="\t")
        table.replace(report_dir / table.name)


if __name__ == "__main__":
    main()
