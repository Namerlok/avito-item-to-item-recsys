"""Полный повтор этапа EDA. Запускать интерпретатором проектной .venv."""

import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("overview", "prepare", "users", "catalog", "anchors", "group_rule",
           "slices", "sensitivity", "figures")


def main():
    scratch = ROOT / "data/interim"
    destination = ROOT / "reports/eda"
    scratch.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="eda-", dir=scratch) as name:
        work = Path(name)
        output = work / "aggregates"
        output.mkdir()
        env = dict(os.environ, RECSYS_EDA_WORK=str(work), RECSYS_EDA_OUTPUT=str(output),
                   MPLCONFIGDIR=str(work / "matplotlib"), OPENBLAS_NUM_THREADS="1")
        for module in MODULES:
            subprocess.run([sys.executable, "-u", str(ROOT / f"scripts/eda/{module}.py")],
                           check=True, env=env, cwd=ROOT)
        summary = {path.stem: json.loads(path.read_text())
                   for path in sorted(output.glob("*.json")) if path.stem != "hours"}
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        digest = hashlib.sha256()
        for path in sorted([Path(__file__).resolve(), *(ROOT / "scripts/eda").glob("*.py")]):
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
        timing = dict(seconds=round(time.monotonic()-start, 2),
                      peak_rss_gib=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/2**20, 3),
                      scripts_sha256=digest.hexdigest())
        (output / "run.json").write_text(json.dumps(timing, indent=2) + "\n")
        for pattern in ("*.tsv", "*.png", "resources.jsonl", "summary.json", "run.json"):
            for path in output.glob(pattern):
                path.replace(destination / path.name)
        print(timing)


if __name__ == "__main__":
    main()
