#!/usr/bin/env bash
# Локальная оценка R03 без сборки тестовой выдачи.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --no-cache ]]; then
    export RECSYS_NO_CACHE=1
    shift
fi
[[ $# == 0 ]] || { echo "Допустимый аргумент --no-cache" >&2; exit 2; }

sha256sum --quiet -c reports/release/inputs.sha256 reports/release/metrics.sha256
.venv/bin/python -u scripts/release.py verify
.venv/bin/python -u scripts/build_slices.py --config configs/final.yaml
for step in train_1 train_2 train_3 validation holdout classifier ranker evaluate; do
    echo "Локальная оценка R03 — $step"
    PYTHONPATH=src .venv/bin/python -u -m recsys.local_metrics "$step"
done
