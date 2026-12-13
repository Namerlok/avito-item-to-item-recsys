#!/usr/bin/env bash
# Исходные данные в data/raw и готовая .venv. Все выходы до аудита изолированы.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --no-cache ]]; then
    export RECSYS_NO_CACHE=1
    shift
fi
[[ $# == 0 ]] || { echo "Допустимый аргумент --no-cache" >&2; exit 2; }
run() {
    echo "Запуск $*"
    .venv/bin/python -u "$@"
    echo "Завершено $*"
}
run scripts/release.py verify
run scripts/build_slices.py --config configs/final.yaml
for step in train_1 train_2 train_3 validation holdout classifier ranker test predict audit; do
    run scripts/release.py "$step"
done
sha256sum -c artifacts/release/submissions.sha256
