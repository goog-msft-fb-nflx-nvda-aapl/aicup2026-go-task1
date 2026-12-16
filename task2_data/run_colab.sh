#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${TASK2_SGF_DIR:?Set TASK2_SGF_DIR to the directory with the ten train_*.csv files}"
: "${TASK2_HSL_CACHE:?Set TASK2_HSL_CACHE to the existing Task 1 HumanSL ZIP or the directory of NPZ shards}"
work="${TASK2_WORK:-/content/task2-round1-prepared}"
out="${TASK2_OUTPUT:-/content/task2-round1-results}"
mkdir -p "$work" "$out"
out_id="$(realpath "$out" | sha256sum | cut -d' ' -f1)"
work_id="$(realpath "$work" | sha256sum | cut -d' ' -f1)"
exec 8>"/tmp/task2-output-$out_id.lock"
flock -n 8 || { echo "Another runner owns $out" >&2; exit 1; }
exec 9>"/tmp/task2-prepare-$work_id.lock"
flock -n 9 || { echo "Another runner owns $work" >&2; exit 1; }

python -c 'import torch; assert torch.cuda.is_available(), "Select a CUDA Colab runtime"; print(torch.cuda.get_device_name())'
if ! python -c 'import lightgbm, matplotlib, sklearn, joblib'; then
    python -m pip install -r "$here/requirements-colab.txt"
fi

split="$here/split_v1"
if [[ ! -f "$split/summary.json" ]]; then
    split="$work/split_v1"
fi
if [[ -n "${TASK2_SPLIT:-}" ]]; then
    split="$TASK2_SPLIT"
fi
if [[ ! -f "$split/summary.json" ]]; then
    mkdir -p "$(dirname "$split")"
    staging="$split.building.$$"
    python -u "$here/prepare_split.py" --source "$TASK2_SGF_DIR" --output "$staging"
    mv -T "$staging" "$split"
fi
if [[ ! -e "$work/selection.json" && -f "$here/round1_selection/selection.json" ]]; then
    cp "$here/round1_selection/selection.json" "$work/selection.json"
fi
if [[ ! -e "$work/selection.json" ]]; then
    python -u "$here/prepare_experiment.py" --split "$split" --work "$work" --train-games 100000 --select-only
fi
if [[ -f "$here/round1_selection.sha256" ]]; then
    read -r expected < "$here/round1_selection.sha256"
    expected="${expected%$'\r'}"
    actual="$(sha256sum "$work/selection.json" | cut -d' ' -f1)"
    [[ "$actual" == "$expected" ]] || { echo "Training selection checksum mismatch" >&2; exit 1; }
fi
python -u "$here/prepare_experiment.py" --source "$TASK2_SGF_DIR" --cache "$TASK2_HSL_CACHE" --split "$split" --work "$work" --train-games 100000 --plies 160 --frames 16
flock -u 9
python -u "$here/train_round1.py" --work "$work" --output "$out" --device cuda "$@"
