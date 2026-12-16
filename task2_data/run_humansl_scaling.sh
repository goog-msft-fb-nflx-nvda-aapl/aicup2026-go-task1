#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${TASK2_HSL_CACHE:?Set TASK2_HSL_CACHE to the existing HumanSL ZIP or NPZ directory}"
work="${TASK2_SCALE_WORK:-/content/task2-humansl-scaling}"
out="${TASK2_SCALE_OUTPUT:-/content/task2-humansl-scaling-results}"
split="${TASK2_SPLIT:-$work/split_v1}"
mkdir -p "$work" "$out"
work_id="$(realpath "$work" | sha256sum | cut -d' ' -f1)"
out_id="$(realpath "$out" | sha256sum | cut -d' ' -f1)"
exec 8>"/tmp/task2-scale-output-$out_id.lock"
flock -n 8 || { echo "Another runner owns $out" >&2; exit 1; }
exec 9>"/tmp/task2-scale-work-$work_id.lock"
flock -n 9 || { echo "Another runner owns $work" >&2; exit 1; }

python -c 'import torch; assert torch.cuda.is_available(), "Select a CUDA Colab runtime"; print(torch.cuda.get_device_name())'
if ! python -c 'import matplotlib'; then
    python -m pip install -r "$here/requirements-colab.txt"
fi
if [[ ! -f "$split/summary.json" ]]; then
    : "${TASK2_SGF_DIR:?Set TASK2_SGF_DIR to the official training CSV directory to create the split}"
    mkdir -p "$(dirname "$split")"
    staging="$split.building.$$"
    python -u "$here/prepare_split.py" --source "$TASK2_SGF_DIR" --output "$staging"
    mv -T "$staging" "$split"
fi
python -u "$here/scale_humansl.py" --split "$split" --cache "$TASK2_HSL_CACHE" --work "$work" --output "$out" --device cuda "$@"
