#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode="${1:-smoke}"
stage="${2:-all}"
case "$mode" in
  smoke) split_args=(--smoke); epochs=2; width=32; positions=1 ;;
  full) split_args=(); epochs=20; width=128; positions=40 ;;
  *) echo "Usage: bash $0 {smoke|full} {all|prepare|human|m1|m2|m3}" >&2; exit 2 ;;
esac
case "$stage" in all|prepare|human|m1|m2|m3) ;; *) exit 2 ;; esac
assets="${TASK1_ASSETS:-/content/task1-assets}"
work="${TASK1_WORK:-/content/task1-$mode}"
drive="${TASK1_DRIVE:-/content/drive/MyDrive}"
backup="$drive/GoTask1/$mode"
test -d "$drive" || { echo "Mount Google Drive first or set TASK1_DRIVE." >&2; exit 1; }
mkdir -p "$assets" "$work" "$backup"
export PYTHONDONTWRITEBYTECODE=1
python -c 'import numpy, torch; assert torch.cuda.is_available(), "CUDA GPU required"'

download() {
  local url="$1" path="$2" sha="$3"
  if [[ ! -f "$path" ]]; then
    curl --fail --location --retry 3 "$url" -o "$path.tmp"
    printf '%s  %s\n' "$sha" "$path.tmp" | sha256sum -c -
    mv "$path.tmp" "$path"
  fi
  printf '%s  %s\n' "$sha" "$path" | sha256sum -c -
}
sync_split() {
  PYTHONPATH=tools python -c 'from pathlib import Path; import sys; from task1_storage import sync; sync(Path(sys.argv[1]), Path(sys.argv[2]), ["moves.npz", "split.json"])' "$work" "$backup"
}
sync_split
if [[ ! -f "$work/split.json" || ! -f "$work/moves.npz" ]]; then
  training="${TASK1_TRAINING_DIR:-$assets/training}"
  if [[ ! -d "$training" && -z "${TASK1_TRAINING_DIR:-}" ]]; then
    archive=aicup2026_go_training_v1.1.tar.xz
    download "https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/v1.1/$archive" \
      "$assets/$archive" e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e
    tar -xf "$assets/$archive" -C "$assets"
  fi
  python -u tools/task1_split.py "$training" "$work" "${split_args[@]}"
  sync_split
fi

train() {
  python -u tools/task1_train_research.py "$work" "$1" --backup "$backup" \
    --epochs "$epochs" --width "$width" --batch-size "${TASK1_BATCH:-64}"
}
if [[ "$stage" == all || "$stage" == m1 ]]; then
  train m1
fi
if [[ "$stage" == all || "$stage" == human ]]; then
  commit=d91ea855110dae533f0aada947b2b7d78cc8a4e1
  if [[ ! -f "$assets/KataGo/python/katago/train/load_model.py" ]]; then
    mkdir -p "$assets/KataGo"
    git -C "$assets/KataGo" init
    git -C "$assets/KataGo" fetch --depth=1 https://github.com/lightvector/KataGo.git "$commit"
    git -C "$assets/KataGo" checkout --detach FETCH_HEAD
  fi
  test "$(git -C "$assets/KataGo" rev-parse HEAD)" = "$commit"
  download "https://github.com/goog-msft-fb-nflx-nvda-aapl/aicup2026-go-task1/releases/download/trained-weights-20261127/humanv0.ckpt" \
    "$assets/humanv0.ckpt" 84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27
  python -u tools/task1_humansl.py "$work" --backup "$backup" --source "$assets/KataGo/python" \
    --weights "$assets/humanv0.ckpt" --positions "$positions" --batch-size "${TASK1_HUMAN_BATCH:-32}" \
    --workers "${TASK1_WORKERS:-2}"
fi
if [[ "$stage" == all || "$stage" == m2 ]]; then
  train m2
fi
if [[ "$stage" == all || "$stage" == m3 ]]; then
  train m3
fi
