#!/bin/bash
# Restore the lost development file for docs/EXPERIMENTS.md section 5.9 (merge layers 6 and 9).
#
# The original per-image file was overwritten by a later layers-3/11 run that used the
# same output name (the overwritten file matched the surviving *_layers3-11
# copy). This reruns the UNMODIFIED script on the SAME development images (2800-2999)
# and saves the result under a collision-free name. Expected top-1 (docs/EXPERIMENTS.md 5.9):
# 58.00 / 58.00 (layer 6, alpha 0 / 0.25), 60.00 / 60.00 (layer 9), reference 65.50.
#
# usage: bash slurm/restore_l6_l9.sh WORK_DIR
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PY="${PYTHON:-python}"
WORK="${1:?usage: restore_l6_l9.sh WORK_DIR}"
mkdir -p "$WORK"

GENERIC=results/merged_inference_imagenetv2_offset2800_n200_seed42.csv
TARGET=results/merged_inference_imagenetv2_offset2800_n200_layers6-9_seed42.csv
MAN=results/merged_inference_imagenetv2_offset2800_n200_seed42_manifest.csv
STALE_COPY=results/merged_inference_imagenetv2_offset2800_n200_layers3-11_seed42.csv

if [ -e "$TARGET" ]; then echo "restore: $TARGET already exists; nothing to do"; exit 10; fi
if [ -e "$GENERIC" ]; then
  if cmp -s "$GENERIC" "$STALE_COPY"; then
    mv "$GENERIC" "$WORK/stale_duplicate_of_layers3-11.csv"
  else
    echo "restore: unexpected $GENERIC present; refusing to overwrite it"; exit 11
  fi
fi
if ! cmp -s <(git show "HEAD:$MAN") "$MAN"; then
  echo "restore: $MAN differs from the committed version before the run; stopping"; exit 12
fi

"$PY" scripts/evaluate_merged_inference.py --self-test --offset 2800 --num-images 200 --batch-size 4 \
  --merge-layers 6 9 --shapes square --alphas 0 0.25 --seed 42

# The script rewrites the manifest for the same 200 images; it must be byte-identical.
if ! cmp -s <(git show "HEAD:$MAN") "$MAN"; then
  cp "$MAN" "$WORK/manifest_as_rewritten_by_rerun.csv"
  git checkout -- "$MAN"
  mv "$GENERIC" "$WORK/INVALID_rerun_manifest_mismatch.csv"
  echo "restore: rerun selected different images (manifest mismatch); output quarantined in $WORK"; exit 13
fi
mv "$GENERIC" "$TARGET"
echo "restore: wrote $TARGET ($(wc -l < "$TARGET") lines; manifest byte-identical to HEAD)"
