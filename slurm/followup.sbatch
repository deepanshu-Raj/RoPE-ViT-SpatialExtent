#!/bin/bash -l
#SBATCH --job-name=ropevit-followup
#SBATCH --partition=l40s
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#
# Post-hoc follow-ups (pre-registered as PREREG-2026-12-01 in docs/PROTOCOL.md).
# Uses only never-used development images 5200-7199 plus synthetic inputs; never test 8000-9999.
#   E1 clip_kl        bound-clipped correction, attention KL    (dev 7000-7199, n=200)
#   E2 clip_eval      bound-clipped correction, merged top-1    (dev 5200-6999, n=1800)
#   E3 budget_eval    token budget m=9..49, merged top-1        (dev 5200-6999, n=1800)
#   E4 budget_latency token budget latency, batch 1/32/128      (synthetic)
# Submit from the repository root:  sbatch slurm/followup.sbatch      (expected 40-70 min)
# Local CPU dry run:                DRY_RUN=1 PYTHON=... bash slurm/followup.sbatch

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
[ -f results/final_holdout_protocol.json ] || { echo "Run from the repository root." >&2; exit 1; }

DRY="${DRY_RUN:-0}"
JOB="${SLURM_JOB_ID:-local$(date -u +%Y%m%dT%H%M%SZ)}"
if [ "$DRY" = 1 ]; then BASE=results/tmp; RUNS=results/tmp/runs_dryrun.jsonl; DEV=cpu
else BASE=results; RUNS=results/runs.jsonl; DEV=cuda; fi
OUT="$BASE/jobs/job$JOB"
mkdir -p "$OUT/logs" "$OUT/env"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "job=$JOB dry_run=$DRY started=$(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD)"

if [ "$DRY" != 1 ]; then
  set +u; module load python/3.12.12 && source "${GPU_VENV:-.venv-gpu}/bin/activate"; ENV_RC=$?; set -u
  [ "$ENV_RC" -eq 0 ] || { echo "Environment setup failed (module/venv)."; exit 1; }
fi
PY="${PYTHON:-python}"
REPO_NATIVE="$(pwd -W 2>/dev/null || pwd)"
export HF_HOME="$REPO_NATIVE/.cache/huggingface" HF_HUB_CACHE="$REPO_NATIVE/.cache/huggingface/hub" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_NATIVE${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi > "$OUT/env/nvidia-smi_start.txt" 2>&1 || true
WHO="${USER:-${USERNAME:-nonexistent-user}}"
"$PY" -m pip freeze 2>/dev/null | sed -e "s#${HOME:-/nonexistent-home}#~#g" -e "s#${WHO}#<user>#g" > "$OUT/env/pip_freeze.txt"

STEPS="${STEPS:-clip_kl clip_eval budget_eval budget_latency}"
want() { [[ " $STEPS " == *" $1 "* ]]; }
step() { local name=$1; shift
  "$PY" scripts/log_run.py --runs "$RUNS" --step "$name" --log "$OUT/logs/$name.log" "$@"; local rc=$?
  echo "$name rc=$rc" >> "$OUT/step_status.txt"; return $rc; }
skip() { "$PY" scripts/log_run.py --runs "$RUNS" --step "$1" --skip "$2"; echo "$1 skipped: $2" >> "$OUT/step_status.txt"; }

KL_CSV=results/followup_clipped_kl_imagenetv2_offset7000_n200_seed42.csv
CLIP_CSV=results/followup_clip_imagenetv2_offset5200_n1800_layers3-6-9-11_seed42.csv
BUDGET_CSV=results/followup_budget_imagenetv2_offset5200_n1800_layers0-3-6-9-11_seed42.csv
HAVE_DATA=0; [ -d data/imagenetv2/imagenetv2-matched-frequency-format-val/999 ] && HAVE_DATA=1

PRE=(--device "$DEV" --out "$OUT/preflight.json"); [ "$DRY" = 1 ] && PRE+=(--allow-dirty)
if ! step preflight -- "$PY" scripts/preflight_check.py "${PRE[@]}"; then
  echo "PREFLIGHT FAILED: nothing else was run."; exit 2; fi

run_data_step() {  # name csv cmd...
  local name=$1 csv=$2; shift 2
  if ! want "$name"; then return; fi
  if [ "$HAVE_DATA" != 1 ]; then skip "$name" "ImageNetV2 not found under data/"
  elif [ -e "$csv" ]; then skip "$name" "$csv already exists"
  else step "$name" --expect "$csv" -- "$@"; fi
}
run_data_step clip_kl "$KL_CSV" "$PY" scripts/followup_clipped_kl.py --offset 7000 --num-images 200 --batch-size 4
run_data_step clip_eval "$CLIP_CSV" "$PY" scripts/followup_merged_eval.py --experiment clip --offset 5200 --num-images 1800 --batch-size 4
run_data_step budget_eval "$BUDGET_CSV" "$PY" scripts/followup_merged_eval.py --experiment budget --offset 5200 --num-images 1800 --batch-size 4
if want budget_latency; then
  if [ "$DRY" = 1 ]; then
    step budget_latency --expect "$OUT/budget_latency" -- "$PY" scripts/followup_budget_latency.py --device cpu --smoke --out-dir "$OUT/budget_latency"
  else
    step budget_latency --expect "$OUT/budget_latency" -- "$PY" scripts/followup_budget_latency.py --device cuda --out-dir "$OUT/budget_latency"
  fi
fi

nvidia-smi > "$OUT/env/nvidia-smi_end.txt" 2>&1 || true
ADD=("$OUT" "$RUNS"); for f in "$KL_CSV" "$CLIP_CSV" "$BUDGET_CSV"; do [ -e "$f" ] && ADD+=("$f"); done
echo "git add ${ADD[*]}" > "$OUT/GIT_ADD_COMMAND.txt"
{ echo "job=$JOB finished=$(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD)"; echo "--- step status"; cat "$OUT/step_status.txt"
  echo "--- key lines"; grep -hE "PASS|FAIL|Reference top-1|Budget latency" "$OUT"/logs/*.log 2>/dev/null | head -40
  echo "--- files to commit"; printf '%s\n' "${ADD[@]}"
  echo "--- unexpected changes to tracked files (must be empty)"; git status --porcelain --untracked-files=no; } > "$OUT/SUMMARY.txt"
cat "$OUT/SUMMARY.txt"
