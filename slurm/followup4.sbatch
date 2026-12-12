#!/bin/bash -l
#SBATCH --job-name=ropevit-followup4
#SBATCH --partition=l40s
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
#
# Fourth follow-up (pre-registered as PREREG-2026-12-03): a second dataset, ImageNet-1k val.
# Before submitting, prepare the data ONCE on the login node (needs internet + HF access):
#   source "${GPU_VENV:-.venv-gpu}/bin/activate" && pip install pyarrow && huggingface-cli login
#   export HF_HOME="$PWD/.cache/huggingface" && python scripts/prepare_imagenet1k_val.py
# Steps: verify data -> uncompressed accuracy (small/base/large, 50k) -> confirmatory merged
# contrasts (small, 10k) -> attention-KL replication (small, 500). Expected 1-2 h.
#   sbatch slurm/followup4.sbatch          DRY_RUN=1 PYTHON=... bash slurm/followup4.sbatch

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_NATIVE${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi > "$OUT/env/nvidia-smi_start.txt" 2>&1 || true

STEPS="${STEPS:-verify_data baseline_small baseline_base baseline_large confirm kl}"
want() { [[ " $STEPS " == *" $1 "* ]]; }
step() { local name=$1; shift
  "$PY" scripts/log_run.py --runs "$RUNS" --step "$name" --log "$OUT/logs/$name.log" "$@"; local rc=$?
  echo "$name rc=$rc" >> "$OUT/step_status.txt"; return $rc; }
skip() { "$PY" scripts/log_run.py --runs "$RUNS" --step "$1" --skip "$2"; echo "$1 skipped: $2" >> "$OUT/step_status.txt"; }

PRE=(--device "$DEV" --out "$OUT/preflight.json"); [ "$DRY" = 1 ] && PRE+=(--allow-dirty)
if ! step preflight -- "$PY" scripts/preflight_check.py "${PRE[@]}"; then echo "PREFLIGHT FAILED"; exit 2; fi

HAVE=0; [ -d data/imagenet1k/val/999 ] && HAVE=1
if want verify_data; then
  if [ "$HAVE" = 1 ]; then step verify_data --expect results/imagenet1k_val_summary.json -- "$PY" scripts/prepare_imagenet1k_val.py || HAVE=0
  else skip verify_data "data/imagenet1k/val missing (run scripts/prepare_imagenet1k_val.py on the login node)"; fi
fi
have_ckpt() { "$PY" -c "import sys; sys.path[:0]=['scripts']; import model_zoo; sys.exit(0 if model_zoo.available('$1') else 1)" 2>/dev/null; }
R=results; CSVS=(results/imagenet1k_val_summary.json)
data_step() {  # name model csv args...
  local name=$1 model=$2 csv=$3; shift 3
  want "$name" || return 0
  if [ "$HAVE" != 1 ]; then skip "$name" "ImageNet-1k val not prepared"; return 0; fi
  if ! have_ckpt "$model"; then skip "$name" "$model checkpoint not downloaded"; return 0; fi
  if [ -e "$csv" ]; then skip "$name" "$csv already exists"; return 0; fi
  step "$name" --expect "$csv" -- "$PY" scripts/followup4_imagenet1k.py "$@"; CSVS+=("$csv")
}
for M in small base large; do
  data_step baseline_$M $M $R/followup4_baseline_${M}_imagenet1kval_pos0_n50000_seed42.csv --experiment baseline --model $M
done
data_step confirm small $R/followup4_confirm_imagenet1kval_pos0_n10000_seed42.csv --experiment confirm
data_step kl small $R/followup4_kl_imagenet1kval_pos10000_n500_seed42.csv --experiment kl

ADD=("$OUT" "$RUNS"); for f in "${CSVS[@]}"; do [ -e "$f" ] && ADD+=("$f"); done
echo "git add ${ADD[*]}" > "$OUT/GIT_ADD_COMMAND.txt"
{ echo "job=$JOB finished=$(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD)"; echo "--- step status"; cat "$OUT/step_status.txt"
  echo "--- key lines"; grep -hE "PASS|FAIL|top-1|ready" "$OUT"/logs/*.log 2>/dev/null | head -40
  echo "--- files to commit"; printf '%s\n' "${ADD[@]}"
  echo "--- unexpected changes to tracked files (must be empty)"; git status --porcelain --untracked-files=no; } > "$OUT/SUMMARY.txt"
cat "$OUT/SUMMARY.txt"
