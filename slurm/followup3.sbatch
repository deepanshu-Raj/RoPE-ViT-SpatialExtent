#!/bin/bash -l
#SBATCH --job-name=ropevit-followup3
#SBATCH --partition=l40s
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out
#
# Third follow-up job (pre-registered as PREREG-2026-12-02 in docs/PROTOCOL.md).
# Development images 5200-7999 and synthetic inputs only; never test 8000-9999.
#   adaptive_confirm  confirmatory contrasts, small model, RESERVE images 7200-7999 (n=800)
#   adaptive_dev      ToMe-style adaptive vs random vs fixed merging, small, 5200-6999 (n=1800)
#   clip_base/large   scale replication of the correction comparison, 5200-6999 (n=1800)
#   budget_base/large scale replication of the token-budget grid, 5200-6999 (n=1800)
#   kl_base/large     scale replication of attention KL, 7000-7199 (n=200)
#   lat_*             latency: small bf16; base and large fp32 + bf16 (synthetic)
# BEFORE submitting, download the two extra checkpoints once on the login node:
#   source "${GPU_VENV:-.venv-gpu}/bin/activate" && export HF_HOME="$PWD/.cache/huggingface" && python scripts/model_zoo.py --download base large
# Submit from the repository root:  sbatch slurm/followup3.sbatch      (expected 2-3 h)
# Local CPU dry run:                DRY_RUN=1 PYTHON=... bash slurm/followup3.sbatch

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

STEPS="${STEPS:-adaptive_confirm adaptive_dev clip_base budget_base kl_base clip_large budget_large kl_large lat_small_bf16 lat_base_fp32 lat_base_bf16 lat_large_fp32 lat_large_bf16}"
want() { [[ " $STEPS " == *" $1 "* ]]; }
step() { local name=$1; shift
  "$PY" scripts/log_run.py --runs "$RUNS" --step "$name" --log "$OUT/logs/$name.log" "$@"; local rc=$?
  echo "$name rc=$rc" >> "$OUT/step_status.txt"; return $rc; }
skip() { "$PY" scripts/log_run.py --runs "$RUNS" --step "$1" --skip "$2"; echo "$1 skipped: $2" >> "$OUT/step_status.txt"; }

HAVE_DATA=0; [ -d data/imagenetv2/imagenetv2-matched-frequency-format-val/999 ] && HAVE_DATA=1
have_ckpt() { "$PY" -c "import sys; sys.path[:0]=['scripts']; import model_zoo; sys.exit(0 if model_zoo.available('$1') else 1)" 2>/dev/null; }
HAVE_BASE=0; have_ckpt base && HAVE_BASE=1
HAVE_LARGE=0; have_ckpt large && HAVE_LARGE=1
echo "data=$HAVE_DATA base_ckpt=$HAVE_BASE large_ckpt=$HAVE_LARGE"

PRE=(--device "$DEV" --out "$OUT/preflight.json"); [ "$DRY" = 1 ] && PRE+=(--allow-dirty)
if ! step preflight -- "$PY" scripts/preflight_check.py "${PRE[@]}"; then
  echo "PREFLIGHT FAILED: nothing else was run."; exit 2; fi

R=results
CSVS=()
data_step() {  # name model csv cmd...
  local name=$1 model=$2 csv=$3; shift 3
  want "$name" || return 0
  if [ "$HAVE_DATA" != 1 ]; then skip "$name" "ImageNetV2 not found under data/"; return 0; fi
  if [ "$model" = base ] && [ "$HAVE_BASE" != 1 ]; then skip "$name" "base checkpoint not downloaded"; return 0; fi
  if [ "$model" = large ] && [ "$HAVE_LARGE" != 1 ]; then skip "$name" "large checkpoint not downloaded"; return 0; fi
  if [ -e "$csv" ]; then skip "$name" "$csv already exists"; return 0; fi
  step "$name" --expect "$csv" -- "$@"; CSVS+=("$csv")
}
E="$PY scripts/followup3_eval.py"
data_step adaptive_confirm small $R/followup3_adaptive_small_imagenetv2_offset7200_n800_seed42.csv $E --experiment adaptive --offset 7200 --num-images 800
data_step adaptive_dev small $R/followup3_adaptive_small_imagenetv2_offset5200_n1800_seed42.csv $E --experiment adaptive --offset 5200 --num-images 1800
for M in base large; do
  data_step clip_$M $M $R/followup3_clip_${M}_imagenetv2_offset5200_n1800_seed42.csv $E --experiment clip --model $M --offset 5200 --num-images 1800
  data_step budget_$M $M $R/followup3_budget_${M}_imagenetv2_offset5200_n1800_seed42.csv $E --experiment budget --model $M --offset 5200 --num-images 1800
  data_step kl_$M $M $R/followup3_kl_${M}_imagenetv2_offset7000_n200_seed42.csv "$PY" scripts/followup3_kl.py --model $M --offset 7000 --num-images 200
done

lat_step() {  # name model amp
  local name=$1 model=$2 amp=$3
  want "$name" || return 0
  if [ "$model" = base ] && [ "$HAVE_BASE" != 1 ]; then skip "$name" "base checkpoint not downloaded"; return 0; fi
  if [ "$model" = large ] && [ "$HAVE_LARGE" != 1 ]; then skip "$name" "large checkpoint not downloaded"; return 0; fi
  if [ "$DRY" = 1 ]; then
    step "$name" --expect "$OUT/$name" -- "$PY" scripts/followup3_latency.py --model "$model" --amp "$amp" --device cpu --smoke --out-dir "$OUT/$name"
  else
    step "$name" --expect "$OUT/$name" -- "$PY" scripts/followup3_latency.py --model "$model" --amp "$amp" --out-dir "$OUT/$name"
  fi
}
lat_step lat_small_bf16 small bf16
lat_step lat_base_fp32 base fp32
lat_step lat_base_bf16 base bf16
lat_step lat_large_fp32 large fp32
lat_step lat_large_bf16 large bf16

nvidia-smi > "$OUT/env/nvidia-smi_end.txt" 2>&1 || true
ADD=("$OUT" "$RUNS"); for f in "${CSVS[@]}"; do [ -e "$f" ] && ADD+=("$f"); done
echo "git add ${ADD[*]}" > "$OUT/GIT_ADD_COMMAND.txt"
{ echo "job=$JOB finished=$(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD)"; echo "--- step status"; cat "$OUT/step_status.txt"
  echo "--- key lines"; grep -hE "PASS|FAIL|reference top-1|Latency " "$OUT"/logs/*.log 2>/dev/null | head -60
  echo "--- files to commit"; printf '%s\n' "${ADD[@]}"
  echo "--- unexpected changes to tracked files (must be empty)"; git status --porcelain --untracked-files=no; } > "$OUT/SUMMARY.txt"
cat "$OUT/SUMMARY.txt"
