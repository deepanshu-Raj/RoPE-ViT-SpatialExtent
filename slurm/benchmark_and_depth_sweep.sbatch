#!/bin/bash -l
#SBATCH --job-name=ropevit-bench
#SBATCH --partition=l40s
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#
# One-command cluster job (post-freeze; never touches test images 8000-9999):
#   provenance -> tests -> restore lost dev 6/9 file -> benchmark smoke -> latency benchmark
#   -> freqs_cis-on-CPU ablation -> dev depth sweep (images 4200-5199)
# Submit FROM THE REPOSITORY ROOT:   sbatch slurm/benchmark_and_depth_sweep.sbatch
# Expected wall time 35-60 min on one L40S. Re-run a subset with
#   sbatch --export=ALL,STEPS="bench sweep" slurm/benchmark_and_depth_sweep.sbatch
# Local dry run on a CPU machine (writes only under results/tmp/):
#   DRY_RUN=1 PYTHON=/path/to/python bash slurm/benchmark_and_depth_sweep.sbatch
# A failing step never stops the later steps; every attempt is recorded in runs.jsonl.

set -uo pipefail   # deliberately no -e

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
if [ ! -f results/final_holdout_protocol.json ]; then
  echo "Run this from the RoPE-ViT repository root." >&2
  exit 1
fi

DRY="${DRY_RUN:-0}"
JOB="${SLURM_JOB_ID:-local$(date -u +%Y%m%dT%H%M%SZ)}"
if [ "$DRY" = 1 ]; then
  BASE=results/tmp; RUNS=results/tmp/runs_dryrun.jsonl; DEV=cpu
else
  BASE=results; RUNS=results/runs.jsonl; DEV=cuda
fi
OUT="$BASE/jobs/job$JOB"
PROV="$BASE/provenance/job$JOB"
mkdir -p "$OUT/logs" "$OUT/env"
exec > >(tee -a "$OUT/job.log") 2>&1
echo "job=$JOB dry_run=$DRY started=$(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD)"

if [ "$DRY" != 1 ]; then
  set +u   # Lmod and venv activation scripts may reference unset variables
  module load python/3.12.12 && source "${GPU_VENV:-.venv-gpu}/bin/activate"
  ENV_RC=$?
  set -u
  if [ "$ENV_RC" -ne 0 ]; then echo "Environment setup failed (module/venv)."; exit 1; fi
fi
PY="${PYTHON:-python}"
# Sub-scripts run with this same bash (on Windows dry runs, a bare `bash` may resolve to WSL).
SH="$BASH"
command -v cygpath >/dev/null 2>&1 && SH="$(cygpath -w "$BASH")"
REPO_NATIVE="$(pwd -W 2>/dev/null || pwd)"
export HF_HOME="$REPO_NATIVE/.cache/huggingface" HF_HUB_CACHE="$REPO_NATIVE/.cache/huggingface/hub" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO_NATIVE${PYTHONPATH:+:$PYTHONPATH}"

WHO="${USER:-${USERNAME:-nonexistent-user}}"
redact() { sed -e "s#${HOME:-/nonexistent-home}#~#g" -e "s#${WHO}#<user>#g"; }

# ---- environment capture (no secrets, no home paths)
uname -srmo > "$OUT/env/uname.txt" 2>&1
nvidia-smi > "$OUT/env/nvidia-smi_start.txt" 2>&1 || true
"$PY" -m pip freeze 2>/dev/null | redact > "$OUT/env/pip_freeze.txt"
"$PY" -m torch.utils.collect_env 2>&1 | redact > "$OUT/env/collect_env.txt" || true
cat /proc/loadavg > "$OUT/env/loadavg_start.txt" 2>/dev/null || true
MON=""
if command -v nvidia-smi >/dev/null 2>&1 && [ "$DRY" != 1 ]; then
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used,pstate \
    --format=csv -l 2 > "$OUT/env/gpu_monitor.csv" 2>/dev/null &
  MON=$!
fi
trap '[ -n "$MON" ] && kill "$MON" 2>/dev/null' EXIT

# ---- helpers
STEPS="${STEPS:-provenance tests restore bench_smoke bench bench_freqs_cpu sweep}"
want() { [[ " $STEPS " == *" $1 "* ]]; }
step() {  # step NAME [--expect PATH ...] -- CMD ...
  local name=$1; shift
  "$PY" scripts/log_run.py --runs "$RUNS" --step "$name" --log "$OUT/logs/$name.log" "$@"
  local rc=$?
  echo "$name rc=$rc" >> "$OUT/step_status.txt"
  return $rc
}
skip() { "$PY" scripts/log_run.py --runs "$RUNS" --step "$1" --skip "$2"; echo "$1 skipped: $2" >> "$OUT/step_status.txt"; }

RESTORED=results/merged_inference_imagenetv2_offset2800_n200_layers6-9_seed42.csv
SWEEP_CSV=results/merged_bias_control_imagenetv2_offset4200_n1000_layers0-1-2-3-4-5-6-7-8-9-10-11_shapessquare-disconnected_seed42.csv
HAVE_DATA=0
[ -d data/imagenetv2/imagenetv2-matched-frequency-format-val/999 ] && HAVE_DATA=1

# ---- preflight (hard gate)
PREFLIGHT_ARGS=(--device "$DEV" --out "$OUT/preflight.json")
[ "$DRY" = 1 ] && PREFLIGHT_ARGS+=(--allow-dirty)
if ! step preflight -- "$PY" scripts/preflight_check.py "${PREFLIGHT_ARGS[@]}"; then
  echo "PREFLIGHT FAILED: nothing else was run. See $OUT/logs/preflight.log"
  exit 2
fi

# ---- steps
if want provenance; then step provenance -- "$SH" slurm/collect_provenance.sh "$PROV"; fi

if want tests; then
  step test_cost_model -- "$PY" tests/test_cost_model.py
  step test_frozen -- "$PY" tests/test_frozen.py
  step test_region_moments -- "$PY" -m tests.test_region_moments
fi

if want restore; then
  if [ "$HAVE_DATA" != 1 ]; then skip restore "ImageNetV2 not found under data/"
  elif [ -e "$RESTORED" ]; then skip restore "$RESTORED already exists"
  else step restore --expect "$RESTORED" -- "$SH" slurm/restore_l6_l9.sh "$OUT/restore"; fi
fi

SMOKE_OK=0
if want bench_smoke; then
  step bench_smoke --expect "$OUT/benchmark_smoke" -- \
    "$PY" scripts/benchmark_latency.py --device "$DEV" --smoke --out-dir "$OUT/benchmark_smoke" && SMOKE_OK=1
fi

if want bench; then
  if [ "$DRY" = 1 ]; then skip bench "dry run (CPU)"
  elif [ "$SMOKE_OK" != 1 ] && want bench_smoke; then skip bench "benchmark smoke test failed"
  else
    step bench --expect "$OUT/benchmark" -- \
      "$PY" scripts/benchmark_latency.py --device cuda --out-dir "$OUT/benchmark"
  fi
fi

if want bench_freqs_cpu; then
  if [ "$DRY" = 1 ]; then skip bench_freqs_cpu "dry run (CPU)"
  else
    step bench_freqs_cpu --expect "$OUT/benchmark_freqs_cpu" -- \
      "$PY" scripts/benchmark_latency.py --device cuda --variants baseline harness first \
      --first-layers 9 --batch-sizes 1 32 --keep-freqs-on-cpu --out-dir "$OUT/benchmark_freqs_cpu"
  fi
fi

if want sweep; then
  if [ "$HAVE_DATA" != 1 ]; then skip sweep "ImageNetV2 not found under data/"
  elif [ -e "$SWEEP_CSV" ]; then skip sweep "$SWEEP_CSV already exists"
  else
    step sweep --expect "$SWEEP_CSV" -- \
      "$PY" scripts/evaluate_merged_bias_control.py --offset 4200 --num-images 1000 --batch-size 4 \
      --merge-layers 0 1 2 3 4 5 6 7 8 9 10 11 --shapes square disconnected --seed 42
  fi
fi

# ---- wrap-up
nvidia-smi > "$OUT/env/nvidia-smi_end.txt" 2>&1 || true
cat /proc/loadavg > "$OUT/env/loadavg_end.txt" 2>/dev/null || true
git status --porcelain > "$OUT/git_status_after.txt"
ADD=("$OUT" "$RUNS")
[ -d "$PROV" ] && ADD+=("$PROV")
[ -e "$RESTORED" ] && ADD+=("$RESTORED")
[ -e "$SWEEP_CSV" ] && ADD+=("$SWEEP_CSV")
echo "git add ${ADD[*]}" > "$OUT/GIT_ADD_COMMAND.txt"
{
  echo "job=$JOB finished=$(date -u +%FT%TZ) commit=$(git rev-parse --short HEAD)"
  echo "--- step status"
  cat "$OUT/step_status.txt"
  echo "--- key lines"
  grep -hE "Preflight:|Frozen protocol check|PASS|FAIL|Reference top-1|Benchmark (completed|failed)|GATE FAILED|restore:" \
    "$OUT"/logs/*.log 2>/dev/null | grep -v "^  PASS" | head -80
  echo "--- files to commit (also in GIT_ADD_COMMAND.txt)"
  printf '%s\n' "${ADD[@]}"
  echo "--- unexpected changes to tracked files (must be empty)"
  git status --porcelain --untracked-files=no
} > "$OUT/SUMMARY.txt"
cat "$OUT/SUMMARY.txt"
