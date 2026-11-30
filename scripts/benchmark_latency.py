"""Latency / throughput / peak-memory benchmark for merged-token RoPE-ViT-S inference.

Post-freeze systems measurement (added 2026-11-29). It uses synthetic inputs only, so
it never reads any image split, and it calls the existing experiment code unmodified:

  baseline            model(x)                                   197 tokens, upstream forward
  harness_L12         merged_forward(model, x, square, 12, 0)    same harness, nothing merged
  singleton_L{L}      merged_forward(model, x, singleton, L, 0)  re-implemented attention at 197 tokens
  first_L{L}          merged_forward(model, x, square, L, 0)     merge 197 -> 89 after layer L
  fourier_L{L}        merged_forward(model, x, square, L, 0.25)  + Fourier variance correction
  size_bias_L{L}      bias-control merged_forward(..., "size_bias")  + constant gamma=1 bias
  first_L6_disconnected                                          shape-invariance check

Timing protocol (course standard: >= 20 warm-up, >= 100 timed iterations, median and
IQR): for each batch size, `--rounds` interleaved rounds in a seeded random variant
order; each round runs `--warmup` untimed and `--iters` timed calls. One sample is the
synchronized wall-clock time of one forward call on a batch. Peak memory is measured
once per (variant, batch size) with torch.cuda.max_memory_allocated.

Correctness gates run before any timing; if one fails, nothing is timed (exit 2).
Exit codes: 0 every configuration ok or oom; 1 some configuration errored;
2 gate failure; 3 setup failure.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import evaluate_merged_bias_control as ebc  # noqa: E402
import evaluate_merged_inference as emi  # noqa: E402
import measure_attention as ma  # noqa: E402
from compare_region_shapes import partition  # noqa: E402
from src.ropevit import cost_model as cm  # noqa: E402

SCHEMA_VERSION = 1
FIRST_LAYERS = list(range(12))
CORRECTION_LAYERS = [3, 6, 9, 11]
SINGLETON_LAYERS = [0, 3, 6, 9, 11]
FAMILIES = ("baseline", "harness", "singleton", "first", "fourier", "size_bias", "shape_check")
OOM_ERRORS = tuple(
    e for e in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)) if e
)

SUMMARY_FIELDS = [
    "variant", "method", "merge_layer", "shape", "alpha", "gamma", "tokens_after_merge",
    "merged_blocks", "batch_size", "status", "error", "rounds_completed", "warmup_per_round",
    "iters_per_round", "n_samples", "wall_ms_median", "wall_ms_q25", "wall_ms_q75",
    "wall_ms_iqr", "wall_ms_mean", "wall_ms_min", "round_medians_ms", "gpu_ms_median",
    "gpu_ms_iqr", "enqueue_ms_median", "ms_per_image", "images_per_s", "speedup_vs_baseline",
    "peak_alloc_mib", "activation_peak_mib", "peak_reserved_mib", "nominal_gmacs_per_image",
    "nominal_ratio_vs_baseline",
]
SAMPLE_FIELDS = ["variant", "batch_size", "round", "order_pos", "iter", "wall_ms", "gpu_ms", "enqueue_ms"]


# ----------------------------------------------------------------------------- helpers
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, normalize_newlines: bool = False) -> str:
    data = path.read_bytes()
    if normalize_newlines:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def run(cmd: list[str], cwd: Path = ROOT) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def assert_inside_repo(*modules) -> None:
    for module in modules:
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(ROOT):
            raise RuntimeError(f"{module.__name__} resolved outside the repository: {path}")


def jsonable(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def precision_flags() -> dict:
    b = torch.backends
    probes = {
        "float32_matmul_precision": torch.get_float32_matmul_precision,
        "cuda.matmul.allow_tf32": lambda: b.cuda.matmul.allow_tf32,
        "cuda.matmul.fp32_precision": lambda: b.cuda.matmul.fp32_precision,
        "cudnn.allow_tf32": lambda: b.cudnn.allow_tf32,
        "cudnn.benchmark": lambda: b.cudnn.benchmark,
        "cudnn.deterministic": lambda: b.cudnn.deterministic,
        "opt_einsum.is_available": lambda: b.opt_einsum.is_available(),
        "opt_einsum.enabled": lambda: b.opt_einsum.enabled,
        "opt_einsum.strategy": lambda: b.opt_einsum.strategy,
        "cuda.preferred_blas_library": lambda: b.cuda.preferred_blas_library(),
        "torch.num_threads": torch.get_num_threads,
    }
    flags = {}
    for name, probe in probes.items():
        try:
            flags[name] = jsonable(probe())
        except Exception as exc:  # flag absent in this torch version
            flags[name] = f"unavailable ({type(exc).__name__})"
    return flags


def environment(device: torch.device) -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "numpy": np.__version__,
    }
    try:
        import timm

        env["timm"] = timm.__version__
    except Exception:
        env["timm"] = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env["gpu_name"] = props.name
        env["gpu_capability"] = f"{props.major}.{props.minor}"
        env["gpu_total_memory_mib"] = round(props.total_memory / 2**20)
        env["nvidia_driver"] = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    else:
        env["cpu"] = platform.processor() or platform.machine()
    env["slurm"] = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST")}
    return env


def provenance() -> dict:
    upstream = ROOT / ".cache/upstream/rope-vit"
    dirty = run(["git", "status", "--porcelain", "--untracked-files=no"])
    return {
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty_tracked_files": [line[3:] for line in (dirty or "").splitlines() if line.strip()],
        "upstream_commit": run(["git", "-C", str(upstream), "rev-parse", "HEAD"]),
        "upstream_dirty": bool(run(["git", "-C", str(upstream), "status", "--porcelain"])),
        "script_sha256": sha256_file(Path(__file__), normalize_newlines=True),
    }


# ----------------------------------------------------------------------------- variants
def build_variants(model, configs, families, first_layers, correction_layers, singleton_layers):
    sq, disc, single = configs["square"], configs["disconnected"], configs["singleton"]
    variants = []

    def add(vid, family, method, layer, shape, alpha, gamma, tokens, fn):
        merged = 12 - layer if family not in ("baseline",) else 0
        cost_method = "baseline" if family in ("baseline", "harness", "singleton") else method
        macs = cm.model_block_macs(cost_method, layer if cost_method != "baseline" else 12)
        variants.append(
            {
                "variant": vid, "family": family, "method": method, "merge_layer": layer,
                "shape": shape, "alpha": alpha, "gamma": gamma, "tokens_after_merge": tokens,
                "merged_blocks": merged, "nominal_gmacs_per_image": macs / 1e9,
                "nominal_ratio_vs_baseline": macs / cm.model_block_macs("baseline"), "fn": fn,
            }
        )

    if "baseline" in families:
        add("baseline", "baseline", "baseline", 12, "none", 0.0, 0.0, 197, lambda x: model(x))
    if "harness" in families:
        add("harness_L12", "harness", "harness", 12, "square", 0.0, 0.0, 197,
            lambda x: emi.merged_forward(model, x, sq, 12, 0.0))
    if "singleton" in families:
        for L in singleton_layers:
            add(f"singleton_L{L}", "singleton", "singleton", L, "singleton", 0.0, 0.0, 197,
                lambda x, L=L: emi.merged_forward(model, x, single, L, 0.0))
    if "first" in families:
        for L in first_layers:
            add(f"first_L{L}", "first", "first", L, "square", 0.0, 0.0, 89,
                lambda x, L=L: emi.merged_forward(model, x, sq, L, 0.0))
    if "fourier" in families:
        for L in correction_layers:
            add(f"fourier_L{L}", "fourier", "fourier", L, "square", 0.25, 0.0, 89,
                lambda x, L=L: emi.merged_forward(model, x, sq, L, 0.25))
    if "size_bias" in families:
        for L in correction_layers:
            add(f"size_bias_L{L}", "size_bias", "size_bias", L, "square", 0.0, 1.0, 89,
                lambda x, L=L: ebc.merged_forward(model, x, sq, L, "size_bias"))
    if "shape_check" in families:
        add("first_L6_disconnected", "shape_check", "first", 6, "disconnected", 0.0, 0.0, 89,
            lambda x: emi.merged_forward(model, x, disc, 6, 0.0))
    return variants


# ----------------------------------------------------------------------------- gates
def no_hooks(model) -> bool:
    for module in model.modules():
        if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks:
            return False
    module_mod = torch.nn.modules.module
    for name in ("_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks"):
        if getattr(module_mod, name, None):
            return False
    return True


def run_gates(model, configs, variants, device, freqs_info) -> dict:
    gates = {}
    g = torch.Generator(device=device).manual_seed(2026)
    x = torch.randn((2, 3, 224, 224), generator=g, device=device)

    gates["no_hooks"] = no_hooks(model)
    assert gates["no_hooks"], "forward/backward hooks are attached; timings would be wrong"

    gates["cost_model_matches_per_block_macs"] = all(
        cm.block_macs(n) == emi.per_block_macs(n) for n in (cm.N_MERGED, cm.N_FULL)
    )
    assert gates["cost_model_matches_per_block_macs"]

    gates["freqs"] = freqs_info
    assert freqs_info["move_ok"], "moving freqs_cis changed the logits"

    emi.verify_singleton_identity(model, device)
    gates["singleton_identity"] = True

    with torch.inference_mode():
        reference = model(x)
        harness = emi.merged_forward(model, x, configs["square"], 12, 0.0)
        gates["harness_vs_baseline_max_abs"] = float((harness - reference).abs().max())
        torch.testing.assert_close(harness, reference, atol=1e-4, rtol=1e-4)

        for method, alpha in (("first", 0.0), ("fourier", 0.25)):
            new = ebc.merged_forward(model, x, configs["square"], 3, method)
            old = emi.merged_forward(model, x, configs["square"], 3, alpha)
            gates[f"bias_control_{method}_max_abs"] = float((new - old).abs().max())
            torch.testing.assert_close(new, old, atol=3e-4, rtol=2e-4)

        tokens = {name: int(cfg[1].shape[0]) for name, cfg in configs.items()}
        gates["tokens"] = tokens
        assert tokens == {"square": 89, "disconnected": 89, "singleton": 197}, tokens

        finite = {}
        for v in variants:
            out = v["fn"](x)
            finite[v["variant"]] = bool(out.shape == (2, 1000) and torch.isfinite(out).all())
        gates["finite_outputs"] = all(finite.values())
        assert gates["finite_outputs"], {k: ok for k, ok in finite.items() if not ok}
    return gates


# ----------------------------------------------------------------------------- timing
class Timer:
    def __init__(self, device):
        self.cuda = device.type == "cuda"

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def time_call(self, fn, x):
        self.sync()
        if self.cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter_ns()
            start.record()
            out = fn(x)
            end.record()
            t1 = time.perf_counter_ns()
            torch.cuda.synchronize()
            t2 = time.perf_counter_ns()
            gpu_ms = start.elapsed_time(end)
        else:
            t0 = time.perf_counter_ns()
            out = fn(x)
            t1 = t2 = time.perf_counter_ns()
            gpu_ms = float("nan")
        del out
        return (t2 - t0) / 1e6, gpu_ms, (t1 - t0) / 1e6


def peak_memory(fn, x, timer):
    if not timer.cuda:
        return float("nan"), float("nan"), float("nan")
    timer.sync()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    out = fn(x)
    timer.sync()
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    del out
    mib = 2**20
    return peak / mib, (peak - before) / mib, reserved / mib


def inject(variant_id, faults):
    kind = faults.get(variant_id)
    if kind == "oom":
        raise (OOM_ERRORS[0] if OOM_ERRORS else RuntimeError)("injected out-of-memory (smoke test)")
    if kind == "error":
        raise RuntimeError("injected error (smoke test)")


def summarize(v, batch, status, error, samples, rounds_done, args, memory):
    wall = np.array([s["wall_ms"] for s in samples], dtype=float)
    gpu = np.array([s["gpu_ms"] for s in samples], dtype=float)
    enq = np.array([s["enqueue_ms"] for s in samples], dtype=float)
    row = {k: v[k] for k in ("variant", "method", "merge_layer", "shape", "alpha", "gamma",
                             "tokens_after_merge", "merged_blocks")}
    row.update(batch_size=batch, status=status, error=error or "", rounds_completed=rounds_done,
               warmup_per_round=args.warmup, iters_per_round=args.iters, n_samples=len(wall))
    nan = float("nan")
    if len(wall):
        q25, med, q75 = np.percentile(wall, [25, 50, 75])
        per_round = [np.median([s["wall_ms"] for s in samples if s["round"] == r])
                     for r in sorted({s["round"] for s in samples})]
        row.update(
            wall_ms_median=med, wall_ms_q25=q25, wall_ms_q75=q75, wall_ms_iqr=q75 - q25,
            wall_ms_mean=wall.mean(), wall_ms_min=wall.min(),
            round_medians_ms=";".join(f"{m:.4f}" for m in per_round),
            gpu_ms_median=np.nanmedian(gpu) if np.isfinite(gpu).any() else nan,
            gpu_ms_iqr=(np.nanpercentile(gpu, 75) - np.nanpercentile(gpu, 25)) if np.isfinite(gpu).any() else nan,
            enqueue_ms_median=np.median(enq), ms_per_image=med / batch, images_per_s=batch / (med / 1e3),
        )
    else:
        for key in ("wall_ms_median", "wall_ms_q25", "wall_ms_q75", "wall_ms_iqr", "wall_ms_mean",
                    "wall_ms_min", "gpu_ms_median", "gpu_ms_iqr", "enqueue_ms_median",
                    "ms_per_image", "images_per_s"):
            row[key] = nan
        row["round_medians_ms"] = ""
    row["speedup_vs_baseline"] = nan  # filled once the baseline at this batch size is known
    row["peak_alloc_mib"], row["activation_peak_mib"], row["peak_reserved_mib"] = memory
    row["nominal_gmacs_per_image"] = v["nominal_gmacs_per_image"]
    row["nominal_ratio_vs_baseline"] = v["nominal_ratio_vs_baseline"]
    return row


def write_csv(path: Path, fields, rows, mode="w"):
    new = mode == "w" or not path.exists()
    with path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        if new:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{row[k]:.6g}" if isinstance(row[k], float) and math.isfinite(row[k])
                                 else ("" if isinstance(row[k], float) else row[k])) for k in fields})


def benchmark(variants, args, device, out_dir, faults):
    timer = Timer(device)
    summary_path, samples_path = out_dir / "latency_summary.csv", out_dir / "latency_samples.csv"
    write_csv(samples_path, SAMPLE_FIELDS, [])
    summary_rows, failed_at = [], {}
    any_error = False

    if timer.cuda and args.burn_in_s > 0:
        x = torch.randn((max(args.batch_sizes), 3, 224, 224), device=device)
        end = time.time() + args.burn_in_s
        with torch.inference_mode():
            while time.time() < end:
                variants[0]["fn"](x)
        timer.sync()
        del x

    for batch in sorted(args.batch_sizes):
        g = torch.Generator(device=device).manual_seed(args.seed * 1000 + batch)
        x = torch.randn((batch, 3, 224, 224), generator=g, device=device)
        state = {v["variant"]: {"samples": [], "status": "ok", "error": None, "rounds": 0,
                                "memory": (float("nan"),) * 3} for v in variants}
        for v in variants:
            if v["variant"] in failed_at:
                state[v["variant"]]["status"] = f"skipped_after_{failed_at[v['variant']]}"
        for r in range(args.rounds):
            order = random.Random(args.seed * 1000 + batch * 10 + r).sample(variants, k=len(variants))
            for pos, v in enumerate(order):
                st = state[v["variant"]]
                if st["status"] != "ok":
                    continue
                try:
                    with torch.inference_mode():
                        inject(v["variant"], faults)
                        if r == 0:
                            st["memory"] = peak_memory(v["fn"], x, timer)
                        for _ in range(args.warmup):
                            v["fn"](x)
                        timer.sync()
                        gc.collect()
                        gc.disable()
                        try:
                            rows = []
                            for i in range(args.iters):
                                wall, gpu, enq = timer.time_call(v["fn"], x)
                                rows.append({"variant": v["variant"], "batch_size": batch, "round": r,
                                             "order_pos": pos, "iter": i, "wall_ms": wall,
                                             "gpu_ms": gpu, "enqueue_ms": enq})
                        finally:
                            gc.enable()
                    st["samples"].extend(rows)
                    st["rounds"] += 1
                    write_csv(samples_path, SAMPLE_FIELDS, rows, mode="a")
                except OOM_ERRORS as exc:
                    st["status"], st["error"] = "oom", str(exc).splitlines()[0][:200]
                    failed_at[v["variant"]] = "oom"
                    if timer.cuda:
                        torch.cuda.empty_cache()
                except Exception as exc:  # record and continue with other variants
                    st["status"], st["error"] = "error", f"{type(exc).__name__}: {exc}"[:300]
                    failed_at[v["variant"]] = "error"
                    any_error = True
                    traceback.print_exc()
        batch_rows = [summarize(v, batch, state[v["variant"]]["status"], state[v["variant"]]["error"],
                                state[v["variant"]]["samples"], state[v["variant"]]["rounds"], args,
                                state[v["variant"]]["memory"]) for v in variants]
        base = next((row for row in batch_rows if row["variant"] == "baseline" and row["status"] == "ok"), None)
        for row in batch_rows:
            if base and row["status"] == "ok":
                row["speedup_vs_baseline"] = base["wall_ms_median"] / row["wall_ms_median"]
        summary_rows.extend(batch_rows)
        write_csv(summary_path, SUMMARY_FIELDS, summary_rows)
        ok = sum(row["status"] == "ok" for row in batch_rows)
        print(f"batch {batch}: {ok}/{len(batch_rows)} configurations ok", flush=True)
        del x
    return summary_rows, any_error


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Merged-token RoPE-ViT-S latency benchmark (synthetic inputs).")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32, 128])
    p.add_argument("--variants", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    p.add_argument("--first-layers", nargs="+", type=int, default=FIRST_LAYERS)
    p.add_argument("--correction-layers", nargs="+", type=int, default=CORRECTION_LAYERS)
    p.add_argument("--singleton-layers", nargs="+", type=int, default=SINGLETON_LAYERS)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--burn-in-s", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-freqs-on-cpu", action="store_true",
                   help="do not move model.freqs_cis to the device once (upstream default behaviour)")
    p.add_argument("--random-weights", action="store_true", help="skip the checkpoint (smoke tests only)")
    p.add_argument("--smoke", action="store_true", help="tiny settings for a quick end-to-end check")
    p.add_argument("--inject-fault", action="append", default=[], metavar="VARIANT:{oom,error}",
                   help="smoke tests only: make one variant fail to exercise error handling")
    p.add_argument("--out-dir", type=Path, required=True, help="output directory (must not exist)")
    args = p.parse_args(argv)
    if args.smoke:
        args.batch_sizes, args.warmup, args.iters, args.rounds, args.burn_in_s = [1, 2], 2, 5, 1, 0.0
        args.first_layers, args.correction_layers, args.singleton_layers = [0, 6, 11], [6], [0]
    else:
        if args.warmup < 20 or args.iters < 100:
            p.error("course timing standard requires --warmup >= 20 and --iters >= 100 (use --smoke for tests)")
        if args.random_weights or args.inject_fault:
            p.error("--random-weights and --inject-fault are only allowed with --smoke")
    for layer in (*args.first_layers, *args.correction_layers, *args.singleton_layers):
        if not 0 <= layer <= 11:
            p.error("merge layers must be in 0..11")
    if any(b < 1 for b in args.batch_sizes):
        p.error("batch sizes must be positive")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if out_dir.exists():
        print(f"Refusing to overwrite existing output directory: {out_dir}", file=sys.stderr)
        return 3
    out_dir.mkdir(parents=True, exist_ok=False)
    meta_path = out_dir / "latency_meta.json"
    faults = dict(item.split(":", 1) for item in args.inject_fault)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "description": "Merged-token RoPE-ViT-S latency benchmark; synthetic inputs; post-freeze systems measurement",
        "argv": sys.argv[1:] if argv is None else list(argv),
        "started_utc": utc_now(),
        "status": "running",
        "timing_protocol": {
            "batch_sizes": sorted(args.batch_sizes), "warmup_per_round": args.warmup,
            "timed_iters_per_round": args.iters, "rounds": args.rounds, "burn_in_s": args.burn_in_s,
            "seed": args.seed, "sample": "synchronized wall-clock time of one forward call on one batch",
            "order": "seeded random interleaving of variants within each round",
        },
    }

    def save(status=None, **extra):
        if status:
            meta["status"] = status
        meta.update(extra)
        meta_path.write_text(json.dumps(meta, indent=2, default=jsonable) + "\n", encoding="utf-8", newline="\n")

    try:
        assert_inside_repo(emi, ebc, ma, cm)
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        torch.manual_seed(args.seed)
        meta["environment"] = environment(device)
        meta["provenance"] = provenance()
        meta["model"] = {"id": ma.MODEL_ID, "revision": ma.REVISION, "random_weights": args.random_weights}
        if args.random_weights:
            model = ma.vit_rope.rope_axial_deit_small_patch16_LS(pretrained=False).to(device).eval()
        else:
            model = ma.load_model(device)
            from huggingface_hub import hf_hub_download

            ckpt = Path(hf_hub_download(repo_id=ma.MODEL_ID, filename="pytorch_model.bin", revision=ma.REVISION,
                                        cache_dir=str(ROOT / ".cache/huggingface/hub"), local_files_only=True))
            meta["model"]["checkpoint_sha256"] = sha256_file(ckpt)
        meta["precision_flags"] = precision_flags()
        save()

        # freqs_cis is a plain attribute (not a buffer) upstream, so model.to(device) leaves it on
        # the CPU and every forward copies it. Moving it once must not change any logit.
        freqs = model.freqs_cis
        freqs_info = {
            "type": type(freqs).__name__, "dtype": str(freqs.dtype), "shape": list(freqs.shape),
            "initial_device": str(freqs.device),
            "is_buffer": "freqs_cis" in dict(model.named_buffers()),
            "moved_to_device_once": not args.keep_freqs_on_cpu,
        }
        g = torch.Generator(device=device).manual_seed(7)
        probe = torch.randn((2, 3, 224, 224), generator=g, device=device)
        with torch.inference_mode():
            before = model(probe)
            if not args.keep_freqs_on_cpu:
                model.freqs_cis = freqs.to(device)
            after = model(probe)
        freqs_info["bitwise_equal_after_move"] = bool(torch.equal(before, after))
        freqs_info["max_abs_diff_after_move"] = float((before - after).abs().max())
        freqs_info["move_ok"] = bool(torch.allclose(before, after, atol=1e-6, rtol=1e-6))
        freqs_info["final_device"] = str(model.freqs_cis.device)

        build_times = {}
        configs = {}
        for name, regions in (("square", partition("square")), ("disconnected", partition("disconnected")),
                              ("singleton", [[i] for i in range(197)])):
            t0 = time.perf_counter()
            configs[name] = emi.make_config(regions, model.freqs_cis, device)
            build_times[name] = time.perf_counter() - t0
        meta["config_build_s"] = build_times

        variants = build_variants(model, configs, set(args.variants), args.first_layers,
                                  args.correction_layers, args.singleton_layers)
        if not variants or variants[0]["variant"] != "baseline":
            raise RuntimeError("the baseline variant is required (it anchors speedups and the burn-in)")
        meta["variants"] = [{k: v[k] for k in v if k != "fn"} for v in variants]
        unknown = set(faults) - {v["variant"] for v in variants}
        if unknown:
            raise RuntimeError(f"--inject-fault names unknown variants: {sorted(unknown)}")
        save()
    except Exception as exc:
        traceback.print_exc()
        save("setup_failed", error=f"{type(exc).__name__}: {exc}", finished_utc=utc_now())
        return 3

    try:
        meta["gates"] = run_gates(model, configs, variants, device, freqs_info)
        save()
    except Exception as exc:
        traceback.print_exc()
        save("gate_failed", error=f"{type(exc).__name__}: {exc}", finished_utc=utc_now())
        print("GATE FAILED: nothing was timed.", flush=True)
        return 2

    print(f"Gates passed; timing {len(variants)} variants x {len(args.batch_sizes)} batch sizes", flush=True)
    rows, any_error = benchmark(variants, args, device, out_dir, faults)
    statuses = {}
    for row in rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    save("completed_with_errors" if any_error else "completed", finished_utc=utc_now(), status_counts=statuses)
    print(f"Benchmark {'completed with errors' if any_error else 'completed'}: {statuses}", flush=True)
    print(f"Outputs: {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}", flush=True)
    return 1 if any_error else 0


if __name__ == "__main__":
    sys.exit(main())
