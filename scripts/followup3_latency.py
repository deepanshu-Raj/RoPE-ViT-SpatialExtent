"""Latency across token budgets for a chosen model and precision (PREREG-2026-12-02).

Variants: the unmerged baseline, and first-order merging with m in {9, 18, 27, 36, 49}
2x2 squares after the model's merge layers (small/base: 0/3/6/9/11; large: 0/6/12/18/22).
--amp bf16 runs every variant under torch.autocast(bfloat16). The RoPE complex arithmetic
stays in fp32, because the merging code casts it explicitly. Same protocol and helpers as
scripts/benchmark_latency.py (>= 20 warm-up, >= 100 timed iterations, 3 interleaved
rounds, median and IQR). Synthetic inputs only.

  python scripts/followup3_latency.py --model small --amp bf16 --out-dir results/jobs/<job>/lat_small_bf16
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import benchmark_latency as bl  # noqa: E402
import evaluate_merged_inference as emi  # noqa: E402
import model_zoo  # noqa: E402
from followup_merged_eval import BUDGETS, budget_partition  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", choices=tuple(model_zoo.MODELS), default="small")
    p.add_argument("--amp", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32, 128])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--random-weights", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    if args.smoke:
        args.batch_sizes, args.warmup, args.iters, args.rounds = [1], 2, 3, 1
    elif args.warmup < 20 or args.iters < 100 or args.random_weights:
        p.error("timing standard: --warmup >= 20, --iters >= 100, real weights")
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if out_dir.exists():
        print(f"refusing to overwrite {out_dir}", file=sys.stderr)
        return 3
    out_dir.mkdir(parents=True)
    device = torch.device(args.device)
    model = model_zoo.load(args.model, device, random_weights=args.random_weights)
    model.freqs_cis = model.freqs_cis.to(device)
    layers = [0, *model_zoo.DEFAULT_LAYERS[args.model]]
    budgets = (9, 49) if args.smoke else BUDGETS
    if args.smoke:
        layers = layers[:2]
    configs = {m: emi.make_config(budget_partition(m), model.freqs_cis, device) for m in budgets}
    amp = (lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16)) if args.amp == "bf16" \
        else contextlib.nullcontext

    def wrap(fn):
        def run(x):
            with amp():
                return fn(x)
        return run

    nan = float("nan")
    variants = [{"variant": "baseline", "method": "baseline", "merge_layer": len(model.blocks), "shape": "none",
                 "alpha": 0.0, "gamma": 0.0, "tokens_after_merge": 197, "merged_blocks": 0,
                 "nominal_gmacs_per_image": nan, "nominal_ratio_vs_baseline": 1.0, "fn": wrap(lambda x: model(x))}]
    for m in budgets:
        for L in layers:
            variants.append({"variant": f"budget{m}_L{L}", "method": "first", "merge_layer": L, "shape": f"budget{m}",
                             "alpha": 0.0, "gamma": 0.0, "tokens_after_merge": 197 - 3 * m,
                             "merged_blocks": len(model.blocks) - L, "nominal_gmacs_per_image": nan,
                             "nominal_ratio_vs_baseline": nan,
                             "fn": wrap(lambda x, m=m, L=L: emi.merged_forward(model, x, configs[m], L, 0.0))})
    assert bl.no_hooks(model)
    g = torch.Generator(device=device).manual_seed(2026)
    x = torch.randn((2, 3, 224, 224), generator=g, device=device)
    agreement = {}
    with torch.inference_mode():
        ref32 = model(x)
        for v in variants:
            out = v["fn"](x).float()
            assert out.shape == (2, 1000) and torch.isfinite(out).all(), v["variant"]
        agreement["baseline_max_abs_logit_diff_vs_fp32"] = float((variants[0]["fn"](x).float() - ref32).abs().max())
    meta = {"started_utc": bl.utc_now(), "model": args.model, "amp": args.amp, "environment": bl.environment(device),
            "provenance": bl.provenance(), "precision_flags": bl.precision_flags(), "budgets": list(budgets),
            "layers": layers, "gates": agreement,
            "timing_protocol": {"batch_sizes": args.batch_sizes, "warmup": args.warmup, "iters": args.iters,
                                "rounds": args.rounds, "seed": args.seed}}
    ns = argparse.Namespace(batch_sizes=args.batch_sizes, warmup=args.warmup, iters=args.iters, rounds=args.rounds,
                            seed=args.seed, burn_in_s=0.0 if args.smoke else 10.0)
    rows, any_error = bl.benchmark(variants, ns, device, out_dir, {})
    meta["finished_utc"] = bl.utc_now()
    meta["status"] = "completed_with_errors" if any_error else "completed"
    (out_dir / "latency_meta.json").write_text(json.dumps(meta, indent=2, default=bl.jsonable) + "\n",
                                               encoding="utf-8", newline="\n")
    print(f"Latency {args.model}/{args.amp}: {meta['status']} ({len(rows)} rows)")
    return 1 if any_error else 0


if __name__ == "__main__":
    sys.exit(main())
