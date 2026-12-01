"""Latency of first-order merging across token budgets (synthetic inputs; no images).

Variants: the unmerged baseline, and first-order merging with m in {9, 18, 27, 36, 49}
2x2 squares (197 - 3m tokens) after layer L in {0, 3, 6, 9, 11}. It uses the same timing
protocol and helpers as scripts/benchmark_latency.py: >= 20 warm-up and >= 100 timed
iterations per round, interleaved seeded rounds, median and IQR, with correctness gates
before any timing.

  python scripts/followup_budget_latency.py --out-dir results/jobs/<job>/budget_latency
  python scripts/followup_budget_latency.py --device cpu --smoke --out-dir results/tmp/x
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import benchmark_latency as bl  # noqa: E402
import evaluate_merged_inference as emi  # noqa: E402
from followup_merged_eval import BUDGETS, budget_partition  # noqa: E402
from measure_attention import load_model  # noqa: E402

LAYERS = (0, 3, 6, 9, 11)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32, 128])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    if args.smoke:
        args.batch_sizes, args.warmup, args.iters, args.rounds = [1, 2], 2, 5, 1
    elif args.warmup < 20 or args.iters < 100:
        p.error("timing standard: --warmup >= 20 and --iters >= 100")
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if out_dir.exists():
        print(f"refusing to overwrite {out_dir}", file=sys.stderr)
        return 3
    out_dir.mkdir(parents=True)
    device = torch.device(args.device)
    model = load_model(device)
    model.freqs_cis = model.freqs_cis.to(device)
    layers = (0, 9) if args.smoke else LAYERS
    budgets = (9, 49) if args.smoke else BUDGETS
    configs = {m: emi.make_config(budget_partition(m), model.freqs_cis, device) for m in budgets}

    variants = [{"variant": "baseline", "method": "baseline", "merge_layer": 12, "shape": "none", "alpha": 0.0,
                 "gamma": 0.0, "tokens_after_merge": 197, "merged_blocks": 0, "nominal_gmacs_per_image": float("nan"),
                 "nominal_ratio_vs_baseline": 1.0, "fn": lambda x: model(x)}]
    for m in budgets:
        for L in layers:
            variants.append({"variant": f"budget{m}_L{L}", "method": "first", "merge_layer": L, "shape": f"budget{m}",
                             "alpha": 0.0, "gamma": 0.0, "tokens_after_merge": 197 - 3 * m, "merged_blocks": 12 - L,
                             "nominal_gmacs_per_image": float("nan"), "nominal_ratio_vs_baseline": float("nan"),
                             "fn": lambda x, m=m, L=L: emi.merged_forward(model, x, configs[m], L, 0.0)})
    # Gates: no hooks; every variant gives finite logits; budget-49 at L=12 equals the baseline.
    assert bl.no_hooks(model)
    g = torch.Generator(device=device).manual_seed(2026)
    x = torch.randn((2, 3, 224, 224), generator=g, device=device)
    with torch.inference_mode():
        for v in variants:
            out = v["fn"](x)
            assert out.shape == (2, 1000) and torch.isfinite(out).all(), v["variant"]
        cfg = configs[budgets[-1]]
        torch.testing.assert_close(emi.merged_forward(model, x, cfg, 12, 0.0), model(x), atol=1e-4, rtol=1e-4)
    meta = {"started_utc": bl.utc_now(), "environment": bl.environment(device), "provenance": bl.provenance(),
            "precision_flags": bl.precision_flags(), "budgets": list(budgets), "layers": list(layers),
            "timing_protocol": {"batch_sizes": args.batch_sizes, "warmup": args.warmup, "iters": args.iters,
                                "rounds": args.rounds, "seed": args.seed}}
    rows, any_error = bl.benchmark(variants, argparse.Namespace(batch_sizes=args.batch_sizes, warmup=args.warmup,
                                                                iters=args.iters, rounds=args.rounds, seed=args.seed,
                                                                burn_in_s=0.0 if args.smoke else 10.0),
                                   device, out_dir, {})
    meta["finished_utc"] = bl.utc_now()
    meta["status"] = "completed_with_errors" if any_error else "completed"
    (out_dir / "latency_meta.json").write_text(json.dumps(meta, indent=2, default=bl.jsonable) + "\n",
                                               encoding="utf-8", newline="\n")
    print(f"Budget latency: {meta['status']} ({len(rows)} rows) -> {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")
    return 1 if any_error else 0


if __name__ == "__main__":
    sys.exit(main())
