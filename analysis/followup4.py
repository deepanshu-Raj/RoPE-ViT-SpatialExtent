"""Fourth follow-up (PREREG-2026-12-03, ImageNet-1k val): numbers and pre-registered scoring.

Written and committed BEFORE the job's results exist. All inputs are optional.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.stats import DrawStream, mean_ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASELINE = {m: RESULTS / f"followup4_baseline_{m}_imagenet1kval_pos0_n50000_seed42.csv" for m in ("small", "base", "large")}
CONFIRM = RESULTS / "followup4_confirm_imagenet1kval_pos0_n10000_seed42.csv"
KL = RESULTS / "followup4_kl_imagenet1kval_pos10000_n500_seed42.csv"
REPORTED_SMALL = 80.9  # ImageNet-1k top-1 reported for the checkpoint (docs/EXPERIMENTS.md 5.1)


def accuracy(df):
    ref = df.groupby("position")["reference_correct"].first().sort_index().to_numpy(float)
    acc = {k: g.set_index("position")["correct"].sort_index().to_numpy(float)
           for k, g in df.groupby(["merge_layer", "partition", "method"])}
    return ref, acc


def contrasts(df):
    ref, acc = accuracy(df)
    n = len(ref)
    pairs = {"K1": ((6, "fixed18", "first"), (9, "fixed36", "first")),
             "K2": ((6, "adaptive54", "first"), (6, "fixed18", "first")),
             "K3": ((6, "adaptive54", "first"), (6, "random54", "first")),
             "E1": ((9, "square", "fourier"), (9, "square", "first"))}
    out = {}
    for key, (a, b) in pairs.items():
        diff = 100 * (acc[a] - acc[b])
        out[key] = mean_ci(diff, DrawStream(n).next())
    out["E4"] = mean_ci(100 * (ref - acc[(9, "fixed36", "first")]), DrawStream(n).next())
    return out, 100 * ref.mean(), n


def add_numbers(N) -> dict:
    found = {m: p.exists() for m, p in BASELINE.items()}
    found.update(confirm=CONFIRM.exists(), kl=KL.exists())
    for m, p in BASELINE.items():
        if p.exists():
            df = pd.read_csv(p)
            N.add(f"fu4/top1/{m}", 100 * df["correct"].mean(), "{:.2f}", "ImageNet-1k val (n=50,000)", p.name,
                  "uncompressed top-1 (%)")
    if CONFIRM.exists():
        c, ref, n = contrasts(pd.read_csv(CONFIRM))
        N.add("fu4/confirm/top1/ref", ref, "{:.2f}", "ImageNet-1k val positions 0-9999", CONFIRM.name, "uncompressed top-1")
        names = {"K1": "m18l6-vs-m36l9", "K2": "adaptive54-vs-fixed18-l6", "K3": "adaptive54-vs-random54-l6",
                 "E1": "fourier-vs-first-l9", "E4": "ref-vs-m36l9"}
        for k, (m, lo, hi) in c.items():
            N.add(f"fu4/confirm/d/{names[k]}", m, "{:+.2f}", "ImageNet-1k val positions 0-9999 (n=10,000)",
                  CONFIRM.name, f"paired top-1 difference {names[k]} (pp)", ci=(lo, hi))
    if KL.exists():
        img = pd.read_csv(KL).groupby(["shape", "position"])[[f"kl_{m}" for m in ("a0", "a025", "a1", "clip", "g1")]].mean()
        eq = img.groupby(level="position").mean().mean()
        for m in ("a0", "a025", "a1", "clip", "g1"):
            N.add(f"fu4/kl/{m}/eq", float(eq[f"kl_{m}"]), "{:.5f}", "ImageNet-1k val positions 10000-10499 (n=500)",
                  KL.name, f"equal-weight KL, estimator {m}")
    return found


def report() -> str | None:
    rows = []
    tops = {m: 100 * pd.read_csv(p)["correct"].mean() for m, p in BASELINE.items() if p.exists()}
    if "small" in tops:
        rows.append(("R0", abs(tops["small"] - REPORTED_SMALL) <= 0.5,
                     f"small top-1 {tops['small']:.2f}% vs reported {REPORTED_SMALL}%"))
    if len(tops) == 3:
        rows.append(("R1", tops["small"] < tops["base"] < tops["large"],
                     ", ".join(f"{m} {v:.2f}%" for m, v in tops.items())))
    if CONFIRM.exists():
        c, ref, n = contrasts(pd.read_csv(CONFIRM))
        for k in ("K1", "K2", "K3"):
            m, lo, hi = c[k]
            rows.append((k, lo > 0, f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}] pp (n={n})"))
        m, lo, hi = c["E1"]
        rows.append(("E1", -0.5 < lo and hi < 0.5, f"Fourier - first, L9 square: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] pp"))
        m, lo, hi = c["E4"]
        rows.append(("E4", 1.0 <= m <= 5.0, f"uncompressed - 36 squares after L9: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] pp"))
    if KL.exists():
        img = pd.read_csv(KL).groupby(["shape", "position"])[["kl_a0", "kl_a025", "kl_a1", "kl_g1"]].mean()
        eq = img.groupby(level="position").mean().mean()
        sq = img.loc["square"].mean()
        rows.append(("E2", eq["kl_a025"] < eq["kl_a0"] and eq["kl_a1"] > eq["kl_a025"],
                     f"eq KL a0 {eq['kl_a0']:.4f}, a025 {eq['kl_a025']:.4f}, a1 {eq['kl_a1']:.4f}"))
        rows.append(("E3", sq["kl_g1"] < sq["kl_a025"], f"square KL g1 {sq['kl_g1']:.4f} vs a025 {sq['kl_a025']:.4f}"))
    if not rows:
        return None
    lines = ["| ID | outcome | observed |", "|---|---|---|"]
    lines += [f"| {i} | {'confirmed' if bool(ok) else 'refuted'} | {obs} |" for i, ok, obs in rows]
    return "\n".join(lines) + "\n"
