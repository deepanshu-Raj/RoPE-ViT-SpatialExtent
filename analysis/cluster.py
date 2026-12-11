"""Optional cluster-job inputs: validation, summary numbers, and PREREG-2026-11-30 scoring.

Written and committed BEFORE the cluster results exist, so the scoring rules for every
pre-registered prediction are fixed in advance. Everything here is optional: when the
files are absent the paper falls back to nominal costs (\\ifhavelatency etc. are false).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SWEEP = RESULTS / ("merged_bias_control_imagenetv2_offset4200_n1000_layers0-1-2-3-4-5-6-7-8-9-10-11"
                   "_shapessquare-disconnected_seed42.csv")
RERUN = RESULTS / "merged_inference_imagenetv2_offset2800_n200_layers6-9_seed42.csv"
RERUN_3_11 = RESULTS / "merged_inference_imagenetv2_offset2800_n200_layers3-11_seed42.csv"
LATENCY_COLUMNS = {"variant", "method", "merge_layer", "batch_size", "status", "wall_ms_median", "wall_ms_iqr",
                   "speedup_vs_baseline", "peak_alloc_mib", "warmup_per_round", "iters_per_round",
                   "nominal_ratio_vs_baseline"}
R_NOM = {0: 0.568, 3: 0.426, 6: 0.284, 9: 0.142, 11: 0.047}


def latency_files(results: Path = RESULTS) -> list[Path]:
    return sorted(p for p in results.glob("jobs/job*/benchmark/latency_summary.csv"))


def load_latency(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = LATENCY_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if ((df["warmup_per_round"] < 20) | (df["iters_per_round"] < 100)).any():
        raise ValueError(f"{path}: violates the >=20 warm-up / >=100 timed iteration standard")
    return df


def summarize_latency(N, df: pd.DataFrame, tag: str, source: str):
    ok = df[df["status"] == "ok"].set_index(["variant", "batch_size"])
    split = f"synthetic inputs, {tag}"
    for (variant, batch), row in ok.iterrows():
        v = variant.replace("_", "")
        N.add(f"lat/{tag}/ms/{v}/b{batch}", float(row["wall_ms_median"]), "{:.2f}", split, source,
              "median wall-clock latency per batch (ms)")
        N.add(f"lat/{tag}/iqr/{v}/b{batch}", float(row["wall_ms_iqr"]), "{:.2f}", split, source, "IQR (ms)")
        N.add(f"lat/{tag}/speedup/{v}/b{batch}", float(row["speedup_vs_baseline"]), "{:.2f}", split, source,
              "baseline median / variant median")
        if np.isfinite(row["peak_alloc_mib"]):
            N.add(f"lat/{tag}/mem/{v}/b{batch}", float(row["peak_alloc_mib"]), "{:.0f}", split, source,
                  "peak allocated memory (MiB)")
        N.add(f"lat/{tag}/thr/{v}/b{batch}", 1000.0 * batch / float(row["wall_ms_median"]), "{:.0f}", split,
              source, "throughput (images/s) = batch size / median latency")
    # Variability: the largest interquartile range relative to the median, over all variants at a batch size.
    for batch, g in ok.reset_index().groupby("batch_size"):
        rel = 100.0 * g["wall_ms_iqr"] / g["wall_ms_median"]
        N.add(f"lat/{tag}/iqrrelmax/b{batch}", float(rel.max()), "{:.1f}", split, source,
              "max over variants of IQR / median (%)")


def summarize_classification(N, df: pd.DataFrame, offset: int, n: int, tag: str, source: str, by: str):
    ref = df.groupby("image_index")["reference_correct"].agg(["min", "max"])
    if not (ref["min"] == ref["max"]).all():
        raise ValueError(f"{source}: reference_correct differs across variants")
    if not df["image_index"].between(offset, offset + n - 1).all() or df["image_index"].nunique() != n:
        raise ValueError(f"{source}: unexpected image indices")
    split = f"dev {offset}-{offset + n - 1} (n={n})"
    N.add(f"{tag}/top1/ref", 100 * ref["min"].mean(), "{:.2f}", split, source, "uncompressed top-1 (%)")
    for (layer, shape, method), g in df.groupby(["merge_layer", "shape", by]):
        m = str(method).replace("_", "").replace(".", "")
        N.add(f"{tag}/top1/l{layer}/{shape}/{m}", 100 * g["correct"].mean(), "{:.2f}", split, source, "top-1 (%)")


def add_optional(N) -> dict:
    found = {"latency": False, "depth_sweep": False, "dev_rerun": False, "latency_files": []}
    for path in latency_files():
        df = load_latency(path)
        # The first benchmark is registered as "main" so the paper can reference it before the job id exists.
        tag = "main" if not found["latency"] else path.parents[1].name.replace("_", "")
        summarize_latency(N, df, tag, path.relative_to(ROOT).as_posix())
        found["latency"] = True
        found["latency_files"].append(path.relative_to(ROOT).as_posix())
    if SWEEP.exists():
        summarize_classification(N, pd.read_csv(SWEEP), 4200, 1000, "depth/dev", SWEEP.name, "method")
        found["depth_sweep"] = True
    if RERUN.exists():
        rerun, old = pd.read_csv(RERUN), pd.read_csv(RERUN_3_11)
        a = rerun.groupby("image_index")["reference_correct"].first()
        b = old.groupby("image_index")["reference_correct"].first()
        if not a.index.equals(b.index):
            raise ValueError("rerun images differ from the layers 3/11 archive")
        N.add("h3/devmi/rerun/refagree", int((a == b).sum()), "{:d}", "dev 2800-2999 (n=200)", RERUN.name,
              "images whose reference correctness matches the layers 3/11 archive")
        summarize_classification(N, rerun, 2800, 200, "h3/devmirerun", RERUN.name, "alpha")
        found["dev_rerun"] = True
    from analysis import followup  # post-hoc follow-ups (PREREG-2026-12-01), all optional

    found["followup"] = followup.add_numbers(N)
    from analysis import followup3  # third follow-up (PREREG-2026-12-02), all optional

    found["followup3"] = followup3.add_numbers(N)
    from analysis import followup4  # fourth follow-up (PREREG-2026-12-03, ImageNet-1k val), optional

    found["followup4"] = followup4.add_numbers(N)
    return found


# ----------------------------------------------------------------------------- PREREG scoring
def _lat(df, variant, batch, col="wall_ms_median"):
    row = df[(df["variant"] == variant) & (df["batch_size"] == batch) & (df["status"] == "ok")]
    return float(row[col].iloc[0]) if len(row) else float("nan")


def score_latency(df: pd.DataFrame) -> list[tuple[str, bool | None, str]]:
    out = []
    batches = sorted(df["batch_size"].unique())
    S = lambda v, b: _lat(df, "baseline", b) / _lat(df, v, b)  # noqa: E731
    vals = [S("harness_L12", b) for b in batches]
    out.append(("P1", all(0.95 <= s <= 1.05 for s in vals), "harness S = " + ", ".join(f"{s:.3f}" for s in vals)))
    vals = [S("singleton_L0", b) for b in batches]
    out.append(("P2", all(0.85 <= s <= 1.05 for s in vals), "singleton_L0 S = " + ", ".join(f"{s:.3f}" for s in vals)))
    if 1 in batches:
        vals = {L: S(f"first_L{L}", 1) for L in range(12)}
        out.append(("P3", all(s <= 1.25 for s in vals.values()), f"max first-order S at B=1 = {max(vals.values()):.3f}"))
    if 128 in batches:
        res = {L: 1 - 1 / S(f"first_L{L}", 128) for L in (0, 3, 6, 9)}
        ok = all(0.7 * R_NOM[L] <= r <= R_NOM[L] + 0.05 for L, r in res.items())
        out.append(("P4", ok, "realized reduction " + ", ".join(f"L{L} {100 * r:.1f}% (nom {100 * R_NOM[L]:.1f})"
                                                                 for L, r in res.items())))
    mono = []
    for L in range(10):
        s = [S(f"first_L{L}", b) for b in batches]
        mono.append(all(b2 >= b1 - 0.03 for b1, b2 in zip(s, s[1:])))
    out.append(("P5", all(mono), f"{sum(mono)}/10 layers non-decreasing in B"))
    fs = [S(f"fourier_L{L}", b) for L in (3, 6, 9, 11) for b in batches]
    out.append(("P6", all(s < 1 for s in fs), f"max Fourier S = {max(fs):.3f}"))
    if 128 in batches:
        r11, r3 = 1 / S("fourier_L11", 128), 1 / S("fourier_L3", 128)
        out.append(("P6b", r11 >= 1.3 and r3 >= 3.0, f"Fourier/baseline at B=128: L11 {r11:.2f}, L3 {r3:.2f}"))
    worst_big, worst_b1 = 0.0, 0.0
    for L in (3, 6, 9, 11):
        for b in batches:
            ratio = _lat(df, f"size_bias_L{L}", b) / _lat(df, f"first_L{L}", b) - 1
            if b >= 32:
                worst_big = max(worst_big, abs(ratio))
            if b == 1:
                worst_b1 = max(worst_b1, ratio)
    out.append(("P7", worst_big <= 0.05 and worst_b1 <= 0.15, f"max abs(size/first - 1) B>=32 {100 * worst_big:.1f}%, "
                                                             f"B=1 slowdown {100 * worst_b1:.1f}%"))
    vals = [_lat(df, "first_L6_disconnected", b) / _lat(df, "first_L6", b) for b in batches]
    out.append(("P8", all(0.97 <= v <= 1.03 for v in vals), "disconnected/square = " + ", ".join(f"{v:.3f}" for v in vals)))
    if 128 in batches:
        base = _lat(df, "baseline", 128, "peak_alloc_mib")
        f = [_lat(df, f"fourier_L{L}", 128, "peak_alloc_mib") / base for L in (3, 6, 9, 11)]
        fo = [_lat(df, f"first_L{L}", 128, "peak_alloc_mib") / base for L in range(12)]
        ok = all(x >= 3 for x in f) and all(0.5 <= x <= 1.1 for x in fo)
        out.append(("P9", ok, f"Fourier mem ratio min {min(f):.2f}; first-order range {min(fo):.2f}-{max(fo):.2f}"))
    return out


def score_freqs(main: pd.DataFrame, cpu_freqs: pd.DataFrame) -> tuple[str, bool | None, str]:
    diffs = []
    for b in (1, 32):
        a, c = _lat(main, "baseline", b), _lat(cpu_freqs, "baseline", b)
        diffs.append(abs(c / a - 1))
    return ("P10", all(d < 0.05 for d in diffs), "baseline change " + ", ".join(f"{100 * d:.1f}%" for d in diffs))


def score_rerun(rerun: pd.DataFrame, old: pd.DataFrame) -> tuple[str, bool, str]:
    expected = {(6, 0.0): 58.0, (6, 0.25): 58.0, (9, 0.0): 60.0, (9, 0.25): 60.0}
    got = {(int(l), float(a)): 100 * g["correct"].mean() for (l, a), g in rerun.groupby(["merge_layer", "alpha"])}
    ref = 100 * rerun.groupby("image_index")["reference_correct"].first().mean()
    agree = int((rerun.groupby("image_index")["reference_correct"].first()
                 == old.groupby("image_index")["reference_correct"].first()).sum())
    ok = all(abs(got[k] - v) <= 0.5 for k, v in expected.items()) and abs(ref - 65.5) <= 0.5 and agree >= 199
    return ("R1", ok, ", ".join(f"L{k[0]} a{k[1]:g}: {got[k]:.2f}" for k in expected) + f"; ref {ref:.2f}; agree {agree}/200")


def score_sweep(df: pd.DataFrame) -> list[tuple[str, bool, str]]:
    ref = 100 * df.groupby("image_index")["reference_correct"].first().mean()
    t = lambda L, s, m: 100 * df[(df.merge_layer == L) & (df["shape"] == s) & (df["method"] == m)]["correct"].mean()  # noqa: E731
    out = [("D1", 63 <= ref <= 73, f"reference {ref:.2f}%")]
    sq = [t(L, "square", "first") for L in range(12)]
    drops = max(a - b for a, b in zip(sq, sq[1:]))
    ok = drops <= 2.0 and sq[11] - sq[6] >= 4 and sq[6] - sq[3] >= 15
    out.append(("D2", ok, f"max adjacent drop {drops:.2f} pp; L11-L6 {sq[11] - sq[6]:.2f}; L6-L3 {sq[6] - sq[3]:.2f}"))
    d = {L: sq[L] - ref for L in (0, 3, 6, 9, 11)}
    ok = -2 <= d[11] <= 1 and -8 <= d[9] <= -1.5 and -15 <= d[6] <= -5 and d[3] <= -25
    out.append(("D3", ok, ", ".join(f"L{L} {v:+.2f}" for L in (3, 6, 9, 11) for v in [d[L]]) + " pp vs reference"))
    # The low-confidence sub-claim of D3 is scored separately so it cannot hide inside D3.
    out.append(("D3-low", sq[0] < 30, f"L0 square first-order top-1 {sq[0]:.2f}% (predicted < 30%)"))
    out.append(("D4", all(t(L, "disconnected", "first") <= sq[L] for L in range(10)), "disconnected <= square for L<=9"))
    worst_sq = max(abs(t(L, "square", "fourier") - sq[L]) for L in range(6, 12))
    worst_di = max(abs(t(L, "disconnected", "fourier") - t(L, "disconnected", "first")) for L in range(6, 12))
    out.append(("D5", worst_sq <= 1.0 and worst_di <= 1.5, f"max abs(Fourier - first) L>=6: square {worst_sq:.2f}, disc {worst_di:.2f}"))
    g = {L: t(L, "square", "size_bias") - sq[L] for L in range(12)}
    ok = all(g[L] <= -2 for L in range(7)) and -1 <= g[11] <= 3
    out.append(("D6", ok, f"max gamma-first for L<=6 {max(g[L] for L in range(7)):+.2f}; L11 {g[11]:+.2f}"))
    return out


def prereg_report() -> str | None:
    """Markdown scoring table, or None when no cluster outputs exist yet."""
    rows = []
    files = latency_files()
    main = [f for f in files]
    if main:
        df = load_latency(main[0])
        rows += score_latency(df)
        freqs = main[0].parents[1] / "benchmark_freqs_cpu" / "latency_summary.csv"
        if freqs.exists():
            rows.append(score_freqs(df, pd.read_csv(freqs)))
    if RERUN.exists():
        rows.append(score_rerun(pd.read_csv(RERUN), pd.read_csv(RERUN_3_11)))
    if SWEEP.exists():
        rows += score_sweep(pd.read_csv(SWEEP))
    if not rows:
        return None
    lines = ["| ID | outcome | observed |", "|---|---|---|"]
    lines += [f"| {i} | {'n/a' if ok is None else ('confirmed' if bool(ok) else 'refuted')} | {obs} |"
              for i, ok, obs in rows]
    return "\n".join(lines) + "\n"
