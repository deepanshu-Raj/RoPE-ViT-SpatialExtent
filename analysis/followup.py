"""Post-hoc follow-up experiments (PREREG-2026-12-01): loading, numbers, scoring, figures.

Written and committed BEFORE the follow-up results exist; the scoring rules below are the
pre-registered ones. All inputs are optional; nothing here touches test-split files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.stats import DrawStream, mean_ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
KL = RESULTS / "followup_clipped_kl_imagenetv2_offset7000_n200_seed42.csv"
CLIP = RESULTS / "followup_clip_imagenetv2_offset5200_n1800_layers3-6-9-11_seed42.csv"
BUDGET = RESULTS / "followup_budget_imagenetv2_offset5200_n1800_layers0-3-6-9-11_seed42.csv"
SHAPES = ("square", "horizontal", "vertical", "disconnected")
KL_METHODS = ("a0", "a025", "a1", "clip", "g1")
BUDGETS = (9, 18, 27, 36, 49)


def latency_file(results: Path = RESULTS) -> Path | None:
    files = sorted(results.glob("jobs/job*/budget_latency/latency_summary.csv"))
    return files[0] if files else None


def available() -> dict:
    return {"clip_kl": KL.exists(), "clip_eval": CLIP.exists(), "budget_eval": BUDGET.exists(),
            "budget_latency": latency_file() is not None}


def kl_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-image mean KL (over layers and heads) per shape and method."""
    cols = [f"kl_{m}" for m in KL_METHODS]
    return df.groupby(["shape", "image_index"])[cols].mean()


def accuracy(df: pd.DataFrame, by: str = "partition"):
    ref = df.groupby("image_index")["reference_correct"].first().sort_index()
    acc = {k: g.set_index("image_index")["correct"].sort_index().to_numpy(float)
           for k, g in df.groupby(["merge_layer", by, "method"])}
    return ref, acc


def latency_speedups(path: Path, batch: int) -> dict:
    df = pd.read_csv(path)
    ok = df[(df["status"] == "ok") & (df["batch_size"] == batch)]
    return {row.variant: row.speedup_vs_baseline for row in ok.itertuples()}


# ----------------------------------------------------------------------------- numbers
def add_numbers(N) -> dict:
    found = available()
    if found["clip_kl"]:
        img = kl_table(pd.read_csv(KL))
        draws = DrawStream(img.loc["square"].shape[0]).next()
        for s in (*SHAPES, "eq"):
            d = img.groupby(level="image_index").mean() if s == "eq" else img.loc[s]
            for m in KL_METHODS:
                N.add(f"fu/kl/{m}/{s}", float(d[f"kl_{m}"].mean()), "{:.5f}", "dev 7000-7199 (n=200), post-hoc",
                      KL.name, f"mean KL, estimator {m}")
            for other in ("a025", "a0", "g1"):
                mm, lo, hi = mean_ci((d[f"kl_{other}"] - d["kl_clip"]).to_numpy(), draws)
                N.add(f"fu/kl/gain/clip-vs-{other}/{s}", mm, "{:+.5f}", "dev 7000-7199 (n=200), post-hoc", KL.name,
                      f"paired KL({other}) - KL(clip); positive = clip better", ci=(lo, hi))
    if found["clip_eval"]:
        ref, acc = accuracy(pd.read_csv(CLIP))
        n = len(ref)
        draws = DrawStream(n).next()
        N.add("fu/clip/top1/ref", 100 * ref.mean(), "{:.2f}", "dev 5200-6999 (n=1800), post-hoc", CLIP.name,
              "uncompressed top-1 (%)")
        for (L, part, m), v in acc.items():
            N.add(f"fu/clip/top1/l{L}/{part}/{m.replace('_', '')}", 100 * v.mean(), "{:.2f}",
                  "dev 5200-6999 (n=1800), post-hoc", CLIP.name, "merged top-1 (%)")
            if m != "first":
                mm, lo, hi = mean_ci(100 * (v - acc[(L, part, "first")]), draws)
                N.add(f"fu/clip/dtop1/l{L}/{part}/{m.replace('_', '')}-first", mm, "{:+.2f}",
                      "dev 5200-6999 (n=1800), post-hoc", CLIP.name, "paired top-1 difference vs first-order (pp)",
                      ci=(lo, hi))
    if found["budget_eval"]:
        ref, acc = accuracy(pd.read_csv(BUDGET))
        N.add("fu/budget/top1/ref", 100 * ref.mean(), "{:.2f}", "dev 5200-6999 (n=1800), post-hoc", BUDGET.name,
              "uncompressed top-1 (%)")
        for (L, part, m), v in acc.items():
            N.add(f"fu/budget/top1/l{L}/{part}", 100 * v.mean(), "{:.2f}", "dev 5200-6999 (n=1800), post-hoc",
                  BUDGET.name, "first-order merged top-1 (%)")
        # Post-hoc frontier comparison at matched batch-128 speed-up (~1.17x): 18 regions after layer 6
        # versus the original design point, 36 regions after layer 9 (descriptive; not pre-registered).
        a, b = acc[(6, "budget18", "first")], acc[(9, "budget36", "first")]
        mm, lo, hi = mean_ci(100 * (a - b), DrawStream(len(a)).next())
        N.add("fu/budget/dtop1/m18l6-vs-m36l9", mm, "{:+.2f}", "dev 5200-6999 (n=1800), post-hoc", BUDGET.name,
              "paired top-1: 18 regions after L6 minus 36 regions after L9 (pp)", ci=(lo, hi))
    path = latency_file()
    if path is not None:
        for b in (1, 32, 128):
            for variant, s in latency_speedups(path, b).items():
                N.add(f"fu/lat/speedup/{variant.replace('_', '')}/b{b}", float(s), "{:.2f}",
                      "synthetic inputs, post-hoc", path.relative_to(ROOT).as_posix(), "median speed-up vs unmerged")
    return found


# ----------------------------------------------------------------------------- scoring
def score_kl(df: pd.DataFrame):
    img = kl_table(df)
    mean = {s: img.loc[s].mean() for s in SHAPES}
    eq = img.groupby(level="image_index").mean().mean()
    out = []
    out.append(("C1", all(mean[s]["kl_clip"] < mean[s]["kl_a1"] for s in SHAPES),
                "clip < alpha=1 on " + ", ".join(f"{s} {mean[s]['kl_clip']:.4f}/{mean[s]['kl_a1']:.4f}" for s in SHAPES)))
    out.append(("C2", all(mean[s]["kl_clip"] < mean[s]["kl_a0"] for s in SHAPES),
                "clip < first-order on " + ", ".join(f"{s} {mean[s]['kl_clip']:.4f}/{mean[s]['kl_a0']:.4f}" for s in SHAPES)))
    out.append(("C3", eq["kl_clip"] <= 1.15 * eq["kl_a025"],
                f"equal-weight clip {eq['kl_clip']:.5f} vs 1.15 x alpha=0.25 {1.15 * eq['kl_a025']:.5f}"))
    out.append(("C4", mean["disconnected"]["kl_clip"] < mean["disconnected"]["kl_a025"],
                f"disconnected clip {mean['disconnected']['kl_clip']:.5f} vs alpha=0.25 {mean['disconnected']['kl_a025']:.5f}"))
    out.append(("C5", mean["square"]["kl_g1"] < mean["square"]["kl_clip"],
                f"square gamma=1 {mean['square']['kl_g1']:.5f} vs clip {mean['square']['kl_clip']:.5f}"))
    return out


def score_clip_eval(df: pd.DataFrame):
    ref, acc = accuracy(df)
    d = {k: 100 * (acc[k].mean() - acc[(k[0], k[1], "first")].mean()) for k in acc if k[2] == "clip"}
    late = [abs(v) for (L, _, _), v in d.items() if L >= 6]
    early = [v for (L, _, _), v in d.items() if L == 3]
    return [("C6", max(late) <= 1.0, f"max abs(clip - first) for L>=6: {max(late):.2f} pp"),
            ("C7", all(abs(v) <= 2.0 for v in early), "L3 clip - first: " + ", ".join(f"{v:+.2f}" for v in early)),
            ("C8", 63 <= 100 * ref.mean() <= 73, f"reference {100 * ref.mean():.2f}%")]


def score_budget(df: pd.DataFrame, clip_df: pd.DataFrame | None, lat_path: Path | None):
    ref, acc = accuracy(df)
    top = {(L, int(p.replace("budget", ""))): 100 * v.mean() for (L, p, _), v in acc.items()}
    layers = sorted({L for L, _ in top})
    mono = all(top[(L, a)] - top[(L, b)] >= -1.0 for L in layers for a, b in zip(BUDGETS, BUDGETS[1:]))
    out = [("B1", mono, "top-1 non-increasing in m at each L (1 pp tolerance)")]
    r = 100 * ref.mean()
    out.append(("B2", (r - top[(9, 9)] <= 1.5) and (r - top[(9, 49)] >= 5.0),
                f"L9: m=9 costs {r - top[(9, 9)]:.2f} pp, m=49 costs {r - top[(9, 49)]:.2f} pp"))
    if clip_df is not None:
        _, cacc = accuracy(clip_df)
        sq = 100 * cacc[(9, "square", "first")].mean()
        out.append(("B3", abs(top[(9, 36)] - sq) <= 2.0, f"L9 budget36 {top[(9, 36)]:.2f}% vs square-36 {sq:.2f}%"))
    if lat_path is not None:
        s128, s1 = latency_speedups(lat_path, 128), latency_speedups(lat_path, 1)
        mono_s = all(s128[f"budget{b}_L{L}"] >= s128[f"budget{a}_L{L}"] - 0.03
                     for L in (0, 3, 6, 9) for a, b in zip(BUDGETS, BUDGETS[1:]))
        out.append(("B4", mono_s, "batch-128 speed-up non-decreasing in m for L<=9 (0.03 tolerance)"))
        out.append(("B5", s128["budget49_L0"] >= 3.0, f"budget49 L0 at batch 128: {s128['budget49_L0']:.2f}x"))
        out.append(("B6", max(v for k, v in s1.items() if k != "baseline") <= 1.10,
                    f"max batch-1 speed-up {max(v for k, v in s1.items() if k != 'baseline'):.2f}x"))
    return out


def report() -> str | None:
    rows = []
    if KL.exists():
        rows += score_kl(pd.read_csv(KL))
    clip_df = pd.read_csv(CLIP) if CLIP.exists() else None
    if clip_df is not None:
        rows += score_clip_eval(clip_df)
    if BUDGET.exists():
        rows += score_budget(pd.read_csv(BUDGET), clip_df, latency_file())
    if not rows:
        return None
    lines = ["| ID | outcome | observed |", "|---|---|---|"]
    lines += [f"| {i} | {'confirmed' if bool(ok) else 'refuted'} | {obs} |" for i, ok, obs in rows]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- figures
def figures(p, N, style_module):
    """s13: clipped correction KL; s14: accuracy vs measured speed across token budgets."""
    fm = style_module
    plt = fm.plt
    if KL.exists() and CLIP.exists():
        img = kl_table(pd.read_csv(KL))
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(p["width"], p["width"] * 0.33 * p["aspect"]),
                                     gridspec_kw={"wspace": 0.45, "width_ratios": [1.1, 1]})
        enc = {"a0": fm.METHOD["first"], "a025": fm.METHOD["fourier"], "a1": fm.METHOD["alpha1"],
               "g1": fm.METHOD["size_bias"],
               "clip": dict(color="#CC79A7", marker="P", label="Bound-clipped (no tuning)")}
        offs = dict(zip(("a0", "a025", "clip", "g1", "a1"), (-0.28, -0.14, 0.0, 0.14, 0.28)))
        for m, off in offs.items():
            xs = [img.loc[s][f"kl_{m}"].mean() for s in SHAPES]
            ax.plot(xs, np.arange(4) + off, ls="none", color=enc[m]["color"], marker=enc[m]["marker"],
                    label=enc[m]["label"], ms=p["marker"] * (1.3 if m == "clip" else 1.0))
        ax.set_yticks(range(4), list(SHAPES))
        ax.invert_yaxis()
        ax.set_xlabel("Mean attention KL (nats)")
        ax.set_title("(a) Attention error", loc="left")
        fm.badge(ax, "dev", p, "DEV 7000-7199 (n=200)")
        # (b) paired top-1 change vs first-order, square regions, by merge layer
        _, acc = accuracy(pd.read_csv(CLIP))
        n = len(next(iter(acc.values())))
        draws = DrawStream(n).next()
        layers = (3, 6, 9, 11)
        for m, key, off in (("a025", "fourier", -0.15), ("clip", "clip", 0.0), ("g1", "size_bias", 0.15)):
            for j, L in enumerate(layers):
                mm, lo, hi = mean_ci(100 * (acc[(L, "square", key)] - acc[(L, "square", "first")]), draws)
                bx.errorbar(mm, j + off, xerr=[[mm - lo], [hi - mm]], ls="none", color=enc[m]["color"],
                            marker=enc[m]["marker"], ms=p["marker"], elinewidth=p["line"])
        bx.axvline(0, color=fm.MUTED, lw=0.8)
        bx.set_yticks(range(len(layers)), [f"L{L}" for L in layers])
        bx.invert_yaxis()
        bx.set_xlabel("Top-1 change vs first-order (pp, 95% CI)")
        bx.set_title("(b) Accuracy, square regions", loc="left")
        fm.badge(bx, "dev", p, "DEV 5200-6999 (n=1800)")
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.2),
                   handletextpad=0.2, columnspacing=1.0)
        fm.save(fig, "s13_clip_kl", p)
    path = latency_file()
    if BUDGET.exists() and path is not None:
        ref, acc = accuracy(pd.read_csv(BUDGET))
        s128 = latency_speedups(path, 128)
        fig, ax = plt.subplots(figsize=(p["width"] * 0.62, p["width"] * 0.36 * p["aspect"]))
        grays = ["#c4c4c4", "#a3a3a3", "#7a7a7a", "#525252", "#262626"]
        for color, m in zip(grays, BUDGETS):
            pts = sorted((s128[f"budget{m}_L{L}"], 100 * acc[(L, f"budget{m}", "first")].mean(), L)
                         for L in (0, 3, 6, 9, 11))
            ax.plot([x for x, _, _ in pts], [y for _, y, _ in pts], color=color, marker="o",
                    label=f"m={m} ({197 - 3 * m} tokens)")
        ax.plot(1.0, 100 * ref.mean(), marker="*", color=fm.INK, ms=p["marker"] * 2, ls="none", label="unmerged")
        ax.set_xlabel("Measured speed-up at batch 128 (median)")
        ax.set_ylabel("Top-1 (%)")
        ax.legend(loc="upper right", handletextpad=0.3, title="merged 2x2 regions", title_fontsize=p["tick"])
        for x, y, L in pts:  # label merge layers on the most aggressive budget's curve
            ax.annotate(f"L{L}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=p["tick"],
                        color=fm.MUTED)
        fm.badge(ax, "dev", p, "DEV 5200-6999 (n=1800) top-1; GPU latency; post-hoc")
        fm.save(fig, "s14_budget_pareto", p)
