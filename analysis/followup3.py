"""Third follow-up (PREREG-2026-12-02): loading, numbers, scoring and figures.

Written and committed BEFORE the job's results exist; the scoring rules below are the
pre-registered ones. All inputs are optional.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.stats import DrawStream, mean_ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CONFIRM = RESULTS / "followup3_adaptive_small_imagenetv2_offset7200_n800_seed42.csv"
ADAPT_DEV = RESULTS / "followup3_adaptive_small_imagenetv2_offset5200_n1800_seed42.csv"
SMALL_CLIP = RESULTS / "followup_clip_imagenetv2_offset5200_n1800_layers3-6-9-11_seed42.csv"
SMALL_BUDGET = RESULTS / "followup_budget_imagenetv2_offset5200_n1800_layers0-3-6-9-11_seed42.csv"
SMALL_KL = RESULTS / "followup_clipped_kl_imagenetv2_offset7000_n200_seed42.csv"
SHAPES = ("square", "horizontal", "vertical", "disconnected")
R_VALUES = (27, 54, 81)
LAYERS = {"small": (3, 6, 9, 11), "base": (3, 6, 9, 11), "large": (6, 12, 18, 22)}
MID = {"small": 6, "base": 6, "large": 12}       # "middle" merge layer per model
LATE = {"small": 9, "base": 9, "large": 18}      # three-quarter depth


def clip_file(model):
    return SMALL_CLIP if model == "small" else RESULTS / f"followup3_clip_{model}_imagenetv2_offset5200_n1800_seed42.csv"


def budget_file(model):
    return SMALL_BUDGET if model == "small" else RESULTS / f"followup3_budget_{model}_imagenetv2_offset5200_n1800_seed42.csv"


def kl_file(model):
    return SMALL_KL if model == "small" else RESULTS / f"followup3_kl_{model}_imagenetv2_offset7000_n200_seed42.csv"


def latency_file(name):
    files = sorted(RESULTS.glob(f"jobs/job*/{name}/latency_summary.csv"))
    return files[0] if files else None


def accuracy(df):
    ref = df.groupby("image_index")["reference_correct"].first().sort_index()
    acc = {k: g.set_index("image_index")["correct"].sort_index().to_numpy(float)
           for k, g in df.groupby(["merge_layer", "partition", "method"])}
    return ref.to_numpy(float), acc


def speedups(path, batch):
    if path is None:
        return {}
    df = pd.read_csv(path)
    ok = df[(df["status"] == "ok") & (df["batch_size"] == batch)]
    return {r.variant: r.speedup_vs_baseline for r in ok.itertuples()}


def baseline_ms(path, batch):
    df = pd.read_csv(path)
    row = df[(df["variant"] == "baseline") & (df["batch_size"] == batch) & (df["status"] == "ok")]
    return float(row["wall_ms_median"].iloc[0])


def paired(a, b, n):
    return mean_ci(100 * (a - b), DrawStream(n).next())


# ----------------------------------------------------------------------------- numbers
def add_numbers(N) -> dict:
    found = {"confirm": CONFIRM.exists(), "adaptive_dev": ADAPT_DEV.exists()}
    for name, path, split in (("confirm", CONFIRM, "reserve dev 7200-7999 (n=800), confirmatory"),
                              ("adaptdev", ADAPT_DEV, "dev 5200-6999 (n=1800), post-hoc")):
        if not path.exists():
            continue
        ref, acc = accuracy(pd.read_csv(path))
        n = len(ref)
        N.add(f"fu3/{name}/top1/ref", 100 * ref.mean(), "{:.2f}", split, path.name, "uncompressed top-1 (%)")
        for (L, part, _), v in acc.items():
            N.add(f"fu3/{name}/top1/l{L}/{part}", 100 * v.mean(), "{:.2f}", split, path.name, "merged top-1 (%)")
        for key, (a, b) in {"m18l6-vs-m36l9": ((6, "fixed18"), (9, "fixed36")),
                            "adaptive54-vs-fixed18-l6": ((6, "adaptive54"), (6, "fixed18")),
                            "adaptive54-vs-random54-l6": ((6, "adaptive54"), (6, "random54"))}.items():
            mm, lo, hi = paired(acc[(*a, "first")], acc[(*b, "first")], n)
            N.add(f"fu3/{name}/d/{key}", mm, "{:+.2f}", split, path.name, f"paired top-1 difference {key} (pp)",
                  ci=(lo, hi))
        if name == "adaptdev":
            for L in (3, 6, 9):
                for r in R_VALUES:
                    for other in ("fixed", "random"):
                        o = f"{other}{r // 3}" if other == "fixed" else f"{other}{r}"
                        mm, lo, hi = paired(acc[(L, f"adaptive{r}", "first")], acc[(L, o, "first")], n)
                        N.add(f"fu3/adaptdev/d/adaptive{r}-vs-{other}/l{L}", mm, "{:+.2f}", split, path.name,
                              f"paired top-1: adaptive r={r} minus {o} at L{L} (pp)", ci=(lo, hi))
    for model in ("base", "large"):
        c, b, k = clip_file(model), budget_file(model), kl_file(model)
        found[f"{model}_clip"], found[f"{model}_budget"], found[f"{model}_kl"] = c.exists(), b.exists(), k.exists()
        if c.exists():
            ref, acc = accuracy(pd.read_csv(c))
            N.add(f"fu3/{model}/top1/ref", 100 * ref.mean(), "{:.2f}", "dev 5200-6999 (n=1800)", c.name, "uncompressed top-1")
            for (L, part, m), v in acc.items():
                N.add(f"fu3/{model}/top1/l{L}/{part}/{m.replace('_', '')}", 100 * v.mean(), "{:.2f}",
                      "dev 5200-6999 (n=1800)", c.name, "merged top-1 (%)")
        if b.exists():
            _, acc = accuracy(pd.read_csv(b))
            for (L, part, m), v in acc.items():
                N.add(f"fu3/{model}/budget/l{L}/{part}", 100 * v.mean(), "{:.2f}", "dev 5200-6999 (n=1800)", b.name,
                      "first-order merged top-1 (%)")
        if k.exists():
            img = pd.read_csv(k).groupby(["shape", "image_index"])[[f"kl_{m}" for m in ("a0", "a025", "a1", "clip", "g1")]].mean()
            eq = img.groupby(level="image_index").mean().mean()
            for m in ("a0", "a025", "a1", "clip", "g1"):
                N.add(f"fu3/{model}/kl/{m}/eq", float(eq[f"kl_{m}"]), "{:.5f}", "dev 7000-7199 (n=200)", k.name,
                      f"equal-weight KL, estimator {m}")
    # Cost of merging 36 squares at three-quarter depth, per model (S5 quantity).
    for model in ("small", "base", "large"):
        c, b = clip_file(model), budget_file(model)
        if c.exists() and b.exists():
            ref = 100 * accuracy(pd.read_csv(c))[0].mean()
            _, acc = accuracy(pd.read_csv(b))
            N.add(f"fu3/{model}drop", ref - 100 * acc[(LATE[model], "budget36", "first")].mean(), "{:.2f}",
                  "dev 5200-6999 (n=1800)", b.name, f"top-1 cost of 36 merged squares at layer {LATE[model]} (pp)")
    for name in ("lat_small_bf16", "lat_base_fp32", "lat_base_bf16", "lat_large_fp32", "lat_large_bf16"):
        path = latency_file(name)
        found[name] = path is not None
        for batch in (1, 32, 128):
            for variant, s in speedups(path, batch).items():
                N.add(f"fu3/{name.replace('_', '')}/speedup/{variant.replace('_', '')}/b{batch}", float(s), "{:.2f}",
                      "synthetic inputs", path.relative_to(ROOT).as_posix(), "median speed-up vs unmerged")
        if path is not None:
            N.add(f"fu3/{name.replace('_', '')}/basems/b128", baseline_ms(path, 128), "{:.1f}", "synthetic inputs",
                  path.relative_to(ROOT).as_posix(), "unmerged median latency at batch 128 (ms)")
    return found


# ----------------------------------------------------------------------------- scoring
def score_confirm(df):
    ref, acc = accuracy(df)
    n = len(ref)
    out = []
    for key, (a, b) in (("K1", ((6, "fixed18"), (9, "fixed36"))), ("K2", ((6, "adaptive54"), (6, "fixed18"))),
                        ("K3", ((6, "adaptive54"), (6, "random54")))):
        diff = 100 * (acc[(*a, "first")] - acc[(*b, "first")])
        mm, lo, hi = mean_ci(diff, DrawStream(n).next())
        # Bonferroni over the three confirmatory contrasts: 98.33% interval (reported, not the criterion)
        boot = diff[DrawStream(n).next()].mean(axis=1)
        blo, bhi = np.quantile(boot, [0.05 / 6, 1 - 0.05 / 6])
        out.append((key, lo > 0, f"{a[1]}@L{a[0]} - {b[1]}@L{b[0]} = {mm:+.2f} [{lo:+.2f}, {hi:+.2f}] pp; "
                                 f"Bonferroni 98.3% [{blo:+.2f}, {bhi:+.2f}] (n={n})"))
    return out


def score_adaptive_dev(df):
    ref, acc = accuracy(df)
    d_rand = {(L, r): 100 * (acc[(L, f"adaptive{r}", "first")].mean() - acc[(L, f"random{r}", "first")].mean())
              for L in (3, 6, 9) for r in R_VALUES}
    d_fix = {(L, r): 100 * (acc[(L, f"adaptive{r}", "first")].mean() - acc[(L, f"fixed{r // 3}", "first")].mean())
             for L in (3, 6, 9) for r in R_VALUES}
    return [("A1", all(v > 0 for v in d_rand.values()), "adaptive - random: " + ", ".join(f"L{L}r{r} {v:+.2f}" for (L, r), v in d_rand.items())),
            ("A2", all(v >= -0.5 for v in d_fix.values()), "adaptive - fixed: " + ", ".join(f"L{L}r{r} {v:+.2f}" for (L, r), v in d_fix.items())),
            ("A3", d_fix[(6, 81)] > d_fix[(6, 27)], f"L6 adaptive-fixed r81 {d_fix[(6, 81)]:+.2f} vs r27 {d_fix[(6, 27)]:+.2f}")]


def score_scale():
    out = []
    refs = {}
    for model in ("small", "base", "large"):
        c = clip_file(model)
        if c.exists():
            refs[model] = 100 * accuracy(pd.read_csv(c))[0].mean()
    if {"small", "base", "large"} <= set(refs):
        out.append(("S1", refs["small"] < refs["base"] < refs["large"],
                    "reference top-1 " + ", ".join(f"{m} {v:.2f}" for m, v in refs.items())))
    for model in ("base", "large"):
        k = kl_file(model)
        if k.exists():
            img = pd.read_csv(k).groupby(["shape", "image_index"])[["kl_a0", "kl_a025", "kl_a1", "kl_g1"]].mean()
            eq = img.groupby(level="image_index").mean().mean()
            sq = img.loc["square"].mean()
            out.append((f"S2-{model}", eq["kl_a025"] < eq["kl_a0"] and eq["kl_a1"] > eq["kl_a025"],
                        f"eq KL a0 {eq['kl_a0']:.4f}, a025 {eq['kl_a025']:.4f}, a1 {eq['kl_a1']:.4f}"))
            out.append((f"S3-{model}", sq["kl_g1"] < sq["kl_a0"], f"square KL g1 {sq['kl_g1']:.4f} vs a0 {sq['kl_a0']:.4f}"))
        c = clip_file(model)
        if c.exists():
            _, acc = accuracy(pd.read_csv(c))
            worst = max(abs(100 * (acc[(L, s, "fourier")].mean() - acc[(L, s, "first")].mean()))
                        for L in LAYERS[model] if L >= MID[model] for s in ("square", "disconnected"))
            out.append((f"S4-{model}", worst <= 1.0, f"max abs(Fourier - first) at L>={MID[model]}: {worst:.2f} pp"))
    drops = {}
    for model in ("small", "base", "large"):
        b = budget_file(model)
        if b.exists() and model in refs:
            _, acc = accuracy(pd.read_csv(b))
            drops[model] = refs[model] - 100 * acc[(LATE[model], "budget36", "first")].mean()
    if {"small", "base", "large"} <= set(drops):
        out.append(("S5", drops["large"] < drops["base"] < drops["small"],
                    "budget-36 drop at 3/4 depth: " + ", ".join(f"{m} {v:.2f} pp" for m, v in drops.items())))
    return out


def score_latency():
    out = []
    small_fp32 = sorted(RESULTS.glob("jobs/job*/benchmark/latency_summary.csv"))
    sb = latency_file("lat_small_bf16")
    if sb is not None and small_fp32:
        out.append(("T1", baseline_ms(sb, 128) < baseline_ms(small_fp32[0], 128),
                    f"small baseline batch 128: bf16 {baseline_ms(sb, 128):.1f} ms vs fp32 {baseline_ms(small_fp32[0], 128):.1f} ms"))
        s_bf16 = speedups(sb, 128).get("budget36_L9")
        s_fp32 = speedups(latency_file("budget_latency"), 128).get("budget36_L9") if latency_file("budget_latency") else None
        if s_bf16 and s_fp32:
            out.append(("T2", abs(s_bf16 / s_fp32 - 1) <= 0.10, f"budget36 L9 speed-up bf16 {s_bf16:.2f}x vs fp32 {s_fp32:.2f}x"))
    for model in ("base", "large"):
        p = latency_file(f"lat_{model}_fp32")
        if p is not None:
            s = speedups(p, 128)
            out.append((f"T3-{model}", s[f"budget36_L{LATE[model]}"] >= 1.10 and s["budget49_L0"] >= 3.0,
                        f"batch 128: budget36 L{LATE[model]} {s[f'budget36_L{LATE[model]}']:.2f}x, budget49 L0 {s['budget49_L0']:.2f}x"))
    p = latency_file("lat_base_fp32")
    if p is not None:
        s1 = speedups(p, 1)
        best = max(v for k, v in s1.items() if k != "baseline")
        out.append(("T4", best <= 1.15, f"base batch-1 best speed-up {best:.2f}x"))
    return out


def report() -> str | None:
    rows = []
    if CONFIRM.exists():
        rows += score_confirm(pd.read_csv(CONFIRM))
    if ADAPT_DEV.exists():
        rows += score_adaptive_dev(pd.read_csv(ADAPT_DEV))
    rows += score_scale()
    rows += score_latency()
    if not rows:
        return None
    lines = ["| ID | outcome | observed |", "|---|---|---|"]
    lines += [f"| {i} | {'confirmed' if bool(ok) else 'refuted'} | {obs} |" for i, ok, obs in rows]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- figures
def figures(p, N, fm):
    plt = fm.plt
    if ADAPT_DEV.exists():
        ref, acc = accuracy(pd.read_csv(ADAPT_DEV))
        n = len(ref)
        fig, axes = plt.subplots(1, 3, figsize=(p["width"], p["width"] * 0.3 * p["aspect"]), sharey=True)
        for ax, L in zip(axes, (3, 6, 9)):
            for kind, color, marker, label in (("fixed", "#3B3B3B", "s", "Fixed 2x2 squares"),
                                               ("adaptive", "#0072B2", "o", "Adaptive (ToMe-style)"),
                                               ("random", "#D55E00", "^", "Random matching")):
                ys = [100 * acc[(L, f"fixed{r // 3}" if kind == "fixed" else f"{kind}{r}", "first")].mean()
                      for r in R_VALUES]
                ax.plot([197 - r for r in R_VALUES], ys, color=color, marker=marker, label=label)
            ax.axhline(100 * ref.mean(), color=fm.INK, lw=0.8)
            ax.set_title(f"Merge after layer {L}", loc="left")
            ax.set_xlabel("Tokens after merging")
            ax.invert_xaxis()
        axes[0].set_ylabel("Top-1 (%)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.22))
        fm.badge(axes[-1], "dev", p, "DEV 5200-6999 (n=1800), post-hoc")
        fm.save(fig, "s15_adaptive", p)
    models = [m for m in ("small", "base", "large") if budget_file(m).exists()]
    lat = {"small": latency_file("budget_latency"), "base": latency_file("lat_base_fp32"),
           "large": latency_file("lat_large_fp32")}
    if len(models) >= 2 and all(lat[m] is not None for m in models):
        fig, axes = plt.subplots(1, len(models), figsize=(p["width"], p["width"] * 0.3 * p["aspect"]), sharey=False)
        grays = ["#c4c4c4", "#a3a3a3", "#7a7a7a", "#525252", "#262626"]
        for ax, model in zip(np.atleast_1d(axes), models):
            ref, acc = accuracy(pd.read_csv(budget_file(model)))
            s128 = speedups(lat[model], 128)
            for color, m in zip(grays, (9, 18, 27, 36, 49)):
                pts = sorted((s128[f"budget{m}_L{L}"], 100 * acc[(L, f"budget{m}", "first")].mean())
                             for L in (0, *LAYERS[model]))
                ax.plot([x for x, _ in pts], [y for _, y in pts], color=color, marker="o", ms=p["marker"] * 0.7,
                        label=f"m={m}")
            ax.plot(1.0, 100 * ref.mean(), marker="*", color=fm.INK, ms=p["marker"] * 1.8, ls="none")
            ax.set_title(f"ViT-{model[0].upper()}", loc="left")
            ax.set_xlabel("Speed-up, batch 128")
        np.atleast_1d(axes)[0].set_ylabel("Top-1 (%)")
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, [f"{lab} merged 2x2 regions" if i == 0 else lab for i, lab in enumerate(labels)],
                   loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.27))
        fm.badge(np.atleast_1d(axes)[-1], "dev", p, "DEV 5200-6999; GPU fp32; post-hoc")
        fm.save(fig, "s16_scale_budget", p)
