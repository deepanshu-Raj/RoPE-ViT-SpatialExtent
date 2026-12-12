"""Generate research figures from experimental results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from analysis import cluster, geometry, numbers  # noqa: E402
from analysis.stats import DrawStream, mean_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e4"
METHOD = {
    "first": dict(color="#3B3B3B", marker="o", label="First-order"),
    "fourier": dict(color="#0072B2", marker="D", label=r"Fourier $\alpha$=0.25"),
    "alpha1": dict(color="#D55E00", marker="^", label=r"Unscaled $\alpha$=1"),
    "size_bias": dict(color="#009E73", marker="s", label=r"Size-only $\gamma$=1"),
}
SHAPE_GRAYS = {"square": "#a3a3a3", "horizontal": "#7a7a7a", "vertical": "#525252", "disconnected": "#262626"}
SHAPE_MARK = {"square": "o", "horizontal": "s", "vertical": "^", "disconnected": "D"}
PRESETS = {
    "paper": dict(aspect=1.0, width=6.5, font=8, tick=7, line=1.2, marker=4.5, min_font=6.5, dir=FIG, dpi=300),
    "display": dict(aspect=1.5, width=14.0, font=22, tick=19, line=2.6, marker=10, min_font=17.5, dir=FIG / "display", dpi=150),
}
BADGE = {"explore": "EXPLORATORY 0-2399", "dev": "DEV 2400-7999", "test": "TEST 8000-9999 (n=2000)"}


def style(p):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": p["font"], "axes.titlesize": p["font"],
        "axes.labelsize": p["font"], "xtick.labelsize": p["tick"], "ytick.labelsize": p["tick"],
        "legend.fontsize": p["tick"], "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": p["line"], "lines.markersize": p["marker"], "pdf.fonttype": 42,
        "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight",
    })


def badge(ax, which, p, text=None):
    """Split badge above all panel titles, right-aligned to the panel it describes.

    Several panels of one figure may carry different badges (e.g. TEST and DEV); aligning
    each to its own panel's right edge keeps them apart.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = max(a.get_tightbbox(renderer).y1 for a in fig.axes) / fig.bbox.height
    right = ax.get_position().x1
    fig.text(right, top + 0.01, text or BADGE[which], ha="right", va="bottom",
             fontsize=p["tick"] * 0.95, color=MUTED)


def save(fig, name, p):
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_visible():
            assert t.get_fontsize() >= p["min_font"] - 1e-6, f"{name}: text '{t.get_text()[:30]}' too small"
    p["dir"].mkdir(parents=True, exist_ok=True)
    fig.savefig(p["dir"] / f"{name}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(p["dir"] / f"{name}.png", dpi=p["dpi"], metadata={"Software": None})
    plt.close(fig)



# ----------------------------------------------------------------------------- figures
def s01_partitions(p, N, grid=(1, 6), width=None, name="s01_partitions"):
    """Partition grids; grid=(2, 3) with a narrow width gives the poster-column variant."""
    m, h = geometry.matched_shapes(), geometry.h1_shapes()
    shapes = [("square", m), ("horizontal", m), ("vertical", m), ("disconnected", m),
              ("staggered_row", h), ("staggered_col", h)]
    rows, cols = grid
    w = width or p["width"]
    h = w / 5.2 * p["aspect"] ** 0.3 if rows == 1 else w / cols * rows * 1.32
    fig, axes = plt.subplots(rows, cols, figsize=(w, h))
    axes = np.atleast_1d(axes).ravel()
    tints = ListedColormap(["#d9d9d9", "#b3b3b3", "#8c8c8c", "#cfcfcf"])
    for ax, (shape, mod) in zip(axes, shapes):
        regions = mod["partition"](shape)
        grid = geometry.region_grid(regions)
        img = np.full((14, 14), np.nan)
        for rid, region in enumerate(regions):
            if len(region) == 4:
                for t in region:
                    yy, xx = divmod(t - 1, 14)
                    img[yy, xx] = rid % 4
        # vector cells (not imshow), so the grid has no pixel resolution in print
        edges = np.arange(15) - 0.5
        ax.pcolormesh(edges, edges, np.where(np.isnan(img), -1, img),
                      cmap=ListedColormap(["#ffffff", *tints.colors]), vmin=-1, vmax=3,
                      edgecolors="face", linewidth=0.3)
        # region boundaries
        for y in range(14):
            for x in range(14):
                if x < 13 and grid[y, x] != grid[y, x + 1]:
                    ax.plot([x + 0.5, x + 0.5], [y - 0.5, y + 0.5], color=INK, lw=p["line"] * 0.55)
                if y < 13 and grid[y, x] != grid[y + 1, x]:
                    ax.plot([x - 0.5, x + 0.5], [y + 0.5, y + 0.5], color=INK, lw=p["line"] * 0.55)
        ax.set_xlim(-0.5, 13.5)
        ax.set_ylim(13.5, -0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(MUTED)
        title = shape.replace("_", " ")
        ax.set_title(title + ("\n(novel, H1 test)" if shape.startswith("staggered") else "\n(matched)"),
                     fontsize=p["tick"])
    fig.tight_layout(w_pad=0.4)
    save(fig, name, p)


def s02_layer_profile(p, N):
    df = numbers.load("attention_gap_imagenetv2_offset200_n2000.csv",
                      ("image_index", "layer", "head", "kl", "cls_kl"))
    img = df.groupby(["layer", "image_index"])[["kl", "cls_kl"]].mean()
    stream = DrawStream(2000)
    fig, ax = plt.subplots(figsize=(p["width"] * 0.62, p["width"] * 0.3 * p["aspect"]))
    for col, label, color, marker in (("kl", "All queries", "#0072B2", "o"), ("cls_kl", "CLS query", "#D55E00", "^")):
        draws = stream.next()
        stats = [mean_ci(img.loc[l][col].to_numpy(), draws) for l in range(12)]
        m = np.array([s[0] for s in stats])
        ax.fill_between(range(12), [s[1] for s in stats], [s[2] for s in stats], color=color, alpha=0.18, lw=0)
        ax.plot(range(12), m, color=color, marker=marker, label=label)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean KL (nats)")
    ax.set_xticks(range(12))
    ax.legend(loc="upper left")
    badge(ax, "explore", p, "EXPLORATORY 200-2199 (n=2000), mixed 83-region partition")
    save(fig, "s02_layer_profile", p)


def s03_shapes_explore(p, N):
    fig, ax = plt.subplots(figsize=(p["width"] * 0.5, p["width"] * 0.28 * p["aspect"]))
    for i, s in enumerate(numbers.SHAPES):
        e = N.entries[f"geo/explore/kl/{s}"]
        ax.plot(e.value, i, marker=SHAPE_MARK[s], color=SHAPE_GRAYS[s], ms=p["marker"] * 1.2, ls="none")
        if s != "square":
            d = N.entries[f"geo/explore/dkl/{s}"]
            ax.text(e.value + 0.012, i, f"+{d.value:.3f} vs square", va="center", fontsize=p["tick"], color=MUTED)
    ax.set_yticks(range(4), [s for s in numbers.SHAPES])
    ax.set_xlabel("Mean first-order KL (nats), 36 four-patch regions")
    ax.set_xlim(0.1, 0.52)
    ax.invert_yaxis()
    badge(ax, "explore", p, "EXPLORATORY 2200-2399 (n=200)")
    save(fig, "s03_shapes_explore", p)


def s04_h1(p, N):
    df = numbers.load("final_geometry_generalization_imagenetv2_train3000_n200_eval8000_n2000_seed42.csv",
                      ("image_index", "shape", "true_kl", "size", "size_content", "size_content_geometry"))
    fig = plt.figure(figsize=(p["width"], p["width"] * 0.34 * p["aspect"]))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    rows = [("disconnected", "Disconnected\n(explored)"), ("staggeredrow", "Staggered row"),
            ("staggeredcol", "Staggered col"), ("novelonly", "Novel only\n(primary)")]
    for i, (k, label) in enumerate(rows):
        e = N.entries[f"h1/test/dmse/{k}"]
        ax.errorbar(e.value, i, xerr=[[e.value - e.lo], [e.hi - e.value]], fmt="o",
                    color=INK if k == "novelonly" else MUTED, ms=p["marker"], elinewidth=p["line"])
    ax.set_yticks(range(4), [r[1] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel(r"$\Delta$MSE from adding geometry" + "\n(paired 95% CI)")
    ax.set_xlim(0, 0.024)
    ax.set_title("(a) Held-out gain", loc="left")
    nov = df[df["shape"].isin(numbers.NOVEL)]
    ylim = (0, float(np.quantile(nov["true_kl"], 0.99)))
    xlim = (0, 1.1 * float(np.quantile(nov[["size_content", "size_content_geometry"]].to_numpy(), 0.999)))
    for j, (col, title) in enumerate((("size_content", "(b) Size + content"),
                                      ("size_content_geometry", "(c) + geometry"))):
        a = fig.add_subplot(gs[j + 1])
        a.hexbin(nov[col], nov["true_kl"], gridsize=(30, 40), cmap="Greys", bins="log", extent=(*xlim, *ylim),
                 mincnt=1, linewidths=0)
        a.plot(xlim, xlim, color="#0072B2", lw=p["line"] * 0.8)
        a.text(xlim[1], xlim[1], " y = x", color="#0072B2", fontsize=p["tick"], va="bottom", ha="right")
        for s, mk in (("staggered_row", "o"), ("staggered_col", "s")):
            sub = nov[nov["shape"] == s]
            a.plot(sub[col].mean(), sub["true_kl"].mean(), marker=mk, color="#D55E00", ms=p["marker"] * 1.3,
                   mec="white", ls="none", label=s.split("_")[1])
        a.set_xlim(xlim)
        a.set_ylim(ylim)
        a.set_xlabel("Predicted KL")
        a.set_ylabel("True KL" if j == 0 else "")
        a.set_title(title, loc="left")
        a.grid(False)
        if j == 0:
            a.legend(loc="upper left", handletextpad=0.2, title="staggered means", title_fontsize=p["tick"])
    badge(fig.axes[-1], "test", p)
    save(fig, "s04_h1_geometry", p)


def s05_h2(p, N):
    fig, (a, b) = plt.subplots(1, 2, figsize=(p["width"], p["width"] * 0.33 * p["aspect"]), gridspec_kw={"wspace": 0.45})
    rows = [*numbers.SHAPES, "eq"]
    labels = [*numbers.SHAPES, "equal weight"]
    offs = {"first": -0.24, "fourier": -0.08, "size_bias": 0.08, "alpha1": 0.24}
    keys = {"first": "a0", "fourier": "a025", "size_bias": "g1", "alpha1": "a1"}
    for m, off in offs.items():
        xs = [N.get(f"h2/test/kl/{keys[m]}/{r}") for r in rows]
        a.plot(xs, np.arange(5) + off, ls="none", **METHOD[m])
    a.set_yticks(range(5), labels)
    a.invert_yaxis()
    a.set_xlabel("Mean KL (nats)")
    a.set_title("(a) Attention error by method", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2),
               handletextpad=0.2, columnspacing=1.2)
    for i, r in enumerate(rows):
        for m, key, off in (("fourier", f"h2/test/gain/a025/{r}", -0.12), ("size_bias", None, 0.12)):
            if key:
                e = N.entries[key]
                b.errorbar(e.value, i + off, xerr=[[e.value - e.lo], [e.hi - e.value]], ls="none",
                           ms=p["marker"], elinewidth=p["line"], color=METHOD[m]["color"], marker=METHOD[m]["marker"])
            else:
                v = N.get(f"h2/test/kl/a0/{r}") - N.get(f"h2/test/kl/g1/{r}")
                b.plot(v, i + off, ls="none", color=METHOD[m]["color"], marker=METHOD[m]["marker"])
    b.axvline(0, color=MUTED, lw=0.8)
    b.set_yticks(range(5), labels)
    b.invert_yaxis()
    b.set_xlabel("KL reduction vs first-order (nats)")
    b.set_title("(b) Paired improvement", loc="left")
    badge(b, "test", p)
    save(fig, "s05_h2_test", p)


def s06_alpha(p, N):
    alphas = [0, 0.1, 0.25, 0.5, 1]
    keys = ["0", "01", "025", "05", "1"]
    fig, axes = plt.subplots(1, 3, figsize=(p["width"], p["width"] * 0.3 * p["aspect"]), gridspec_kw={"wspace": 0.42})
    a, b, c = axes
    for s in numbers.SHAPES:
        ys = [N.get(f"alpha/dev/kl/a{k}/{s}") for k in keys]
        a.plot(alphas, ys, color=SHAPE_GRAYS[s], marker=SHAPE_MARK[s], label=s)
        b.plot(range(12), [N.get(f"alpha/dev/dkl1/{s}/l{l}") for l in range(12)], color=SHAPE_GRAYS[s],
               marker=SHAPE_MARK[s])
        c.plot(range(12), [N.get(f"alpha/dev/spread/{s}/l{l}") for l in range(12)], color=SHAPE_GRAYS[s],
               marker=SHAPE_MARK[s])
    a.axvspan(0.22, 0.28, color="#0072B2", alpha=0.15, lw=0)
    a.text(0.3, 0.97, "selected on dev", color="#0072B2", ha="left", va="top", fontsize=p["tick"],
           transform=a.get_xaxis_transform())
    a.set_xlabel(r"Shrinkage $\alpha$")
    a.set_ylabel("Mean KL (nats)")
    a.set_title(r"(a) KL vs $\alpha$", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2),
               handletextpad=0.3, columnspacing=1.5)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_xlabel("Layer")
    b.set_ylabel(r"KL($\alpha$=1) $-$ KL($\alpha$=0)")
    b.set_title(r"(b) Where $\alpha$=1 hurts", loc="left")
    c.set_xlabel("Layer")
    c.set_ylabel("Correction spread (nats)")
    c.set_title("(c) Correction spread", loc="left")
    for ax in (b, c):
        ax.set_xticks(range(0, 12, 2))
        ax.axvspan(1.5, 4.5, color=GRID, alpha=0.7, lw=0, zorder=0)
    badge(c, "dev", p, "DEV 2600-2799 (n=200)")
    save(fig, "s06_alpha_dev", p)


def s07_layers_test(p, N):
    fig, axes = plt.subplots(1, 4, figsize=(p["width"], p["width"] * 0.27 * p["aspect"]), sharey=True)
    for ax, s in zip(axes, numbers.SHAPES):
        for m, key in (("first", "a0"), ("fourier", "a025"), ("alpha1", "a1")):
            ax.plot(range(12), [N.get(f"h2/test/layerkl/{key}/{s}/l{l}") for l in range(12)],
                    color=METHOD[m]["color"], marker=METHOD[m]["marker"], ms=p["marker"] * 0.7, label=METHOD[m]["label"])
        ax.set_title(s, loc="left")
        ax.set_xlabel("Layer")
        ax.set_xticks(range(0, 12, 3))
    axes[0].set_ylabel("Mean KL (nats)")
    axes[0].legend(loc="upper right", handletextpad=0.2)
    badge(axes[-1], "test", p, "TEST (descriptive)")
    save(fig, "s07_layers_test", p)


def s08_h3(p, N, optional):
    # The dev depth-sweep panel appears in the paper only; at poster/slide size three panels crowd.
    ncol = 3 if optional.get("depth_sweep") and p is PRESETS["paper"] else 2
    fig, axes = plt.subplots(1, ncol, figsize=(p["width"], p["width"] * 0.33 * p["aspect"]), gridspec_kw={"wspace": 0.75})
    a, b = axes[0], axes[1]
    ref = N.get("h3/test/top1/ref")
    for s, ls in (("square", "-"), ("disconnected", ":")):
        for m, key in (("first", "first"), ("size_bias", "sizebias"), ("fourier", "fourier")):
            a.plot([6, 9, 11], [N.get(f"h3/test/top1/l{l}/{s}/{key}") for l in (6, 9, 11)], ls=ls,
                   color=METHOD[m]["color"], marker=METHOD[m]["marker"],
                   label=METHOD[m]["label"] if s == "square" else None)
    a.axhline(ref, color=INK, lw=0.8)
    a.text(6, ref - 0.5, "uncompressed", fontsize=p["tick"], color=INK, va="top")
    a.set_xticks([6, 9, 11])
    a.set_xlabel("Merge after layer L")
    a.set_ylabel("Top-1 (%)")
    a.set_title("(a) Accuracy vs merge depth", loc="left")
    a.plot([], [], color=MUTED, ls="-", label="square (solid)")
    a.plot([], [], color=MUTED, ls=":", label="disconnected (dotted)")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.2),
               handletextpad=0.3, columnspacing=1.2)
    rows = [(l, s) for l in (6, 9, 11) for s in ("square", "disconnected")]
    for i, (l, s) in enumerate(rows):
        for m, key, off in (("fourier", f"h3/test/dtop1/l{l}/{s}/fourier-first", -0.13),
                            ("size_bias", f"h3/test/dtop1/l{l}/{s}/size-first", 0.13)):
            if key in N.entries:
                e = N.entries[key]
                b.errorbar(e.value, i + off, xerr=[[e.value - e.lo], [e.hi - e.value]], ls="none",
                           color=METHOD[m]["color"], marker=METHOD[m]["marker"], ms=p["marker"], elinewidth=p["line"])
    b.axvline(0, color=MUTED, lw=0.8)
    b.axvline(0.5, color="#0072B2", lw=0.9, ls="--")
    b.set_ylim(5.6, -1.1)
    b.text(0.45, -0.75, "H3 target +0.5 pp", color="#0072B2", fontsize=p["tick"], va="center", ha="right")
    b.set_yticks(range(6), [f"L{l} {s}" + (" (primary)" if (l, s) == (9, "square") else "") for l, s in rows])
    b.plot([], [], ls="none", color=METHOD["fourier"]["color"], marker="D", label="Fourier")
    b.plot([], [], ls="none", color=METHOD["size_bias"]["color"], marker="s", label=r"$\gamma$=1")
    b.legend(loc="lower left", handletextpad=0.2)
    b.set_xlabel(r"$\Delta$ top-1 vs first-order (pp, 95% CI)")
    b.set_title("(b) Paired change", loc="left")
    badge(b, "test", p)
    if ncol == 3:
        c = axes[2]
        dref = N.get("depth/dev/top1/ref")
        for s, ls in (("square", "-"), ("disconnected", ":")):
            for m, key in (("first", "first"), ("size_bias", "sizebias"), ("fourier", "fourier")):
                c.plot(range(12), [N.get(f"depth/dev/top1/l{l}/{s}/{key}") for l in range(12)], ls=ls,
                       color=METHOD[m]["color"], marker=METHOD[m]["marker"], ms=p["marker"] * 0.7)
        c.axhline(dref, color=INK, lw=0.8)
        c.set_xlabel("Merge after layer L")
        c.set_title("(c) Depth sweep", loc="left")
        badge(c, "dev", p, "DEV 4200-5199 (n=1000)")
    save(fig, "s08_h3_depth", p)


def s09_cost(p, N, optional):
    from src.ropevit import cost_model as cm

    lat = optional.get("latency")
    fig, axes = plt.subplots(1, 2 if lat else 1, figsize=(p["width"] * (1 if lat else 0.55), p["width"] * 0.33 * p["aspect"]),
                             squeeze=False)
    a = axes[0][0]
    ref = N.get("h3/test/top1/ref")
    a.plot(100, ref, marker="*", color=INK, ms=p["marker"] * 2, ls="none", label="Uncompressed")
    for m, key, cmeth in (("first", "first", "first"), ("size_bias", "sizebias", "size_bias"),
                          ("fourier", "fourier", "fourier")):
        xs = [100 * cm.model_block_macs(cmeth, l) / cm.model_block_macs("baseline") for l in (6, 9, 11)]
        ys = [N.get(f"h3/test/top1/l{l}/square/{key}") for l in (6, 9, 11)]
        a.plot(xs, ys, ls="-", color=METHOD[m]["color"], marker=METHOD[m]["marker"], label=METHOD[m]["label"])
        if m in ("first", "fourier"):
            for x, y, l in zip(xs, ys, (6, 9, 11)):
                # first-order labels go above-left (clear of the star and the size-bias curve)
                offset, ha = ((-5, 5), "right") if m == "first" else ((5, 3), "left")
                a.annotate(f"L{l}", (x, y), textcoords="offset points", xytext=offset, fontsize=p["tick"],
                           color=MUTED, ha=ha)
    a.axvline(100, color=MUTED, lw=0.8, ls=":")
    a.set_xlabel("Nominal block MACs (% of unmerged)")
    a.set_ylabel("Top-1 (%), square regions")
    a.set_title("(a) Accuracy vs nominal cost", loc="left")
    a.legend(loc="lower right", handletextpad=0.2)
    badge(a, "test", p, "TEST top-1; analytical cost")
    if lat:
        b = axes[0][1]
        df = cluster.load_latency(ROOT / optional["latency_files"][0])
        ok = df[(df["status"] == "ok") & (df["batch_size"] == 128)]
        base = ok[ok["variant"] == "baseline"]["wall_ms_median"].iloc[0]
        b.plot(100, ref, marker="*", color=INK, ms=p["marker"] * 2, ls="none")
        for m, prefix, key in (("first", "first_L", "first"), ("size_bias", "size_bias_L", "sizebias"),
                               ("fourier", "fourier_L", "fourier")):
            xs, ys = [], []
            for l in (6, 9, 11):
                row = ok[ok["variant"] == f"{prefix}{l}"]
                if len(row):
                    xs.append(100 * row["wall_ms_median"].iloc[0] / base)
                    ys.append(N.get(f"h3/test/top1/l{l}/square/{key}"))
            b.plot(xs, ys, color=METHOD[m]["color"], marker=METHOD[m]["marker"])
        b.axvline(100, color=MUTED, lw=0.8, ls=":")
        b.set_xlabel("Measured latency, batch 128 (% of unmerged)")
        b.set_title("(b) Accuracy vs measured latency", loc="left")
        badge(b, "test", p, "TEST top-1; GPU latency")
    save(fig, "s09_cost_pareto", p)


def s10_gamma(p, N):
    df = numbers.load("final_size_bias_control_imagenetv2_train3600_n200_eval8000_n2000_seed42.csv")
    tr = df[df["split"] == "train"]  # dev calibration rows only (3600-3799)
    cols = ["first_kl"] + [c for c in df.columns if c.startswith("size_bias_gamma")]
    curve = tr.groupby("shape")[cols].mean().mean(axis=0)
    gammas = np.array([0.0] + [float(c[len("size_bias_gamma"):-len("_kl")]) for c in cols[1:]])
    vals = curve.to_numpy()
    fig, ax = plt.subplots(figsize=(p["width"] * 0.5, p["width"] * 0.3 * p["aspect"]))
    ax.plot(gammas, vals, color=METHOD["size_bias"]["color"], marker="s")
    i = int(np.argmin(vals))
    ax.annotate(rf"selected $\gamma$={gammas[i]:g}", (gammas[i], vals[i]), textcoords="offset points",
                xytext=(0, -14), ha="center", fontsize=p["tick"])
    ax.set_xlabel(r"Constant region bias $\gamma$")
    ax.set_ylabel("Equal-weight mean KL")
    badge(ax, "dev", p, "DEV calibration 3600-3799")
    save(fig, "s10_gamma_calibration", p)


def s11_oracle(p, N):
    """Paired top-1 change vs the deployable first-order path, changing only the first merged block."""
    df = numbers.load("regional_oracle_imagenetv2_offset3400_n200_seed42.csv")
    methods = [("exact_mass_pooled_v", "exact mass, pooled V", "#CC79A7", "o"),
               ("approx_mass_conditional_v", "approx. mass, cond. V", "#9e9e9e", "s"),
               ("exact_mass_conditional_v", "exact mass, cond. V (oracle)", "#CC79A7", "D"),
               ("full_alpha025", "Fourier alpha=0.25", METHOD["fourier"]["color"], "^")]
    cells = [(6, "square"), (6, "disconnected"), (9, "square"), (9, "disconnected")]
    draws = DrawStream(200).next()
    fig, ax = plt.subplots(figsize=(p["width"] * 0.62, p["width"] * 0.34 * p["aspect"]))
    for i, (l, s) in enumerate(cells):
        sub = df[(df["layer"] == l) & (df["shape"] == s)]
        base = sub[sub["method"] == "approx_mass_pooled_v"].set_index("image_index")["correct"].sort_index()
        for j, (m, label, color, marker) in enumerate(methods):
            y = sub[sub["method"] == m].set_index("image_index")["correct"].sort_index()
            d = 100 * (y - base).to_numpy(dtype=float)
            mean, lo, hi = mean_ci(d, draws)
            ax.errorbar(mean, i + (j - 1.5) * 0.17, xerr=[[mean - lo], [hi - mean]], ls="none", color=color,
                        marker=marker, mfc=color if "exact" in m and "cond" in m or m == "full_alpha025" else "white",
                        ms=p["marker"], elinewidth=p["line"], label=label if i == 0 else None)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(4), [f"L{l} {s}" for l, s in cells])
    ax.invert_yaxis()
    ax.set_xlabel("Top-1 change vs approx. mass + pooled V (pp, 95% CI)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), handletextpad=0.2)
    badge(ax, "dev", p, "DEV 3400-3599 (n=200)")
    save(fig, "s11_oracle_factorial", p)


def s12_latency(p, N, optional):
    if not optional.get("latency"):
        return
    df = cluster.load_latency(ROOT / optional["latency_files"][0])
    ok = df[df["status"] == "ok"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(p["width"], p["width"] * 0.33 * p["aspect"]), gridspec_kw={"wspace": 0.35})
    for m, prefix in (("first", "first_L"), ("size_bias", "size_bias_L"), ("fourier", "fourier_L")):
        for bsz, ls in ((1, ":"), (128, "-")):
            sub = ok[(ok["batch_size"] == bsz) & ok["variant"].str.match(prefix + r"\d+$")]
            sub = sub.assign(L=sub["variant"].str.extract(r"L(\d+)$")[0].astype(int)).sort_values("L")
            a.plot(sub["L"], sub["speedup_vs_baseline"], ls=ls, color=METHOD[m]["color"], marker=METHOD[m]["marker"],
                   label=f"{METHOD[m]['label']}, B={bsz}")
    a.axhline(1, color=MUTED, lw=0.8)
    a.set_xlabel("Merge after layer L")
    a.set_ylabel("Speed-up vs unmerged (median)")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.24),
               handletextpad=0.3, columnspacing=1.2)
    for m, prefix in (("first", "first_L"), ("fourier", "fourier_L")):
        sub = ok[(ok["batch_size"] == 128) & ok["variant"].str.match(prefix + r"\d+$")]
        sub = sub.assign(L=sub["variant"].str.extract(r"L(\d+)$")[0].astype(int)).sort_values("L")
        b.plot(sub["L"], sub["peak_alloc_mib"], color=METHOD[m]["color"], marker=METHOD[m]["marker"])
    base = ok[(ok["variant"] == "baseline") & (ok["batch_size"] == 128)]["peak_alloc_mib"].iloc[0]
    b.axhline(base, color=INK, lw=0.8)
    b.set_xlabel("Merge after layer L")
    b.set_ylabel("Peak memory, B=128 (MiB)")
    badge(b, "test", p, "GPU, synthetic inputs")
    save(fig, "s12_latency", p)


def build_all() -> int:
    N = numbers.compute()
    optional = cluster.add_optional(N)
    for name, p in (("paper", PRESETS["paper"]),):
        style(p)
        for fn in (s01_partitions, s02_layer_profile, s03_shapes_explore, s04_h1, s05_h2, s06_alpha,
                   s07_layers_test, s10_gamma, s11_oracle):
            fn(p, N)
        for fn in (s08_h3, s09_cost, s12_latency):
            fn(p, N, optional)
        from analysis import followup
        import analysis.figures as this_module

        followup.figures(p, N, this_module)  # s13/s14 appear once follow-up results exist
        from analysis import followup3

        followup3.figures(p, N, this_module)  # s15/s16 appear once follow-up-3 results exist
        if name == "display":  # two-row variant sized for a 7.2 in poster column
            s01_partitions(p, N, grid=(2, 3), width=7.2, name="s01_partitions_2x3")
    print(f"figures: written to {FIG.relative_to(ROOT)}")
    return 0
