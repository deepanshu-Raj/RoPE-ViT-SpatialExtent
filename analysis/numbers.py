"""Recompute every headline number of the project from the per-image result files.

Each number is stored with its setting (split, image range, n, source file, how it was
computed, bootstrap recipe). Numbers that docs/EXPERIMENTS.md reports carry the docs/EXPERIMENTS.md text exactly as
printed and are checked against it: |computed - printed| must be within half a unit of the
last printed digit. Known errata are registered explicitly. New post-hoc numbers are
labelled as such. Only frozen `final_*` files feed test-split numbers.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from analysis import geometry
from analysis.stats import DrawStream, mean_ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SHAPES = ("square", "horizontal", "vertical", "disconnected")
EVAL_SHAPES = ("disconnected", "staggered_row", "staggered_col")
NOVEL = ("staggered_row", "staggered_col")
H1_METHODS = ("size", "size_geometry", "size_content", "size_content_geometry")

# docs/EXPERIMENTS.md values that the data contradict at the last digit, with the reason.
ERRATA = {
    "h2/test/kl/a025/eq": "docs/EXPERIMENTS.md prints 0.19284, the mean of the four rounded per-shape values; "
                          "the unrounded per-image mean is 0.19283.",
}


@dataclass
class Entry:
    key: str
    value: float | str
    fmt: str
    split: str
    source: str
    computation: str
    lo: float | None = None
    hi: float | None = None
    exp: str | None = None
    exp_lo: str | None = None
    exp_hi: str | None = None
    status: str = "new-posthoc"
    check: dict = field(default_factory=dict)

    def text(self, which: str = "value") -> str:
        v = {"value": self.value, "lo": self.lo, "hi": self.hi}[which]
        return v if isinstance(v, str) else self.fmt.format(v)


class Numbers:
    def __init__(self):
        self.entries: dict[str, Entry] = {}

    def add(self, key, value, fmt, split, source, computation, ci=None, exp=None, exp_ci=None):
        if key in self.entries:
            raise KeyError(f"duplicate key {key}")
        e = Entry(key, value, fmt, split, source, computation, exp=exp)
        if ci is not None:
            e.lo, e.hi = ci
        if exp_ci is not None:
            e.exp_lo, e.exp_hi = exp_ci
        if exp is not None:
            e.status = "exp-verified"
            e.check = check_against(e)
            if not e.check["ok"]:
                e.status = "erratum" if key in ERRATA else "MISMATCH"
        self.entries[key] = e
        return e

    def get(self, key) -> float:
        return self.entries[key].value

    def problems(self, allow_ci_drift=False):
        bad = []
        for e in self.entries.values():
            if e.status == "MISMATCH":
                bad.append(f"{e.key}: computed {e.text()} vs EXP {e.exp}")
            if e.check.get("ci_ok") is False and not allow_ci_drift:
                bad.append(f"{e.key}: CI [{e.text('lo')}, {e.text('hi')}] vs EXP [{e.exp_lo}, {e.exp_hi}]")
        return bad


def _tol(printed: str) -> tuple[float, float]:
    s = printed.replace("%", "").replace("+", "").replace("pp", "").strip()
    decimals = len(s.split(".")[1]) if "." in s else 0
    return float(s), 0.5 * 10 ** (-decimals) + 1e-12


def check_against(e: Entry) -> dict:
    target, tol = _tol(e.exp)
    out = {"ok": abs(float(e.value) - target) <= tol, "tolerance": tol}
    if e.exp_lo is not None and e.lo is not None:
        lo_t, lo_tol = _tol(e.exp_lo)
        hi_t, hi_tol = _tol(e.exp_hi)
        out["ci_ok"] = abs(e.lo - lo_t) <= lo_tol and abs(e.hi - hi_t) <= hi_tol
    return out


# --------------------------------------------------------------------------- loading
@lru_cache(maxsize=None)
def load(name: str, usecols: tuple | None = None) -> pd.DataFrame:
    df = pd.read_csv(RESULTS / name, usecols=list(usecols) if usecols else None)
    for col in ("shape", "method", "split"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


def per_image(df: pd.DataFrame, cols, by=("shape",), index="image_index") -> pd.DataFrame:
    return df.groupby([*by, index], sort=True)[list(cols)].mean()


F5 = "{:.5f}"
S5 = "{:+.5f}"
F6 = "{:.6f}"
S6 = "{:+.6f}"
P2 = "{:.2f}"
SP2 = "{:+.2f}"
P1 = "{:.1f}"


# --------------------------------------------------------------------------- sections
def exploratory_layers(N: Numbers):
    src = "attention_gap_imagenetv2_offset200_n2000.csv"
    df = load(src, ("image_index", "layer", "head", "kl", "cls_kl", "half_variance"))
    assert len(df) == 2000 * 12 * 6
    g = df.groupby("layer")[["kl", "cls_kl", "half_variance"]].mean()
    exp = {  # docs/EXPERIMENTS.md section 5.3 table
        0: ("0.24341", "0.01322", "0.23383"), 1: ("0.20812", "0.01111", "0.24551"),
        2: ("0.38876", "0.01003", "0.38964"), 3: ("0.68918", "0.00448", "0.74761"),
        4: ("0.23678", "0.00387", "0.32724"), 5: ("0.16231", "0.00599", "0.20238"),
        6: ("0.16816", "0.00633", "0.20752"), 7: ("0.23878", "0.01291", "0.31737"),
        8: ("0.27341", "0.10613", "0.38279"), 9: ("0.28180", "0.05369", "0.41286"),
        10: ("0.31287", "0.08515", "0.50210"), 11: ("0.23322", "0.45146", "0.31286"),
    }
    for layer, (kl, cls, hv) in exp.items():
        for metric, col, e in (("kl", "kl", kl), ("clskl", "cls_kl", cls), ("halfvar", "half_variance", hv)):
            N.add(f"layer/explore/{metric}/l{layer}", float(g.loc[layer, col]), F5, "exploratory 200-2199 (n=2000)",
                  src, f"mean of {col} over images x heads at layer {layer}", exp=e)


def exploratory_shapes(N: Numbers):
    src = "attention_geometry_imagenetv2_offset2200_n200_seed42.csv"
    df = load(src, ("image_index", "shape", "kl"))
    img = per_image(df, ["kl"])["kl"].unstack(0)[list(SHAPES)]
    assert img.shape == (200, 4)
    stream = DrawStream(200)
    exp = {"square": ("0.16756", None), "horizontal": ("0.21307", ("+0.04551", "0.04177", "0.04927")),
           "vertical": ("0.24905", ("+0.08149", "0.07772", "0.08518")),
           "disconnected": ("0.40907", ("+0.24152", "0.23817", "0.24491"))}
    for shape in SHAPES:  # one draw per shape, square included (compare_region_shapes.py:227-231)
        draws = stream.next()
        N.add(f"geo/explore/kl/{shape}", float(img[shape].mean()), F5, "exploratory 2200-2399 (n=200)", src,
              "per-image mean oracle first-order KL", exp=exp[shape][0])
        if exp[shape][1]:
            d, lo, hi = exp[shape][1]
            diff = (img[shape] - img["square"]).to_numpy()
            m, l, h = mean_ci(diff, draws)
            N.add(f"geo/explore/dkl/{shape}", m, S5, "exploratory 2200-2399 (n=200)", src,
                  "paired per-image KL difference vs square", ci=(l, h), exp=d, exp_ci=(lo, hi))


def dev_moments(N: Numbers):
    src = "moment_correction_imagenetv2_offset2400_n200_seed42.csv"
    cols = ["oracle_first_kl", "oracle_second_kl", "geometry_first_kl", "geometry_second_kl"]
    df = load(src, ("image_index", "shape", *cols))
    img = per_image(df, cols)
    draws = DrawStream(200).next()
    exp = {
        "square": ("0.16323", "0.37491", "0.16417", "0.19578", "-0.03161", "-0.03306", "-0.03014"),
        "horizontal": ("0.21099", "0.42030", "0.21330", "0.23814", "-0.02485", "-0.02612", "-0.02360"),
        "vertical": ("0.24082", "0.42544", "0.24423", "0.23568", "+0.00856", "+0.00734", "+0.00971"),
        "disconnected": ("0.40016", "0.81977", "0.40591", "0.57240", "-0.16649", "-0.17170", "-0.16162"),
    }
    split = "dev 2400-2599 (n=200)"
    for shape in SHAPES:
        data = img.loc[shape]
        for col, name, e in zip(cols, ("oracle1", "oracle2", "geom1", "geom2"), exp[shape][:4]):
            N.add(f"mom/dev/kl/{name}/{shape}", float(data[col].mean()), F5, split, src, f"mean of {col}", exp=e)
        gain = (data["geometry_first_kl"] - data["geometry_second_kl"]).to_numpy()
        m, l, h = mean_ci(gain, draws)
        N.add(f"mom/dev/gain/{shape}", m, S5, split, src, "geometry-1 minus geometry-2 (alpha=1) KL",
              ci=(l, h), exp=exp[shape][4], exp_ci=exp[shape][5:])


def dev_alpha(N: Numbers):
    src = "variance_shrinkage_imagenetv2_offset2600_n200_seed42.csv"
    alphas = ("0", "0.1", "0.25", "0.5", "1")
    cols = [f"kl_alpha{a}" for a in alphas] + [f"cls_kl_alpha{a}" for a in alphas]
    df = load(src, ("image_index", "shape", "layer", *cols, "weighted_correction_std"))
    split = "dev 2600-2799 (n=200)"
    means = df.groupby("shape")[cols].mean()
    exp = {"square": ("0.16779", "0.15924", "0.15508", "0.19774"),
           "horizontal": ("0.21797", "0.17890", "0.17534", "0.24123"),
           "vertical": ("0.24776", "0.19320", "0.18752", "0.23782"),
           "disconnected": ("0.41103", "0.23981", "0.24924", "0.56991")}
    for shape in SHAPES:
        for a in alphas:
            e = dict(zip(("0", "0.25", "0.5", "1"), exp[shape])).get(a)
            N.add(f"alpha/dev/kl/a{a.replace('.', '')}/{shape}", float(means.loc[shape, f"kl_alpha{a}"]), F5, split,
                  src, f"mean KL at alpha={a}", exp=e)
    cls_exp = {("vertical", "0.5"): "0.10642", ("vertical", "0.25"): "0.05830",
               ("disconnected", "0.5"): "0.13899", ("disconnected", "0.25"): "0.06082"}
    for shape in SHAPES:
        for a in alphas:
            N.add(f"alpha/dev/clskl/a{a.replace('.', '')}/{shape}", float(means.loc[shape, f"cls_kl_alpha{a}"]), F5,
                  split, src, f"mean CLS-query KL at alpha={a}", exp=cls_exp.get((shape, a)))
    # Post-hoc mechanism: per-layer effect of alpha=1 and correction spread.
    by_layer = df.groupby(["shape", "layer"])[["kl_alpha0", "kl_alpha1", "weighted_correction_std"]].mean()
    for shape in SHAPES:
        for layer in range(12):
            row = by_layer.loc[(shape, layer)]
            N.add(f"alpha/dev/dkl1/{shape}/l{layer}", float(row["kl_alpha1"] - row["kl_alpha0"]), S5, split, src,
                  "per-layer mean KL(alpha=1) - KL(alpha=0)")
            N.add(f"alpha/dev/spread/{shape}/l{layer}", float(row["weighted_correction_std"]), "{:.3f}", split, src,
                  "per-layer mean p-weighted SD of the unscaled correction (nats)")


def h1(N: Numbers, test: bool):
    if test:
        src = "final_geometry_generalization_imagenetv2_train3000_n200_eval8000_n2000_seed42.csv"
        n, split, tag = 2000, "test 8000-9999 (n=2000); ridge fit on dev 3000-3199", "test"
        exp = {  # EXP 5.13: size, size+geom, size+content, size+content+geom, dMSE, lo, hi
            "disconnected": ("0.48949", "0.47845", "0.49151", "0.47932", "0.011829", "0.011633", "0.012019"),
            "staggered_row": ("0.56137", "0.54556", "0.56414", "0.54664", "0.019446", "0.019183", "0.019709"),
            "staggered_col": ("0.56431", "0.54819", "0.56679", "0.54922", "0.019609", "0.019318", "0.019884"),
            "novel_only": ("0.56285", "0.54688", "0.56547", "0.54793", "0.019528", "0.019272", "0.019789"),
        }
    else:
        src = "geometry_generalization_imagenetv2_train3000_n200_eval3200_n200_seed42.csv"
        n, split, tag = 200, "dev 3200-3399 (n=200); ridge fit on dev 3000-3199", "dev"
        exp = {  # EXP 5.8: size+content, size+content+geom, dMSE, lo, hi
            "disconnected": (None, None, "0.49742", "0.48527", "0.011943", "0.011371", "0.012512"),
            "staggered_row": (None, None, "0.57080", "0.55342", "0.019543", "0.018786", "0.020324"),
            "staggered_col": (None, None, "0.57431", "0.55679", "0.019817", "0.019067", "0.020608"),
            "novel_only": (None, None, "0.57256", "0.55511", "0.019680", "0.018839", "0.020442"),
        }
    df = load(src)
    assert df["image_index"].nunique() == n
    stream = DrawStream(n)
    for shape in (*EVAL_SHAPES, "novel_only"):
        sub = df[df["shape"].isin(NOVEL)] if shape == "novel_only" else df[df["shape"] == shape]
        y = sub["true_kl"].to_numpy()
        errs = {m: (y - sub[m].to_numpy()) ** 2 for m in H1_METHODS}
        for m, e in zip(H1_METHODS, exp[shape][:4]):
            N.add(f"h1/{tag}/rmse/{m.replace('_', '')}/{shape.replace('_', '')}", float(np.sqrt(errs[m].mean())), F5,
                  split, src, f"RMSE of ridge predictions ({m})", exp=e)
        gain = pd.Series(errs["size_content"] - errs["size_content_geometry"], index=sub["image_index"].to_numpy())
        per_img = gain.groupby(level=0).mean().reindex(range(n)).to_numpy()
        m, l, h = mean_ci(per_img, stream.next())
        N.add(f"h1/{tag}/dmse/{shape.replace('_', '')}", m, F6, split, src,
              "image-paired MSE(size+content) - MSE(size+content+geometry)", ci=(l, h),
              exp=exp[shape][4], exp_ci=exp[shape][5:])
        if shape == "novel_only":
            base_mse = errs["size_content"].mean()
            N.add(f"h1/{tag}/dmse/novelrel", 100 * m / base_mse, P1, split, src,
                  "relative MSE reduction from adding geometry (%)")
            ss = ((y - y.mean()) ** 2).sum()
            for meth in ("size_content", "size_content_geometry"):
                N.add(f"h1/{tag}/r2/{meth.replace('_', '')}", 1 - errs[meth].sum() / ss, "{:.3f}", split, src,
                      f"R^2 of {meth} on the two novel shapes")
    # Post-hoc mechanism: geometry enters as one constant offset per shape.
    if test:
        for shape in EVAL_SHAPES:
            sub = df[df["shape"] == shape]
            off = sub["size_geometry"] - sub["size"]
            N.add(f"h1/test/offset/{shape.replace('_', '')}", float(off.mean()), S5, split, src,
                  "mean prediction offset size+geometry minus size")
            N.add(f"h1/test/offsetsd/{shape.replace('_', '')}", float(off.std()), "{:.2g}", split, src,
                  "within-shape SD of that offset (0 = pure per-shape constant)")
            N.add(f"h1/test/truemean/{shape.replace('_', '')}", float(sub["true_kl"].mean()), F5, split, src,
                  "mean true first-order KL")


def dev_size_bias(N: Numbers):
    src = "size_bias_control_imagenetv2_train3600_n200_eval3800_n200_seed42.csv"
    df = load(src)
    split = "dev eval 3800-3999 (n=200); gamma calibrated on dev 3600-3799"
    ev = df[df["split"] == "eval"]
    exp = {"square": ("0.17030", "0.13868", "0.16171"), "horizontal": ("0.21921", "0.16894", "0.18002"),
           "vertical": ("0.25030", "0.18595", "0.19452"), "disconnected": ("0.41493", "0.31965", "0.24210")}
    cols = ("first_kl", "size_bias_gamma1_kl", "fourier_alpha025_kl")
    for shape in SHAPES:
        s = ev[ev["shape"] == shape]
        for col, name, e in zip(cols, ("first", "gamma1", "fourier"), exp[shape]):
            N.add(f"gamma/dev/kl/{name}/{shape}", float(s[col].mean()), F5, split, src, f"mean {col}", exp=e)
    p = ev.groupby("image_index")[list(cols)].mean().sort_index()
    draws = DrawStream(200).next()
    m, l, h = mean_ci((p["size_bias_gamma1_kl"] - p["fourier_alpha025_kl"]).to_numpy(), draws)
    N.add("gamma/dev/gain/fourier-size/eq", m, S5, split, src, "equal-weight KL(size bias) - KL(Fourier)",
          ci=(l, h), exp="+0.00872", exp_ci=("0.00722", "0.01038"))
    tr = df[df["split"] == "train"]
    grid = ["first_kl"] + [c for c in df.columns if c.startswith("size_bias_gamma")]
    curve = tr.groupby("shape")[grid].mean().mean(axis=0)
    for col, val in curve.items():
        g = "0" if col == "first_kl" else col.replace("size_bias_gamma", "").replace("_kl", "")
        N.add(f"gamma/dev/calib/g{g.replace('.', '')}", float(val), "{:.6f}", "dev calibration 3600-3799 (n=200)",
              src, f"equal-weight mean KL at gamma={g} (selection curve)")


def classification(N: Numbers, src: str, offset: int, n: int, tag: str, split: str, exp_ref, exp_cells, extra):
    df = load(src)
    assert df["image_index"].between(offset, offset + n - 1).all()
    ref = df.groupby("image_index")["reference_correct"].agg(["min", "max"])
    assert (ref["min"] == ref["max"]).all(), "reference_correct differs across variants"
    ref = ref["min"].reindex(range(offset, offset + n)).to_numpy(dtype=float)
    N.add(f"h3/{tag}/top1/ref", 100 * ref.mean(), P2, split, src, "uncompressed top-1 (%)", exp=exp_ref)
    acc = {}
    for (layer, shape, method), g in df.groupby(["merge_layer", "shape", "method"]):
        vec = g.set_index("image_index")["correct"].reindex(range(offset, offset + n)).to_numpy(dtype=float)
        assert not np.isnan(vec).any()
        acc[(int(layer), shape, method)] = vec
        N.add(f"h3/{tag}/top1/l{layer}/{shape}/{method.replace('_', '')}", 100 * vec.mean(), P2, split, src,
              f"top-1 (%) merged after layer {layer}", exp=exp_cells.get((int(layer), shape, method)))
    draws = DrawStream(n).next()  # one shared draw (final_merged_classification.py:223-224)
    for key, (a, b, e) in extra.items():
        diff = 100 * (acc[a] - (ref if b == "ref" else acc[b]))
        m, l, h = mean_ci(diff, draws)
        N.add(key, m, SP2, split, src, f"paired top-1 difference (pp) {a} minus {b}", ci=(l, h),
              exp=e[0] if e else None, exp_ci=e[1:] if e else None)
    return acc, ref


def dev_classification(N: Numbers):
    exp = {(6, "square", "first"): "56.50", (6, "square", "size_bias"): "51.50", (6, "square", "fourier"): "57.00",
           (6, "disconnected", "first"): "46.00", (6, "disconnected", "size_bias"): "37.00",
           (6, "disconnected", "fourier"): "46.00", (9, "square", "first"): "63.50",
           (9, "square", "size_bias"): "63.00", (9, "square", "fourier"): "63.50",
           (9, "disconnected", "first"): "59.50", (9, "disconnected", "size_bias"): "59.50",
           (9, "disconnected", "fourier"): "59.50", (11, "square", "first"): "66.50",
           (11, "square", "size_bias"): "69.00", (11, "square", "fourier"): "66.50",
           (11, "disconnected", "first"): "62.00", (11, "disconnected", "size_bias"): "64.50",
           (11, "disconnected", "fourier"): "62.00"}
    classification(N, "merged_bias_control_imagenetv2_offset4000_n200_layers6-9-11_shapessquare-disconnected_seed42.csv",
                   4000, 200, "dev", "dev 4000-4199 (n=200)", "67.00", exp, {})


def test_classification(N: Numbers):
    exp = {(6, "square", "first"): "60.95", (6, "square", "size_bias"): "56.00", (6, "square", "fourier"): "60.85",
           (6, "disconnected", "first"): "49.90", (6, "disconnected", "size_bias"): "41.25",
           (6, "disconnected", "fourier"): "49.65", (9, "square", "first"): "67.10",
           (9, "square", "size_bias"): "65.95", (9, "square", "fourier"): "67.15",
           (9, "disconnected", "first"): "62.15", (9, "disconnected", "size_bias"): "61.25",
           (9, "disconnected", "fourier"): "62.05", (11, "square", "first"): "69.90",
           (11, "square", "size_bias"): "70.10", (11, "square", "fourier"): "69.90",
           (11, "disconnected", "first"): "68.50", (11, "disconnected", "size_bias"): "69.20",
           (11, "disconnected", "fourier"): "68.55"}
    extra = {
        "h3/test/dtop1/l9/square/fourier-first": ((9, "square", "fourier"), (9, "square", "first"),
                                                 ("+0.05", "0.00", "0.15")),
        "h3/test/dtop1/l9/square/fourier-ref": ((9, "square", "fourier"), "ref", ("-3.25", "-4.55", "-2.00")),
        "h3/test/dtop1/l11/disconnected/size-first": ((11, "disconnected", "size_bias"), (11, "disconnected", "first"),
                                                     ("+0.70", "+0.10", "+1.30")),
        "h3/test/dtop1/l11/disconnected/size-ref": ((11, "disconnected", "size_bias"), "ref",
                                                   ("-1.20", "-2.20", "-0.20")),
        "h3/test/dtop1/l6/square/size-first": ((6, "square", "size_bias"), (6, "square", "first"),
                                              ("-4.95", "-6.30", "-3.60")),
        "h3/test/dtop1/l11/square/size-first": ((11, "square", "size_bias"), (11, "square", "first"), None),
    }
    for layer in (6, 9, 11):
        for shape in ("square", "disconnected"):
            extra[f"h3/test/dtop1/l{layer}/{shape}/first-ref"] = ((layer, shape, "first"), "ref", None)
            extra.setdefault(f"h3/test/dtop1/l{layer}/{shape}/fourier-first",
                             ((layer, shape, "fourier"), (layer, shape, "first"), None))
    acc, ref = classification(
        N, "final_merged_classification_imagenetv2_offset8000_n2000_layers6-9-11_shapessquare-disconnected_seed42.csv",
        8000, 2000, "test", "test 8000-9999 (n=2000)", "70.40", exp, extra)
    src = "final_merged_classification_imagenetv2_offset8000_n2000_layers6-9-11_shapessquare-disconnected_seed42.csv"
    split = "test 8000-9999 (n=2000)"
    a, b = acc[(9, "square", "fourier")], acc[(9, "square", "first")]
    gained, lost = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    N.add("h3/test/discordant/gained", gained, "{:d}", split, src, "images Fourier fixes vs first-order (L9 square)")
    N.add("h3/test/discordant/lost", lost, "{:d}", split, src, "images Fourier breaks vs first-order (L9 square)")
    N.add("h3/test/agree/l9/square/fourier", 100 * float((a == b).mean()), P2, split, src,
          "per-image agreement of correctness, Fourier vs first-order (%)")
    N.add("h3/test/mcnemar/l9/square", binomtest(gained, gained + lost).pvalue if gained + lost else 1.0, "{:.2f}",
          split, src, "exact McNemar p-value (two-sided binomial on discordant pairs)")
    g = acc[(9, "square", "size_bias")]
    N.add("h3/test/flip/l9/square/size", 100 * float((g != b).mean()), P1, split, src,
          "images whose correctness changes under gamma=1 vs first-order (%)")


def test_h2(N: Numbers):
    src = "final_variance_correction_imagenetv2_offset8000_n2000_seed42.csv"
    cols = ["kl_alpha0", "kl_alpha0.25", "kl_alpha1"]
    df = load(src, ("image_index", "shape", "layer", *cols))
    split = "test 8000-9999 (n=2000)"
    img = per_image(df, cols)
    exp = {"square": ("0.16844", "0.15984", "0.20011"), "horizontal": ("0.21747", "0.17830", "0.24144"),
           "vertical": ("0.24881", "0.19315", "0.24001"), "disconnected": ("0.41296", "0.24005", "0.57856")}
    gains = {"square": ("+0.00860", "0.00858", "0.00863"), "horizontal": ("+0.03917", "0.03898", "0.03935"),
             "vertical": ("+0.05566", "0.05530", "0.05601"), "disconnected": ("+0.17291", "0.17234", "0.17350")}
    draws = DrawStream(2000).next()  # shared draw (final_variance_correction.py:215-216)
    for shape in SHAPES:
        d = img.loc[shape]
        for col, name, e in zip(cols, ("a0", "a025", "a1"), exp[shape]):
            N.add(f"h2/test/kl/{name}/{shape}", float(d[col].mean()), F5, split, src, f"mean {col}", exp=e)
        m, l, h = mean_ci((d["kl_alpha0"] - d["kl_alpha0.25"]).to_numpy(), draws)
        N.add(f"h2/test/gain/a025/{shape}", m, S5, split, src, "paired KL(alpha=0) - KL(alpha=0.25)", ci=(l, h),
              exp=gains[shape][0], exp_ci=gains[shape][1:])
        m, l, h = mean_ci((d["kl_alpha0"] - d["kl_alpha1"]).to_numpy(), draws)
        N.add(f"h2/test/gain/a1/{shape}", m, S5, split, src, "paired KL(alpha=0) - KL(alpha=1)", ci=(l, h))
    eq = img.groupby(level="image_index").mean()  # equal weight over the four shapes, per image
    for col, name, e in zip(cols, ("a0", "a025", "a1"), ("0.26192", "0.19284", None)):
        N.add(f"h2/test/kl/{name}/eq", float(eq[col].mean()), F5, split, src, f"equal-weight mean {col}", exp=e)
    m, l, h = mean_ci((eq["kl_alpha0"] - eq["kl_alpha0.25"]).to_numpy(), DrawStream(2000).next())
    N.add("h2/test/gain/a025/eq", m, S5, split, src, "PRIMARY H2: equal-weight paired KL(alpha=0) - KL(alpha=0.25)",
          ci=(l, h))
    N.add("h2/test/rel/a025/eq", 100 * m / eq["kl_alpha0"].mean(), P1, split, src,
          "relative equal-weight KL reduction (%)")
    # Size-only control from the frozen size-bias runner (same images).
    src2 = "final_size_bias_control_imagenetv2_train3600_n200_eval8000_n2000_seed42.csv"
    sb = load(src2)
    ev = sb[sb["split"] == "eval"]
    sexp = {"square": "0.13720", "horizontal": "0.16763", "vertical": "0.18476", "disconnected": "0.31880"}
    for shape in SHAPES:
        s = ev[ev["shape"] == shape]
        N.add(f"h2/test/kl/g1/{shape}", float(s["size_bias_gamma1_kl"].mean()), F5, split, src2,
              "mean KL with calibrated gamma=1", exp=sexp[shape])
        a0 = float(img.loc[shape]["kl_alpha0"].mean())
        assert abs(float(s["first_kl"].mean()) - a0) < 1e-5, "alpha=0 KL disagrees across frozen runners"
    p = ev.groupby("image_index")[["first_kl", "size_bias_gamma1_kl", "fourier_alpha025_kl"]].mean().sort_index()
    N.add("h2/test/kl/g1/eq", float(p["size_bias_gamma1_kl"].mean()), F5, split, src2, "equal-weight gamma=1 KL",
          exp="0.20210")
    m, l, h = mean_ci((p["size_bias_gamma1_kl"] - p["fourier_alpha025_kl"]).to_numpy(), DrawStream(2000).next())
    N.add("h2/test/gain/fourier-size/eq", m, S5, split, src2, "equal-weight KL(gamma=1) - KL(Fourier alpha=0.25)",
          ci=(l, h), exp="+0.00926", exp_ci=("0.00878", "0.00973"))
    # Per-layer descriptive profile (post-hoc, for the appendix figure).
    by_layer = df.groupby(["shape", "layer"])[cols].mean()
    for shape in SHAPES:
        for layer in range(12):
            for col, name in zip(cols, ("a0", "a025", "a1")):
                N.add(f"h2/test/layerkl/{name}/{shape}/l{layer}", float(by_layer.loc[(shape, layer), col]), F5,
                      split, src, f"per-layer mean {col} (descriptive)")


def dev_merged(N: Numbers):
    src = "merged_inference_imagenetv2_offset2800_n200_layers3-11_seed42.csv"
    df = load(src)
    split = "dev 2800-2999 (n=200)"
    ref = df.groupby("image_index")["reference_correct"].first()
    N.add("h3/devmi/top1/ref", 100 * ref.mean(), P2, split, src, "uncompressed top-1 (%)", exp="65.50")
    exp = {(3, "square", 0.0): "31.00", (3, "square", 0.25): "29.00", (11, "square", 0.0): "65.00",
           (11, "square", 0.25): "65.00"}
    for (layer, shape, alpha), g in df.groupby(["merge_layer", "shape", "alpha"]):
        N.add(f"h3/devmi/top1/l{layer}/{shape}/a{str(alpha).replace('.', '')}", 100 * g["correct"].mean(), P2, split,
              src, "top-1 (%)", exp=exp.get((int(layer), shape, float(alpha))))


def dev_oracle(N: Numbers):
    src = "regional_oracle_imagenetv2_offset3400_n200_seed42.csv"
    df = load(src)
    split = "dev 3400-3599 (n=200)"
    ref = df.groupby("image_index")["reference_correct"].first()
    N.add("oracle/dev/top1/ref", 100 * ref.mean(), P2, split, src, "uncompressed top-1 (%)", exp="70.50")
    exp = {(6, "square", "approx_mass_pooled_v"): "59.00", (6, "square", "exact_mass_conditional_v"): "61.00",
           (6, "disconnected", "approx_mass_pooled_v"): "48.50", (6, "disconnected", "exact_mass_conditional_v"): "50.00",
           (9, "square", "approx_mass_pooled_v"): "66.00", (9, "square", "exact_mass_conditional_v"): "67.50",
           (9, "disconnected", "approx_mass_pooled_v"): "62.50", (9, "disconnected", "exact_mass_conditional_v"): "64.00"}
    for (layer, shape, method), g in df.groupby(["layer", "shape", "method"]):
        N.add(f"oracle/dev/top1/l{layer}/{shape}/{method.replace('_', '')}", 100 * g["correct"].mean(), P2, split, src,
              "top-1 (%)", exp=exp.get((int(layer), shape, method)))
        rms = g["attention_relative_rms"].astype(float)
        if rms.notna().any():
            N.add(f"oracle/dev/rms/l{layer}/{shape}/{method.replace('_', '')}", float(rms.mean()), "{:.4f}", split, src,
                  "first-compressed-block attention-output relative RMS error")


def systems(N: Numbers):
    from src.ropevit import cost_model as cm

    per_block = geometry.macs()
    assert per_block(197) == cm.block_macs(197) and per_block(89) == cm.block_macs(89)
    exp = {3: "42.6", 6: "28.4", 9: "14.2", 11: "4.7"}
    for layer in range(13):
        N.add(f"sys/red/first/l{layer}", 100 * cm.nominal_reduction("first", layer), P1, "analytical", "cost_model",
              "nominal block-MAC reduction of first-order merging (%)", exp=exp.get(layer))
    for layer in (3, 6, 9, 11):
        N.add(f"sys/over/fourier/l{layer}", -100 * cm.nominal_reduction("fourier", layer), P1, "analytical",
              "cost_model", "nominal MAC overhead of Fourier alpha>0 vs unmerged (%)")
    N.add("sys/fourier/ratio", cm.fourier_extra_macs(89) / cm.block_macs(89), "{:.2f}", "analytical", "cost_model",
          "Fourier einsum MACs per merged block / merged block MACs")
    N.add("sys/fourier/mb", cm.fourier_intermediate_bytes() / 1e6, P1, "analytical", "cost_model",
          "complex64 intermediate per image per merged block (MB)")
    N.add("sys/gmacs/baseline", cm.model_block_macs("baseline") / 1e9, "{:.2f}", "analytical", "cost_model",
          "baseline block GMACs per image")


def reported(N: Numbers):
    """Facts docs/EXPERIMENTS.md reports that cannot be recomputed from results/ (marked reported-only)."""
    for key, value, fmt, src, comp in (
        ("setup/params", "21{,}984{,}232", "{}", "docs/EXPERIMENTS.md 5.1", "parameter count of the checkpoint (strict load)"),
        ("setup/in1k/reported", "80.9", "{}", "docs/EXPERIMENTS.md 5.1; upstream README", "ImageNet-1k top-1 reported for the checkpoint, not reproduced here"),
        ("setup/attnerr", "3.58e-7", "{}", "docs/EXPERIMENTS.md 5.1", "softmax normalization max error in attention extraction"),
    ):
        e = N.add(key, value, fmt, "reported", src, comp)
        e.status = "reported-only"


SECTIONS = (exploratory_layers, exploratory_shapes, dev_moments, dev_alpha, lambda N: h1(N, False),
            lambda N: h1(N, True), dev_size_bias, dev_classification, test_classification, test_h2, dev_merged,
            dev_oracle, systems, reported)


def compute() -> Numbers:
    N = Numbers()
    for section in SECTIONS:
        section(N)
    return N


# --------------------------------------------------------------------------- outputs
def macro_value(text: str) -> str:
    text = text.replace("%", r"\%")
    return rf"\ensuremath{{{text}}}" if text.startswith(("+", "-")) else text


def write_macros(N: Numbers, path: Path, flags: dict):
    lines = [
        "% Generated by `python -m analysis.build numbers`. Do not edit by hand.",
        r"\makeatletter",
        r"\DeclareRobustCommand{\pn}[1]{\@ifundefined{pn@#1}{\PackageError{numbers}{Unknown number key #1}"
        r"{Rerun python -m analysis.build numbers}}{\@nameuse{pn@#1}}}",
        r"\DeclareRobustCommand{\pnci}[1]{\pn{#1}~[\pn{#1/lo}, \pn{#1/hi}]}",
    ]
    for key in sorted(N.entries):
        e = N.entries[key]
        lines.append(rf"\@namedef{{pn@{key}}}{{{macro_value(e.text())}}}")
        if e.lo is not None:
            lines.append(rf"\@namedef{{pn@{key}/lo}}{{{macro_value(e.text('lo'))}}}")
            lines.append(rf"\@namedef{{pn@{key}/hi}}{{{macro_value(e.text('hi'))}}}")
    lines.append(r"\makeatother")
    for name, value in flags.items():
        lines.append(rf"\newif\if{name}\{name}{'true' if value else 'false'}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def to_json(N: Numbers) -> dict:
    out = {}
    for key in sorted(N.entries):
        e = N.entries[key]
        out[key] = {k: v for k, v in {
            "value": e.value if isinstance(e.value, str) else float(e.value), "text": e.text(),
            "lo": e.lo, "hi": e.hi, "split": e.split, "source": e.source, "computation": e.computation,
            "status": e.status, "exp": e.exp, "exp_ci": [e.exp_lo, e.exp_hi] if e.exp_lo else None,
            "erratum": ERRATA.get(key) if e.status == "erratum" else None,
        }.items() if v is not None}
    return out


def numbers_check_md(N: Numbers) -> str:
    rows = [e for e in N.entries.values() if e.exp is not None]
    lines = [
        "# Numbers check: every docs/EXPERIMENTS.md value recomputed from the per-image result files",
        "",
        "Generated by `python -m analysis.build numbers`. Rule: |recomputed - printed| <= half a unit in",
        "the last printed digit. Bootstrap CIs replay each script's draws (`default_rng(42)`, 2000 resamples).",
        "",
        f"Checked {len(rows)} values: {sum(e.status == 'exp-verified' for e in rows)} verified, "
        f"{sum(e.status == 'erratum' for e in rows)} registered errata, {sum(e.status == 'MISMATCH' for e in rows)} mismatches. "
        f"CIs checked: {sum('ci_ok' in e.check for e in rows)}, of which {sum(e.check.get('ci_ok') is True for e in rows)} match.",
        "",
        "| key | split | docs/EXPERIMENTS.md | recomputed | CI (EXP / recomputed) | status |",
        "|---|---|---|---|---|---|",
    ]
    for e in rows:
        ci = ""
        if e.exp_lo is not None:
            ci = f"[{e.exp_lo}, {e.exp_hi}] / [{e.text('lo')}, {e.text('hi')}]"
        lines.append(f"| `{e.key}` | {e.split} | {e.exp} | {e.text()} | {ci} | {e.status} |")
    if ERRATA:
        lines += ["", "## Errata", ""] + [f"- `{k}`: {v}" for k, v in ERRATA.items()]
    return "\n".join(lines) + "\n"


def exp_strings_present(N: Numbers) -> list[str]:
    """Every EXP string we check against must literally occur in docs/EXPERIMENTS.md (guards copying errors)."""
    text = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    missing = []
    for e in N.entries.values():
        for s in (e.exp, e.exp_lo, e.exp_hi):
            if s is None:
                continue
            bare = s.lstrip("+")
            if not re.search(r"(?<![\d.])[+-]?" + re.escape(bare.lstrip("-")) + r"(?![\d])", text):
                missing.append(f"{e.key}: {s}")
    return missing
