"""Tests for the local analysis pipeline (no torch needed)."""

import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import cluster, geometry, numbers, stats  # noqa: E402

assert Path(geometry.__file__).resolve().is_relative_to(ROOT)


def canonical(regions):
    return sorted(sorted(r) for r in regions)


def test_shared_shapes_identical_across_modules():
    m, h = geometry.matched_shapes(), geometry.h1_shapes()
    for shape in m["SHAPES"]:
        assert canonical(m["partition"](shape)) == canonical(h["partition"](shape))


def test_frozen_and_dev_h1_shapes_identical():
    dev = geometry.load_functions(ROOT / "scripts" / "evaluate_geometry_generalization.py",
                                  ("grouping", "partition"), ("TRAIN_SHAPES", "EVAL_SHAPES"))
    frozen = geometry.h1_shapes()
    for shape in (*frozen["TRAIN_SHAPES"], *frozen["EVAL_SHAPES"]):
        assert canonical(dev["partition"](shape)) == canonical(frozen["partition"](shape))


def test_partition_structure():
    h = geometry.h1_shapes()
    for shape in (*h["TRAIN_SHAPES"], *h["EVAL_SHAPES"]):
        regions = h["partition"](shape)
        assert len(regions) == 89 and sum(len(r) == 4 for r in regions) == 36
        geometry.region_grid(regions)
    sizes = pd.Series([len(r) for r in geometry.mixed()["mixed_partition"]()]).value_counts().to_dict()
    assert sizes == {1: 57, 4: 23, 16: 3}
    feats = {s: tuple(np.round(h["geometry_features"](h["partition"](s)), 9)) for s in (*h["TRAIN_SHAPES"], *h["EVAL_SHAPES"])}
    for novel in h["NOVEL_SHAPES"]:
        assert all(feats[novel] != feats[t] for t in h["TRAIN_SHAPES"])


def test_free_name_guard(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(textwrap.dedent("""
        import torch
        def partition(shape):
            return torch.zeros(3)
    """), encoding="utf-8")
    with pytest.raises(NameError):
        geometry.load_functions(bad, ("partition",))


def test_bootstrap_basics():
    draws = stats.DrawStream(50).next()
    assert draws.shape == (2000, 50)
    assert np.array_equal(draws, np.random.default_rng(42).integers(0, 50, (2000, 50)))
    m, lo, hi = stats.mean_ci(np.full(50, 3.0), draws)
    assert m == lo == hi == 3.0
    x = np.random.default_rng(0).normal(size=400)
    _, lo, hi = stats.mean_ci(x, stats.DrawStream(400).next())
    assert abs((hi - lo) - 2 * 1.96 * x.std() / 20) < 0.1 * (hi - lo)


def test_tolerance_rule():
    e = numbers.Entry("k", 0.192835, "{:.5f}", "s", "src", "c", exp="0.19284")
    assert numbers.check_against(e)["ok"]
    e = numbers.Entry("k", 0.1928347, "{:.5f}", "s", "src", "c", exp="0.19284")
    assert not numbers.check_against(e)["ok"]


@pytest.mark.slow
def test_every_exp_number_reproduces():
    N = numbers.compute()
    assert N.problems() == []
    assert numbers.exp_strings_present(N) == []
    checked = [e for e in N.entries.values() if e.exp is not None]
    assert len(checked) >= 200
    assert {e.key for e in checked if e.status == "erratum"} == set(numbers.ERRATA)


# ---------------------------------------------------------------- cluster fixtures
def fake_latency(warmup=20):
    rows = []
    base = {1: 5.0, 8: 9.0, 32: 30.0, 128: 110.0}
    variants = [("baseline", 12, 1.0, 1.0), ("harness_L12", 12, 1.0, 1.0), ("singleton_L0", 0, 1.05, 1.0),
                ("first_L6_disconnected", 6, None, 1.0)]
    variants += [(f"first_L{L}", L, None, 1.0) for L in range(12)]
    variants += [(f"fourier_L{L}", L, None, 1.0) for L in (3, 6, 9, 11)]
    variants += [(f"size_bias_L{L}", L, None, 1.0) for L in (3, 6, 9, 11)]
    for b, t0 in base.items():
        for v, L, factor, _ in variants:
            if v.startswith("first") or v.startswith("size_bias"):
                red = 1 - (L * 378.4 + (12 - L) * 163.6) / (12 * 378.4)
                eff = 0.1 if b == 1 else (0.5 if b < 128 else 0.9)
                t = t0 * (1 - eff * red) * (1.02 if v.startswith("size_bias") else 1.0)
            elif v.startswith("fourier"):
                t = t0 * (1.4 + (12 - L) * 0.35)
            else:
                t = t0 * (factor or 1.0)
            mem = 800.0 * (4 if v.startswith("fourier") else 1)
            rows.append(dict(variant=v, method=v.split("_L")[0], merge_layer=L, batch_size=b, status="ok",
                             wall_ms_median=t, wall_ms_iqr=0.01 * t, speedup_vs_baseline=t0 / t,
                             peak_alloc_mib=mem, warmup_per_round=warmup, iters_per_round=100,
                             nominal_ratio_vs_baseline=1.0))
    return pd.DataFrame(rows)


def test_latency_validation(tmp_path):
    path = tmp_path / "latency_summary.csv"
    fake_latency(warmup=5).to_csv(path, index=False)
    with pytest.raises(ValueError):
        cluster.load_latency(path)
    fake_latency().to_csv(path, index=False)
    assert len(cluster.load_latency(path)) == 4 * 24


def test_latency_scoring_runs_and_scores():
    scores = {k: ok for k, ok, _ in cluster.score_latency(fake_latency())}
    assert set(scores) >= {"P1", "P2", "P3", "P4", "P5", "P6", "P6b", "P7", "P8", "P9"}
    assert scores["P1"] and scores["P6"] and scores["P8"]


def test_sweep_scoring_on_synthetic_data():
    rng = np.random.default_rng(1)
    n = 1000
    ref = (rng.random(n) < 0.68).astype(int)
    rows = []
    for L in range(12):
        acc = {"square": 0.20 + 0.045 * L, "disconnected": 0.15 + 0.045 * L}
        for shape, p in acc.items():
            for method in ("first", "size_bias", "fourier"):
                q = min(p - (0.03 if method == "size_bias" and L <= 6 else 0), 0.68)
                correct = (rng.random(n) < q).astype(int)
                rows += [dict(image_index=4200 + i, class_id=0, merge_layer=L, shape=shape, method=method,
                              reference_correct=ref[i], correct=correct[i], prediction=0) for i in range(n)]
    out = {k: ok for k, ok, _ in cluster.score_sweep(pd.DataFrame(rows))}
    assert set(out) == {"D1", "D2", "D3", "D3-low", "D4", "D5", "D6"}
