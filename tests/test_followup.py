"""Follow-up scoring and helpers on synthetic data (no torch, no images)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import followup as fu  # noqa: E402


def fake_kl(n=10):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        for s, base in zip(fu.SHAPES, (0.17, 0.22, 0.25, 0.41)):
            for layer in range(12):
                for head in range(6):
                    vals = {"a0": base, "a025": base * 0.8, "a1": base * 1.3, "clip": base * 0.82, "g1": base * 0.85}
                    noise = rng.normal(0, 0.005)
                    rows.append({"image_index": 7000 + i, "class_id": 0, "shape": s, "layer": layer, "head": head,
                                 **{f"kl_{m}": v + noise for m, v in vals.items()},
                                 **{f"cls_kl_{m}": v for m, v in vals.items()}})
    return pd.DataFrame(rows)


def fake_acc(experiment, n=50):
    rng = np.random.default_rng(1)
    ref = (rng.random(n) < 0.68).astype(int)
    rows = []
    if experiment == "clip":
        grid = [(L, p, m) for L in (3, 6, 9, 11) for p in ("square", "disconnected")
                for m in ("first", "fourier", "clip", "size_bias")]
        acc = lambda L, p, m: 0.3 + 0.035 * L  # noqa: E731
    else:
        grid = [(L, f"budget{b}", "first") for L in (0, 3, 6, 9, 11) for b in fu.BUDGETS]
        acc = lambda L, p, m: min(0.68, 0.25 + 0.035 * L + 0.4 / int(p[6:]))  # noqa: E731
    for L, p, m in grid:
        c = (rng.random(n) < acc(L, p, m)).astype(int)
        rows += [dict(image_index=5200 + i, class_id=0, merge_layer=L, partition=p, method=m, tokens=89,
                      reference_correct=ref[i], correct=c[i], prediction=0) for i in range(n)]
    return pd.DataFrame(rows)


def test_budget_partitions_are_valid():
    sys.path.insert(0, str(ROOT / "scripts"))
    import ast

    src = (ROOT / "scripts" / "followup_merged_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "budget_partition")
    ns = {"np": np}
    exec(compile(ast.Module([fn], []), "budget_partition", "exec"), ns)
    for m in fu.BUDGETS:
        regions = ns["budget_partition"](m)
        assert len(regions) == 197 - 3 * m
        assert sum(len(r) == 4 for r in regions) == m
        assert sorted(t for r in regions for t in r) == list(range(197))


def test_scoring_runs_on_synthetic_results():
    kl = dict((k, v) for k, v, _ in fu.score_kl(fake_kl()))
    assert set(kl) == {"C1", "C2", "C3", "C4", "C5"}
    assert kl["C1"] and kl["C2"] and kl["C3"]
    clip_df = fake_acc("clip")
    assert {k for k, _, _ in fu.score_clip_eval(clip_df)} == {"C6", "C7", "C8"}
    budget = {k for k, _, _ in fu.score_budget(fake_acc("budget"), clip_df, None)}
    assert budget == {"B1", "B2", "B3"}
