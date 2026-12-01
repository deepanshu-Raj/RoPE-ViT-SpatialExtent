"""Follow-up-3 helpers and scoring on synthetic data (no torch for scoring)."""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import followup3 as f3  # noqa: E402


def fake_adaptive(n=60, offset=7200):
    rng = np.random.default_rng(3)
    ref = (rng.random(n) < 0.7).astype(int)
    rows = []
    parts = [(L, f"fixed{m}") for L in (3, 6, 9) for m in (9, 18, 27, 36)]
    parts += [(L, f"{k}{r}") for L in (3, 6, 9) for k in ("adaptive", "random") for r in f3.R_VALUES]
    for L, part in parts:
        p = 0.4 + 0.03 * L + (0.05 if part.startswith("adaptive") else 0) - (0.05 if part.startswith("random") else 0)
        c = (rng.random(n) < p).astype(int)
        rows += [dict(image_index=offset + i, class_id=0, merge_layer=L, partition=part, method="first", tokens=0,
                      reference_correct=ref[i], correct=c[i], prediction=0) for i in range(n)]
    return pd.DataFrame(rows)


def test_bipartite_regions_partition_the_grid():
    torch = __import__("torch")
    src = (ROOT / "scripts" / "followup3_eval.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "bipartite_regions")
    ns = {"torch": torch, "F": torch.nn.functional}
    exec(compile(ast.Module([fn], []), "bipartite_regions", "exec"), ns)
    keys = torch.randn(196, 64, generator=torch.Generator().manual_seed(0))
    for r in f3.R_VALUES:
        for gen in (None, torch.Generator().manual_seed(1)):
            regions = ns["bipartite_regions"](keys, r, gen)
            assert len(regions) == 197 - r
            assert sorted(t for reg in regions for t in reg) == list(range(197))
            assert regions[0] == [0]


def test_confirm_and_adaptive_scoring():
    df = fake_adaptive()
    ids = {k for k, _, _ in f3.score_confirm(df)}
    assert ids == {"K1", "K2", "K3"}
    adaptive = {k: ok for k, ok, _ in f3.score_adaptive_dev(df)}
    assert set(adaptive) == {"A1", "A2", "A3"}
