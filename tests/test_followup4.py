"""Follow-up-4 scoring on synthetic data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import followup4 as f4  # noqa: E402


def test_contrasts_on_synthetic_confirm_data():
    rng = np.random.default_rng(0)
    n = 200
    ref = (rng.random(n) < 0.8).astype(int)
    rows = []
    for L, part, method, p in ((6, "fixed18", "first", 0.78), (9, "fixed36", "first", 0.76),
                               (6, "adaptive54", "first", 0.785), (6, "random54", "first", 0.75),
                               (9, "square", "first", 0.77), (9, "square", "fourier", 0.77),
                               (9, "square", "size_bias", 0.76)):
        c = (rng.random(n) < p).astype(int)
        rows += [dict(position=i, class_id=0, merge_layer=L, partition=part, method=method,
                      reference_correct=ref[i], correct=c[i], prediction=0) for i in range(n)]
    out, ref_acc, count = f4.contrasts(pd.DataFrame(rows))
    assert set(out) == {"K1", "K2", "K3", "E1", "E4"} and count == n
    for m, lo, hi in out.values():
        assert lo <= m <= hi
