"""Pure-Python checks of the nominal cost model (no torch, no data)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ropevit import cost_model as cm  # noqa: E402

# A stray editable install elsewhere on some machines also provides `src`.
assert Path(cm.__file__).resolve().is_relative_to(ROOT), cm.__file__


def test_block_macs_match_experiment_formula():
    # Same expression as per_block_macs in scripts/evaluate_merged_inference.py:158-160.
    assert cm.block_macs(197) == 378_391_296
    assert cm.block_macs(89) == 163_566_336


def test_first_order_reductions_match_exp_md():
    # docs/EXPERIMENTS.md section 5.9 reports 42.6 / 28.4 / 14.2 / 4.7 % for merge layers 3 / 6 / 9 / 11.
    expected = {0: 56.8, 3: 42.6, 6: 28.4, 9: 14.2, 11: 4.7, 12: 0.0}
    for layer, pct in expected.items():
        assert round(100 * cm.nominal_reduction("first", layer), 1) == pct
        assert cm.model_block_macs("size_bias", layer) == cm.model_block_macs("first", layer)


def test_fourier_overhead():
    assert cm.fourier_extra_macs(89) == 389_332_992
    assert cm.fourier_extra_macs(197) == 0
    assert round(cm.fourier_extra_macs(89) / cm.block_macs(89), 2) == 2.38
    # Fourier alpha>0 costs more than the unmerged model at every merge layer.
    expected_extra = {3: 34.6, 6: 23.1, 9: 11.5, 11: 3.8}
    for layer, pct in expected_extra.items():
        assert round(-100 * cm.nominal_reduction("fourier", layer), 1) == pct
    assert cm.fourier_intermediate_bytes() == 12_166_656


def test_input_validation():
    for bad in (-1, 13):
        try:
            cm.model_block_macs("first", bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_block_macs_match_experiment_formula()
    test_first_order_reductions_match_exp_md()
    test_fourier_overhead()
    test_input_validation()
    print("Cost model tests: PASS")
