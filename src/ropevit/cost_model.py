"""Nominal compute model for merged-token RoPE-ViT-S (pure Python; no torch).

`block_macs` reproduces `per_block_macs` in scripts/evaluate_merged_inference.py
(transformer block multiply-accumulates, ignoring norms, biases and activations).

`fourier_extra_macs` counts the dominant cost of the Fourier variance correction in
`merged_attention` (scripts/evaluate_merged_inference.py, alpha branch): two complex
contractions "bhqrf,rfg,bhqrg->bhqr" per merged block. Each reduces to
H*Q*R*F*F complex multiply-accumulates (a matrix-vector product per (q, r) pair, then
an F-length dot product), and one complex MAC = 4 real MACs. Elementwise terms
(building `coeff`, the mean term) are O(H*Q*R*F) and are excluded, like norms in
`block_macs`. These are *nominal* counts, not measured cost.
"""

from __future__ import annotations

EMBED_DIM = 384
MLP_RATIO = 4
HEADS = 6
HEAD_DIM = EMBED_DIM // HEADS  # 64
DEPTH = 12
N_FULL = 197  # CLS + 14 x 14 patches
N_MERGED = 89  # CLS + 36 four-patch regions + 52 singleton patches
METHODS = ("baseline", "first", "size_bias", "fourier")


def block_macs(n: int, d: int = EMBED_DIM, mlp_ratio: int = MLP_RATIO) -> int:
    """MACs of one transformer block on n tokens (must equal per_block_macs)."""
    return (4 + 2 * mlp_ratio) * n * d * d + 2 * n * n * d


def fourier_extra_macs(n: int, heads: int = HEADS, head_dim: int = HEAD_DIM) -> int:
    """Real MACs of the two Fourier-moment einsums in one merged block on n tokens."""
    if n >= N_FULL:  # branch is skipped for an all-singleton partition
        return 0
    f = head_dim // 2
    complex_macs_per_einsum = heads * n * n * f * f
    return 2 * 4 * complex_macs_per_einsum


def fourier_intermediate_bytes(n: int = N_MERGED, heads: int = HEADS, head_dim: int = HEAD_DIM) -> int:
    """Bytes of one complex64 [heads, n, n, head_dim/2] intermediate, per image."""
    return heads * n * n * (head_dim // 2) * 8


def model_block_macs(method: str, merge_layer: int = DEPTH) -> int:
    """Per-image block MACs for a method that merges 197 -> 89 tokens after `merge_layer`."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if not 0 <= merge_layer <= DEPTH:
        raise ValueError(f"merge_layer must be in [0, {DEPTH}]")
    if method == "baseline":
        return DEPTH * block_macs(N_FULL)
    merged_blocks = DEPTH - merge_layer
    total = merge_layer * block_macs(N_FULL) + merged_blocks * block_macs(N_MERGED)
    if method == "fourier":
        total += merged_blocks * fourier_extra_macs(N_MERGED)
    return total


def nominal_reduction(method: str, merge_layer: int) -> float:
    """Fractional block-MAC reduction versus the unmerged model (negative = more cost)."""
    return 1.0 - model_block_macs(method, merge_layer) / model_block_macs("baseline")
