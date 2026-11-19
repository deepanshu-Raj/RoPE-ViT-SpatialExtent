import math

import torch


def region_moments(phases, regions):
    """Build mergeable Fourier moments from patch positions."""
    assert phases.is_complex()
    assert all(regions)

    counts, first, summed, diffed = [], [], [], []

    for indices in regions:
        z = phases[indices]  # [num_patches, frequencies]
        n = z.shape[0]
        counts.append(n)
        first.append(z.mean(0))
        summed.append((z.T @ z) / n)
        diffed.append((z.T @ z.conj()) / n)

    return {
        "count": torch.tensor(counts, device=phases.device),
        "first": torch.stack(first),
        "sum_freq": torch.stack(summed),
        "diff_freq": torch.stack(diffed),
    }


def combine_moments(a, b):
    """Combine moments of two disjoint regions."""
    n = a["count"] + b["count"]
    result = {"count": n}

    for name in ("first", "sum_freq", "diff_freq"):
        shape = (-1,) + (1,) * (a[name].ndim - 1)
        na = a["count"].reshape(shape)
        nb = b["count"].reshape(shape)
        result[name] = (na * a[name] + nb * b[name]) / n.reshape(shape)

    return result


def logit_mean_variance(q_rot, k_region, moments, head_dim):
    """
    q_rot: [queries, frequencies], complex RoPE-rotated queries
    k_region: [regions, frequencies], unrotated shared keys
    Returns: mean and population variance of logits [queries, regions]
    """
    assert head_dim == 2 * q_rot.shape[-1]
    assert q_rot.shape[-1] == k_region.shape[-1]

    coeff = q_rot.conj()[:, None, :] * k_region[None, :, :]

    mean_real = (coeff * moments["first"][None, :, :]).sum(-1).real

    abs_squared = torch.einsum(
        "qrf,rfg,qrg->qr", coeff, moments["diff_freq"], coeff.conj()
    ).real

    squared = torch.einsum("qrf,rfg,qrg->qr", coeff, moments["sum_freq"], coeff).real

    mean = mean_real / math.sqrt(head_dim)

    variance = (
        (0.5 * (abs_squared + squared) - mean_real.square()) / head_dim
    ).clamp_min(0)

    return mean, variance
