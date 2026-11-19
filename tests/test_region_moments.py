import math

import torch

from src.ropevit.region_moments import (
    combine_moments,
    logit_mean_variance,
    region_moments,
)


def test_moments():
    torch.manual_seed(42)

    positions = torch.arange(16)
    x = (positions % 4).float()
    y = (positions // 4).float()

    angles = torch.stack([x * 0.1, x * 0.3, y * 0.15, y * 0.6], dim=-1)

    phases = torch.exp(1j * angles)

    regions = [
        [0, 1, 4, 5],
        [2, 3, 6, 7],
        [8, 9, 12, 13],
    ]

    moments = region_moments(phases, regions)

    q = torch.randn(3, 4) + 1j * torch.randn(3, 4)
    k = torch.randn(3, 4) + 1j * torch.randn(3, 4)

    mean, variance = logit_mean_variance(q, k, moments, head_dim=8)

    # Independent reference using real-valued dot products.
    for r, indices in enumerate(regions):
        rotated_keys = k[r][None, :] * phases[indices]

        real_queries = torch.view_as_real(q).flatten(-2)
        real_keys = torch.view_as_real(rotated_keys).flatten(-2)

        logits = (real_queries @ real_keys.T) / math.sqrt(8)

        expected_mean = logits.mean(dim=-1)
        expected_variance = logits.var(dim=-1, unbiased=False)

        torch.testing.assert_close(
            mean[:, r],
            expected_mean,
            atol=1e-6,
            rtol=1e-6,
        )

        torch.testing.assert_close(
            variance[:, r],
            expected_variance,
            atol=1e-6,
            rtol=1e-6,
        )

    print("Mean and variance correctness: PASS")

    # Verify moments compose correctly across disjoint regions.
    left = region_moments(phases, [[0, 1]])
    right = region_moments(phases, [[4, 5]])

    combined = combine_moments(left, right)
    direct = region_moments(phases, [[0, 1, 4, 5]])

    for key in direct:
        torch.testing.assert_close(
            combined[key],
            direct[key],
            atol=1e-6,
            rtol=1e-6,
        )

    print("Moment additivity: PASS")


if __name__ == "__main__":
    test_moments()
    print("Region moments: PASS")
