"""Development-only sweep of the geometry variance correction strength."""

import argparse
import csv

import numpy as np
import torch
from compare_region_shapes import SHAPES, partition
from evaluate_moment_correction import geometry_scores, oracle_scores
from measure_attention import (
    ROOT,
    Images,
    load_model,
    make_region_index,
    select_images,
    vit_rope,
)
from torch.utils.data import DataLoader

from src.ropevit.region_moments import region_moments

ALPHAS = (0.0, 0.25, 1.0)  # frozen primary, zero, unscaled controls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--offset", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    assert args.num_images > 0 and args.batch_size > 0
    assert (args.offset, args.num_images, args.seed) == (8000, 2000, 42), 'Frozen H2 protocol only'
    assert torch.cuda.is_available()

    torch.manual_seed(args.seed)
    entries = select_images(args.seed, args.offset, args.num_images)
    loader = DataLoader(
        Images(entries),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    model = load_model("cuda")
    phases = torch.cat(
        [
            torch.ones_like(model.freqs_cis[:1]),
            model.freqs_cis,
        ]
    ).to("cuda")
    setup = {}
    for shape in SHAPES:
        regions = partition(shape)
        flat, valid, counts = make_region_index(regions, "cuda")
        setup[shape] = (
            flat,
            valid,
            counts,
            region_moments(phases, regions),
        )

    alpha_tensor = torch.tensor(ALPHAS, device="cuda").view(1, 1, 1, 1, -1)
    n = len(entries)
    overall = {s: np.zeros((n, len(ALPHAS))) for s in SHAPES}
    cls_overall = {s: np.zeros((n, len(ALPHAS))) for s in SHAPES}
    by_layer = {s: np.zeros((12, n, len(ALPHAS))) for s in SHAPES}
    spread = {s: np.zeros((12, n)) for s in SHAPES}
    rows = []
    context = {"ids": []}

    def make_hook(layer):
        def hook(module, args_in, kwargs):
            x = args_in[0]
            batch, tokens, channels = x.shape
            heads = module.num_heads
            head_dim = channels // heads
            qkv = (
                module.qkv(x)
                .reshape(
                    batch,
                    tokens,
                    3,
                    heads,
                    head_dim,
                )
                .permute(2, 0, 3, 1, 4)
            )
            q, k = qkv[:2]
            qr, kr = vit_rope.apply_rotary_emb(
                q[:, :, 1:],
                k[:, :, 1:],
                freqs_cis=kwargs["freqs_cis"],
            )
            q_rot = torch.cat((q[:, :, :1], qr), dim=2)
            k_rot = torch.cat((k[:, :, :1], kr), dim=2)
            logits = ((q_rot * module.scale) @ k_rot.transpose(-2, -1)).float()
            qc = torch.view_as_complex(
                q_rot.float().reshape(batch, heads, tokens, -1, 2),
            )
            kc = torch.view_as_complex(
                k.float().reshape(batch, heads, tokens, -1, 2),
            )

            for shape, (flat, valid, counts, moments) in setup.items():
                exact, _, _ = oracle_scores(logits, flat, valid, counts)
                first, second = geometry_scores(
                    qc,
                    kc,
                    flat,
                    valid,
                    counts,
                    moments,
                    head_dim,
                )
                correction = second - first
                assert torch.isfinite(correction).all()
                assert correction.min().item() >= -1e-5

                log_ref = exact.log_softmax(-1)
                p_ref = log_ref.exp()
                scores = first[..., None] + correction[..., None] * alpha_tensor
                kl = (
                    p_ref[..., None] * (log_ref[..., None] - scores.log_softmax(dim=-2))
                ).sum(dim=-2)  # [batch, head, query, alpha]

                mean_kl = kl.mean(dim=-2).cpu().numpy()
                cls_kl = kl[:, :, 0].cpu().numpy()

                # Weighted correction variation across regions is the
                # quantity that matters for softmax normalization.
                weighted_mean = (p_ref * correction).sum(-1, keepdim=True)
                weighted_std = (
                    (p_ref * (correction - weighted_mean).square())
                    .sum(-1)
                    .clamp_min(0)
                    .sqrt()
                    .mean(-1)
                    .cpu()
                    .numpy()
                )

                for bi, image_id in enumerate(context["ids"]):
                    for hi in range(heads):
                        vals = mean_kl[bi, hi]
                        cls_vals = cls_kl[bi, hi]
                        rows.append(
                            [
                                image_id,
                                entries[image_id][1],
                                shape,
                                layer,
                                hi,
                                *vals.tolist(),
                                *cls_vals.tolist(),
                                float(weighted_std[bi, hi]),
                            ]
                        )
                        overall[shape][image_id] += vals / (12 * heads)
                        cls_overall[shape][image_id] += cls_vals / (12 * heads)
                        by_layer[shape][layer, image_id] += vals / heads
                        spread[shape][layer, image_id] += weighted_std[bi, hi] / heads

        return hook

    handles = [
        block.attn.register_forward_pre_hook(make_hook(layer), with_kwargs=True)
        for layer, block in enumerate(model.blocks)
    ]
    try:
        with torch.inference_mode():
            for step, (images, ids) in enumerate(loader, 1):
                context["ids"] = ids.tolist()
                model(images.to("cuda", non_blocking=True))
                if step % 10 == 0 or step == len(loader):
                    print(f"Processed {min(step * args.batch_size, n)}/{n}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    assert len(rows) == n * 12 * 6 * len(SHAPES)
    output = (
        ROOT
        / "results"
        / (
            f"final_variance_correction_imagenetv2_offset{args.offset}"
            f"_n{n}_seed{args.seed}.csv"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    names = [f"kl_alpha{a:g}" for a in ALPHAS]
    cls_names = [f"cls_kl_alpha{a:g}" for a in ALPHAS]
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_index",
                "class_id",
                "shape",
                "layer",
                "head",
                *names,
                *cls_names,
                "weighted_correction_std",
            ]
        )
        writer.writerows(rows)

    print("\nMean KL by geometry (columns are alpha):")
    print("Shape          " + " ".join(f"{a:>9g}" for a in ALPHAS))
    for shape in SHAPES:
        values = overall[shape].mean(0)
        print(f"{shape:14s} " + " ".join(f"{x:9.5f}" for x in values))
    # Exploratory paired confidence intervals; never select a method on held-out test.
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, n, size=(2000, n))
    print("\nPaired KL gains vs alpha=0 [95% bootstrap CI]:")
    for shape in SHAPES:
        for j, alpha in enumerate(ALPHAS[1:], start=1):
            gain = overall[shape][:, 0] - overall[shape][:, j]
            low, high = np.quantile(gain[draws].mean(axis=1), [0.025, 0.975])
            print(
                f"{shape:14s} alpha={alpha:g}: "
                f"{gain.mean():+.5f} [{low:+.5f}, {high:+.5f}]"
            )

    print("\nLayer-wise KL gain for alpha=1 vs alpha=0 (positive = better):")
    print("Layer  " + " ".join(f"{s:>13s}" for s in SHAPES))
    for layer in range(12):
        gains = [
            (by_layer[s][layer, :, 0] - by_layer[s][layer, :, -1]).mean()
            for s in SHAPES
        ]
        print(f"{layer:5d}  " + " ".join(f"{v:+13.5f}" for v in gains))
    print("\nMean weighted correction std by layer (square):")
    print(" ".join(f"{x:.3f}" for x in spread["square"].mean(1)))
    print("\nCLS-query mean KL at alpha=0 and alpha=1:")
    for shape in SHAPES:
        a = cls_overall[shape].mean(0)
        print(f"{shape:14s}: {a[0]:.5f} -> {a[-1]:.5f}")
    print(f"\nSaved: {output}")
    print("Final variance correction: PASS")


if __name__ == "__main__":
    main()
