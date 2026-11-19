"""Compare a calibrated constant merged-region bias against Fourier correction in
actual RoPE-ViT merged inference. Development-only; never reads test images.

A single gamma=1 was calibrated on development attention data (offset 3600).
This script tests whether that cheaper correction transfers to classification.
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_region_shapes import SHAPES, partition
from evaluate_merged_inference import (
    bootstrap_interval,
    complex_features,
    make_config,
    per_block_macs,
    pool_tokens,
)
from measure_attention import Images, load_model, select_images

# Frozen before running this classification comparison.
METHODS = {"first": (0.0, 0.0), "size_bias": (0.0, 1.0), "fourier": (0.25, 0.0)}


def merged_attention(module, x, config, method):
    """Identical to existing merged attention, except optional constant bias."""
    alpha, gamma = METHODS[method]
    _, _, counts, moments = config
    batch, regions, channels = x.shape
    heads = module.num_heads
    dim = channels // heads

    qkv = module.qkv(x).reshape(batch, regions, 3, heads, dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(dim=0)
    qc, kc = complex_features(q), complex_features(k)
    first = moments["first"]
    q_rot_c = qc * first[None, None]
    k_rot_c = kc * first[None, None]

    scores = (
        torch.view_as_real(q_rot_c).flatten(-2) * module.scale
    ) @ torch.view_as_real(k_rot_c).flatten(-2).transpose(-2, -1)
    scores = scores + counts.log()[None, None, None, :]
    if gamma:
        scores = scores + gamma * (counts > 1).to(scores.dtype)[None, None, None, :]

    if alpha and regions < 197:
        coeff = q_rot_c.conj().unsqueeze(3) * kc.unsqueeze(2)
        mean_unscaled = (coeff * first[None, None, None]).sum(-1).real
        abs_square = torch.einsum(
            "bhqrf,rfg,bhqrg->bhqr",
            coeff,
            moments["diff_freq"],
            coeff.conj(),
        ).real
        square = torch.einsum(
            "bhqrf,rfg,bhqrg->bhqr",
            coeff,
            moments["sum_freq"],
            coeff,
        ).real
        variance = (
            (0.5 * (abs_square + square) - mean_unscaled.square()).div(dim).clamp_min(0)
        )
        scores = scores + 0.5 * alpha * variance

    probabilities = module.attn_drop(scores.softmax(-1))
    output = (probabilities @ v).transpose(1, 2).reshape(batch, regions, channels)
    return module.proj_drop(module.proj(output))


def merged_forward(model, images, config, merge_layer, method):
    x = model.patch_embed(images)
    x = torch.cat((model.cls_token.expand(len(images), -1, -1), x), dim=1)
    freqs = model.freqs_cis.to(x.device)
    for layer in range(merge_layer):
        x = model.blocks[layer](x, freqs_cis=freqs)
    x = pool_tokens(x, config)
    for layer in range(merge_layer, len(model.blocks)):
        block = model.blocks[layer]
        attention = merged_attention(block.attn, block.norm1(x), config, method)
        x = x + block.drop_path(block.gamma_1 * attention)
        x = x + block.drop_path(block.gamma_2 * block.mlp(block.norm2(x)))
    return model.head(model.norm(x)[:, 0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-images", type=int, default=200)
    p.add_argument("--offset", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--merge-layers", nargs="+", type=int, default=[6, 9, 11])
    p.add_argument(
        "--shapes", nargs="+", choices=SHAPES, default=["square", "disconnected"]
    )
    args = p.parse_args()
    assert torch.cuda.is_available()
    assert (args.offset, args.num_images, args.seed) == (8000, 2000, 42), 'Frozen H3 protocol only'
    assert args.merge_layers == [6, 9, 11] and args.shapes == ['square', 'disconnected'], 'Frozen H3 configurations only'
    assert args.num_images > 0 and args.batch_size > 0
    assert len(set(args.merge_layers)) == len(args.merge_layers)
    assert all(0 <= x < 12 for x in args.merge_layers)
    assert len(set(args.shapes)) == len(args.shapes)

    torch.manual_seed(args.seed)
    model = load_model("cuda")
    entries = select_images(args.seed, args.offset, args.num_images)
    loader = DataLoader(
        Images(entries),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    configs = {
        s: make_config(partition(s), model.freqs_cis, "cuda") for s in args.shapes
    }
    variants = [
        (layer, shape, method)
        for layer in args.merge_layers
        for shape in args.shapes
        for method in METHODS
    ]

    original = np.zeros(args.num_images, dtype=np.float64)
    correct = {v: np.zeros(args.num_images, dtype=np.float64) for v in variants}
    records = []

    warm, _ = next(iter(loader))
    warm = warm.to("cuda")
    with torch.inference_mode():
        _ = model(warm)
        for layer, shape, method in variants:
            _ = merged_forward(model, warm, configs[shape], layer, method)
        # Verify the replacement is numerically identical to previous code at
        # the two original settings (alpha=0, alpha=.25).
        from evaluate_merged_inference import merged_forward as existing_forward

        for layer, shape in [(args.merge_layers[0], args.shapes[0])]:
            for method, alpha in [("first", 0.0), ("fourier", 0.25)]:
                torch.testing.assert_close(
                    merged_forward(model, warm, configs[shape], layer, method),
                    existing_forward(model, warm, configs[shape], layer, alpha),
                    atol=3e-4,
                    rtol=2e-4,
                )
    torch.cuda.synchronize()
    print("Original merged-model baseline equivalence: PASS", flush=True)

    with torch.inference_mode():
        for step, (images, ids) in enumerate(loader, 1):
            images = images.to("cuda", non_blocking=True)
            ix = ids.numpy()
            labels = torch.tensor([entries[i][1] for i in ix], device="cuda")
            orig_prediction = model(images).argmax(-1)
            orig_correct = orig_prediction.eq(labels).cpu().numpy()
            original[ix] = orig_correct
            for layer, shape, method in variants:
                prediction = merged_forward(
                    model, images, configs[shape], layer, method
                ).argmax(-1)
                outcome = prediction.eq(labels).cpu().numpy()
                correct[(layer, shape, method)][ix] = outcome
                preds = prediction.cpu().numpy()
                for k, img_id in enumerate(ix):
                    records.append(
                        (
                            args.offset + int(img_id),
                            entries[img_id][1],
                            layer,
                            shape,
                            method,
                            int(orig_correct[k]),
                            int(outcome[k]),
                            int(preds[k]),
                        )
                    )
            if step % 10 == 0 or step == len(loader):
                print(
                    f"Processed {min(step * args.batch_size, args.num_images)}/{args.num_images}",
                    flush=True,
                )

    out = (
        ROOT
        / "results"
        / (
            f"final_merged_classification_imagenetv2_offset{args.offset}_n{args.num_images}"
            f"_layers{'-'.join(map(str, args.merge_layers))}"
            f"_shapes{'-'.join(args.shapes)}_seed{args.seed}.csv"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_index",
                "class_id",
                "merge_layer",
                "shape",
                "method",
                "reference_correct",
                "correct",
                "prediction",
            ]
        )
        writer.writerows(records)

    rng = np.random.default_rng(args.seed)
    boot = rng.integers(0, args.num_images, size=(2000, args.num_images))
    print(f"\nReference top-1: {original.mean() * 100:.2f}%")
    print(
        "Layer  Shape         Method       Top-1   vs first [95% CI]    vs reference [95% CI]"
    )
    for layer, shape, method in variants:
        y = correct[(layer, shape, method)]
        base = correct[(layer, shape, "first")]
        improvement = 100 * (y - base)
        difference = 100 * (y - original)
        lo, hi = bootstrap_interval(improvement, boot)
        lo_ref, hi_ref = bootstrap_interval(difference, boot)
        print(
            f"{layer:5d}  {shape:12s}  {method:10s}  {y.mean() * 100:6.2f}%  "
            f"{improvement.mean():+6.2f} [{lo:+.2f},{hi:+.2f}]   "
            f"{difference.mean():+6.2f} [{lo_ref:+.2f},{hi_ref:+.2f}]"
        )
    print(f"\nSaved: {out}")
    print(
        "NOTE: gamma=1 was calibrated from separate attention-development images; no test images used."
    )
    print("Merged size-bias control: PASS")


if __name__ == "__main__":
    main()
