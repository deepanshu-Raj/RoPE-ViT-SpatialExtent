"""Evaluate actual static-region token merging in pretrained axial RoPE-ViT-S.

This is *compressed-model* inference, unlike offline fixed-query attention KL.
No training or input-dependent superpixel generation is performed.

Baseline: 197-token reference model.
Compressed: merge 197 tokens into 89 regions after a configurable layer,
then run the remaining LayerScale blocks on those 89 tokens.

Each merged attention block uses region-averaged token embeddings, integrated
RoPE (first position moment for both query and key), a log-region-size key
bias, and optionally alpha/2 times a Fourier-moment position-only logit
variance under the shared-key approximation.

The alpha selection from fixed-query H2 is a *candidate*, not guaranteed to
transfer to end-to-end classification.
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
from measure_attention import Images, load_model, make_region_index, select_images

from src.ropevit.region_moments import region_moments


def make_config(regions, freqs_cis, device):
    """Precompute region pooling and positional moments; once per partition."""
    flat, valid, counts = make_region_index(regions, device)
    phase = torch.cat((torch.ones_like(freqs_cis[:1]), freqs_cis), dim=0).to(device)
    moments = region_moments(phase, regions)
    assert torch.equal(counts.int(), moments["count"].int())
    assert int(counts.sum().item()) == phase.shape[0] == 197
    return flat, valid, counts, moments


def pool_tokens(x, config):
    flat, valid, counts, _ = config
    b, _, d = x.shape
    r, w = valid.shape
    chosen = x.index_select(1, flat).reshape(b, r, w, d)
    mask = valid[None, :, :, None]
    return (chosen * mask).sum(dim=2) / counts[None, :, None]


def complex_features(t):
    """Translate paired real coordinates into complex RoPE features."""
    return torch.view_as_complex(t.float().reshape(*t.shape[:-1], -1, 2))


def merged_attention(module, x, config, alpha):
    """Attention with integrated positional phases and approximate variance."""
    _, _, counts, moments = config
    b, n, width = x.shape
    heads = module.num_heads
    dim = width // heads
    assert dim % 2 == 0

    qkv = module.qkv(x).reshape(b, n, 3, heads, dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(dim=0)
    qc, kc = complex_features(q), complex_features(k)

    first = moments["first"]  # [R, F], includes CLS with phase 1
    assert first.shape == (n, dim // 2)

    q_rot_c = qc * first[None, None]
    k_rot_c = kc * first[None, None]

    # Re(conj(q) * k): identical to real dot product for singleton regions.
    scores = (
        torch.view_as_real(q_rot_c).flatten(-2) * module.scale
    ) @ torch.view_as_real(k_rot_c).flatten(-2).transpose(-2, -1)
    scores = scores + counts.log()[None, None, None, :]

    if alpha != 0 and n < 197:
        # For an all-singleton partition, positional variance is exactly zero.
        # Skip costly second moments during the identity check.
        # q position is represented by its integrated RoPE first moment.
        # Key variance uses shared mean key content and the full second
        # positional moments for the *key* region only.
        coeff = q_rot_c.conj().unsqueeze(3) * kc.unsqueeze(2)
        mean_unscaled = (coeff * first[None, None, None]).sum(-1).real
        abs_square = torch.einsum(
            "bhqrf,rfg,bhqrg->bhqr", coeff, moments["diff_freq"], coeff.conj()
        ).real
        square = torch.einsum(
            "bhqrf,rfg,bhqrg->bhqr", coeff, moments["sum_freq"], coeff
        ).real
        variance = (
            (0.5 * (abs_square + square) - mean_unscaled.square()) / dim
        ).clamp_min(0)
        scores = scores + (0.5 * alpha) * variance

    probs = module.attn_drop(scores.softmax(dim=-1))
    output = (probs @ v).transpose(1, 2).reshape(b, n, width)
    return module.proj_drop(module.proj(output))


def merged_forward(model, images, config, merge_layer, alpha):
    """Full forward: original prefix, mean-pooled regions, merged suffix."""
    depth = len(model.blocks)
    assert 0 <= merge_layer <= depth
    assert images.shape[2:] == (224, 224)
    assert not model.use_ape and not model.rope_mixed

    x = model.patch_embed(images)
    x = torch.cat((model.cls_token.expand(images.shape[0], -1, -1), x), dim=1)
    freqs = model.freqs_cis.to(x.device)

    for layer in range(merge_layer):
        x = model.blocks[layer](x, freqs_cis=freqs)

    x = pool_tokens(x, config)

    for layer in range(merge_layer, depth):
        block = model.blocks[layer]
        attention = merged_attention(block.attn, block.norm1(x), config, alpha)
        x = x + block.drop_path(block.gamma_1 * attention)
        x = x + block.drop_path(block.gamma_2 * block.mlp(block.norm2(x)))

    logits = model.head(model.norm(x)[:, 0])
    return logits


def verify_singleton_identity(model, device):
    """An all-singleton partition must reproduce unmodified model logits."""
    config = make_config([[i] for i in range(197)], model.freqs_cis, device)
    g = torch.Generator(device=device).manual_seed(2026)
    x = torch.randn((2, 3, 224, 224), generator=g, device=device)
    with torch.inference_mode():
        reference = model(x)
        for layer in (0, 6, 11):
            for alpha in (0.0, 0.25):
                actual = merged_forward(model, x, config, layer, alpha)
                error = (actual - reference).abs().max().item()
                torch.testing.assert_close(actual, reference, atol=3e-4, rtol=2e-4)
                print(
                    f"Singleton identity: layer={layer}, alpha={alpha:g}, "
                    f"max logit error={error:.6g} PASS",
                    flush=True,
                )
    return True


def per_block_macs(n, d=384, mlp_ratio=4):
    """Approximate transformer-block MACs, ignoring norm/bias/activations."""
    return (4 + 2 * mlp_ratio) * n * d * d + 2 * n * n * d


def bootstrap_interval(x, indices):
    resampled = x[indices].mean(axis=1)
    return tuple(float(v) for v in np.quantile(resampled, [0.025, 0.975]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--offset", type=int, default=2800)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge-layers", nargs="+", type=int, default=[6, 9])
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, default=["square"])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.25])
    args = parser.parse_args()

    assert torch.cuda.is_available(), "H100/L40S required"
    assert 0 < args.num_images and args.batch_size > 0
    assert 2400 <= args.offset and args.offset + args.num_images <= 8000, (
        "H3 exploration and model selection must stay on development images"
    )
    assert all(0 <= l <= 11 for l in args.merge_layers), "Need a nonempty merged suffix"
    assert len(set(args.merge_layers)) == len(args.merge_layers)
    assert len(set(args.shapes)) == len(args.shapes)
    assert len(set(args.alphas)) == len(args.alphas)
    assert all(0 <= a <= 1 for a in args.alphas)

    torch.manual_seed(args.seed)
    model = load_model("cuda")
    if args.self_test:
        verify_singleton_identity(model, "cuda")

    entries = select_images(args.seed, args.offset, args.num_images)
    loader = DataLoader(
        Images(entries),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    configs = {
        shape: make_config(partition(shape), model.freqs_cis, "cuda")
        for shape in args.shapes
    }
    variants = [
        (l, s, a) for l in args.merge_layers for s in args.shapes for a in args.alphas
    ]
    n = len(entries)
    reference_correct = np.zeros(n, dtype=np.float64)
    variant_correct = {v: np.zeros(n, dtype=np.float64) for v in variants}
    times = {v: [] for v in variants}
    baseline_times = []
    rows = []

    # Warm up the exact execution paths to avoid charging lazy CUDA startup.
    warm_x, _ = next(iter(loader))
    warm_x = warm_x.to("cuda")
    with torch.inference_mode():
        _ = model(warm_x)
        for layer, shape, alpha in variants:
            _ = merged_forward(model, warm_x, configs[shape], layer, alpha)
    torch.cuda.synchronize()

    with torch.inference_mode():
        for step, (images, ids) in enumerate(loader):
            images = images.to("cuda", non_blocking=True)
            ids_np = ids.numpy()
            labels = torch.tensor(
                [entries[i][1] for i in ids_np], dtype=torch.long, device="cuda"
            )

            torch.cuda.synchronize()
            begin = time.perf_counter()
            ref_pred = model(images).argmax(-1)
            torch.cuda.synchronize()
            baseline_times.append((time.perf_counter() - begin) / len(ids_np))
            ref_np = ref_pred.cpu().numpy()
            ref_good = ref_pred.eq(labels).cpu().numpy()
            reference_correct[ids_np] = ref_good

            for layer, shape, alpha in variants:
                torch.cuda.synchronize()
                begin = time.perf_counter()
                prediction = merged_forward(
                    model, images, configs[shape], layer, alpha
                ).argmax(-1)
                torch.cuda.synchronize()
                times[(layer, shape, alpha)].append(
                    (time.perf_counter() - begin) / len(ids_np)
                )
                pred_np = prediction.cpu().numpy()
                good = prediction.eq(labels).cpu().numpy()
                variant_correct[(layer, shape, alpha)][ids_np] = good

                for k, image_id in enumerate(ids_np):
                    rows.append(
                        {
                            "image_index": args.offset + int(image_id),
                            "class_id": entries[image_id][1],
                            "merge_layer": layer,
                            "shape": shape,
                            "alpha": alpha,
                            "reference_prediction": int(ref_np[k]),
                            "prediction": int(pred_np[k]),
                            "reference_correct": int(ref_good[k]),
                            "correct": int(good[k]),
                        }
                    )
            done = min((step + 1) * args.batch_size, n)
            if (step + 1) % 5 == 0 or done == n:
                print(f"Processed {done}/{n}", flush=True)

    output = (
        ROOT
        / "results"
        / (f"merged_inference_imagenetv2_offset{args.offset}_n{n}_seed{args.seed}.csv")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    manifest = output.with_name(output.stem + "_manifest.csv")
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_index", "class_id", "relative_path"])
        for i, (path, cls) in enumerate(entries):
            writer.writerow(
                [
                    args.offset + i,
                    cls,
                    str(
                        path.relative_to(
                            ROOT
                            / "data/imagenetv2/imagenetv2-matched-frequency-format-val"
                        )
                    ),
                ]
            )

    rng = np.random.default_rng(args.seed)
    boot = rng.integers(0, n, size=(2000, n))
    base = reference_correct.mean()
    base_ms = 1000 * float(np.mean(baseline_times))

    print(f"\nReference top-1: {base * 100:.2f}% | wall latency {base_ms:.3f} ms/image")
    print(
        "Layer  Shape         Alpha   Top-1     vs ref (pp) [95% CI]   vs alpha=0 (pp) [95% CI]   ms/img"
    )
    for layer, shape, alpha in variants:
        correct = variant_correct[(layer, shape, alpha)]
        delta_ref = 100 * (correct - reference_correct)
        lo_ref, hi_ref = (
            100 * v for v in bootstrap_interval(correct - reference_correct, boot)
        )

        control_key = (layer, shape, 0.0)
        if control_key in variant_correct:
            control = variant_correct[control_key]
            delta_ctrl = 100 * (correct - control)
            lo_ctrl, hi_ctrl = (
                100 * v for v in bootstrap_interval(correct - control, boot)
            )
            ctrl_str = f"{delta_ctrl.mean():+6.2f} [{lo_ctrl:+.2f},{hi_ctrl:+.2f}]"
        else:
            ctrl_str = "(alpha=0 not included)"
        latency = float(np.mean(times[(layer, shape, alpha)])) * 1000
        print(
            f"{layer:5d}  {shape:12s}  {alpha:5.2f}   {100 * correct.mean():6.2f}%  "
            f"{delta_ref.mean():+6.2f} [{lo_ref:+.2f},{hi_ref:+.2f}]  "
            f"{ctrl_str:>25s}   {latency:7.3f}"
        )

    n_full = 197
    n_merged = len(next(iter(configs.values()))[2])
    for layer in args.merge_layers:
        macs_original = 12 * per_block_macs(n_full)
        macs_merged = layer * per_block_macs(n_full) + (12 - layer) * per_block_macs(
            n_merged
        )
        print(
            f"Layer {layer}: tokens {n_full}->{n_merged}; "
            f"transformer-block nominal MAC reduction "
            f"{(1 - macs_merged / macs_original) * 100:.1f}% "
            "(excludes moment-correction cost, patch embedding, and other overhead)"
        )
    print(f"\nSaved: {output}")
    print(f"Manifest: {manifest}")
    print(
        "NOTE: timings include Python/kernel overhead and are NOT optimized deployment benchmarks."
    )
    print("Merged-model evaluation: PASS")


if __name__ == "__main__":
    main()
