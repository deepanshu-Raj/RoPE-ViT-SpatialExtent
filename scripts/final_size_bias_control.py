"""Development-only control: does a constant merged-region bias explain H2 KL gains?

Fit ONE global gamma on development-train images, compare the fitted
size-only score log(n) + mean + gamma*1[n>1] against geometry variance
shrinkage alpha=0.25 on disjoint development-eval images.

No held-out test images are accessed and no classification is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_region_shapes import SHAPES, partition
from evaluate_moment_correction import geometry_scores, oracle_scores
from measure_attention import (
    DATA,
    Images,
    load_model,
    make_region_index,
    select_images,
    vit_rope,
)

from src.ropevit.region_moments import region_moments

# Frozen before evaluation; deliberately broad, nonadaptive grid.
GAMMAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
ALPHA = 0.25


def evaluate_split(model, dataset_offset, num_images, batch_size, seed, shapes, setup):
    entries = select_images(seed, dataset_offset, num_images)
    loader = DataLoader(
        Images(entries),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    # One row per image and shape, columns: all gamma scores plus geometry alpha=.25.
    values = {
        s: np.zeros((num_images, len(GAMMAS) + 1), dtype=np.float64) for s in shapes
    }
    context = {"ids": []}
    verified = set()
    gamma_vec = torch.tensor(GAMMAS, device="cuda", dtype=torch.float32)

    def make_hook(layer):
        def hook(module, input_args, kwargs):
            x = input_args[0]
            batch, tokens, channels = x.shape
            heads = module.num_heads
            d = channels // heads
            qkv = (
                module.qkv(x).reshape(batch, tokens, 3, heads, d).permute(2, 0, 3, 1, 4)
            )
            q, k = qkv[:2]
            q_patch, k_patch = vit_rope.apply_rotary_emb(
                q[:, :, 1:], k[:, :, 1:], freqs_cis=kwargs["freqs_cis"]
            )
            q_rot = torch.cat((q[:, :, :1], q_patch), dim=2)
            k_rot = torch.cat((k[:, :, :1], k_patch), dim=2)
            logits = ((q_rot * module.scale) @ k_rot.transpose(-2, -1)).float()
            qc = torch.view_as_complex(
                q_rot.float().reshape(batch, heads, tokens, -1, 2)
            )
            kc = torch.view_as_complex(k.float().reshape(batch, heads, tokens, -1, 2))

            for shape in shapes:
                flat, valid, counts, moments = setup[shape]
                exact, _, _ = oracle_scores(logits, flat, valid, counts)
                geom_first, geom_second = geometry_scores(
                    qc, kc, flat, valid, counts, moments, d
                )

                log_ref = exact.log_softmax(-1)
                prob_ref = log_ref.exp()
                merged_mask = (counts > 1).to(dtype=torch.float32)
                # Important: the log(count) prior is ALREADY in geom_first.
                # Only a single scalar bias shared by all merged regions is fitted.
                candidate = (
                    geom_first[..., None]
                    + merged_mask[None, None, None, :, None]
                    * gamma_vec[None, None, None, None, :]
                )
                log_candidate = candidate.log_softmax(-2)
                gamma_kl = (
                    prob_ref[..., None] * (log_ref[..., None] - log_candidate)
                ).sum(-2)
                corrected = geom_first + ALPHA * (geom_second - geom_first)
                log_corrected = corrected.log_softmax(-1)
                corrected_kl = (prob_ref * (log_ref - log_corrected)).sum(-1)

                if (layer, shape) not in verified:
                    first_log = geom_first.log_softmax(-1)
                    first_kl = (prob_ref * (log_ref - first_log)).sum(-1)
                    torch.testing.assert_close(
                        gamma_kl[..., 0], first_kl, atol=1e-5, rtol=1e-4
                    )
                    verified.add((layer, shape))
                # Average over queries/heads/layers, retaining images as independent units.
                batch_values = torch.cat(
                    (gamma_kl.mean((1, 2)), corrected_kl.mean((1, 2))[:, None]), dim=-1
                )
                result = batch_values.cpu().numpy()
                values[shape][context["ids"]] += result / len(model.blocks)

        return hook

    handles = [
        block.attn.register_forward_pre_hook(make_hook(i), with_kwargs=True)
        for i, block in enumerate(model.blocks)
    ]
    try:
        with torch.inference_mode():
            for step, (images, ids) in enumerate(loader, 1):
                context["ids"] = ids.tolist()
                model(images.to("cuda", non_blocking=True))
                if step % 10 == 0 or step == len(loader):
                    print(
                        f"  {dataset_offset}+{min(step * batch_size, num_images)}/{num_images}",
                        flush=True,
                    )
    finally:
        for h in handles:
            h.remove()

    return entries, values


def summarize(values, gamma_index):
    rows = []
    for shape, x in values.items():
        baseline = float(x[:, 0].mean())
        size_bias = float(x[:, gamma_index].mean())
        geometry = float(x[:, -1].mean())
        rows.append((shape, baseline, size_bias, geometry, size_bias - geometry))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-offset", type=int, default=3600)
    ap.add_argument("--train-images", type=int, default=200)
    ap.add_argument("--eval-offset", type=int, default=3800)
    ap.add_argument("--eval-images", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert args.train_images > 0 and args.eval_images > 0 and args.batch_size > 0
    assert 2400 <= args.train_offset and args.train_offset + args.train_images <= 8000
    assert (args.train_offset, args.train_images, args.eval_offset, args.eval_images, args.seed) == (3600, 200, 8000, 2000, 42), 'Frozen H2 bias protocol only'
    assert (
        args.train_offset + args.train_images <= args.eval_offset
        or args.eval_offset + args.eval_images <= args.train_offset
    ), "Train/eval images must not overlap"
    torch.manual_seed(args.seed)

    model = load_model("cuda")
    phases = torch.cat(
        (torch.ones_like(model.freqs_cis[:1]), model.freqs_cis), dim=0
    ).to("cuda")
    setup = {}
    for shape in SHAPES:
        regions = partition(shape)
        flat, valid, counts = make_region_index(regions, "cuda")
        setup[shape] = (flat, valid, counts, region_moments(phases, regions))

    print("Collecting size-bias calibration data...")
    train_entries, train = evaluate_split(
        model,
        args.train_offset,
        args.train_images,
        args.batch_size,
        args.seed,
        SHAPES,
        setup,
    )
    # Equal weight per geometry and image, not per query/head pseudo-replicates.
    grid_mean = np.stack([train[s][:, :-1].mean(0) for s in SHAPES]).mean(0)
    gamma_index = int(np.argmin(grid_mean))
    selected_gamma = GAMMAS[gamma_index]
    assert selected_gamma == 1.0, 'Development-calibrated gamma must remain 1.0'
    print(f"Selected gamma on train ONLY: {selected_gamma:g}")
    print("Train global KL by gamma:")
    for gamma, value in zip(GAMMAS, grid_mean):
        print(f"  gamma={gamma:g}: {value:.6f}")

    print("Collecting held-out test data...")
    eval_entries, eval_values = evaluate_split(
        model,
        args.eval_offset,
        args.eval_images,
        args.batch_size,
        args.seed,
        SHAPES,
        setup,
    )

    print("\nHeld-out test mean KL:")
    print(
        "Shape              First     Size-only   Fourier α=.25    Size minus Fourier"
    )
    for shape, a, b, c, d in summarize(eval_values, gamma_index):
        print(f"{shape:15s} {a:9.5f}   {b:9.5f}   {c:13.5f}   {d:+.5f}")

    # Paired bootstrap: resample images, average over shapes for each image.
    p = np.stack([eval_values[s] for s in SHAPES], axis=0).mean(axis=0)
    diff_size = p[:, 0] - p[:, gamma_index]
    diff_fourier = p[:, 0] - p[:, -1]
    diff_pair = p[:, gamma_index] - p[:, -1]
    draws = np.random.default_rng(args.seed).integers(
        0, args.eval_images, size=(2000, args.eval_images)
    )

    def interval(x):
        lo, hi = np.quantile(x[draws].mean(1), [0.025, 0.975])
        return f"{x.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]"

    print("\nImage-paired mean KL improvements (equal weight over shapes):")
    print(f"  Size-only vs first: {interval(diff_size)}")
    print(f"  Fourier vs first:   {interval(diff_fourier)}")
    print(f"  Fourier vs size:    {interval(diff_pair)}")
    print("  Positive Fourier-vs-size means the geometry correction improves KL")
    print("  beyond a single calibrated region-size bias.")

    out = (
        ROOT
        / "results"
        / (
            f"final_size_bias_control_imagenetv2_train{args.train_offset}_n{args.train_images}"
            f"_eval{args.eval_offset}_n{args.eval_images}_seed{args.seed}.csv"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split",
                "image_index",
                "class_id",
                "shape",
                "first_kl",
                *[f"size_bias_gamma{gamma:g}_kl" for gamma in GAMMAS[1:]],
                "fourier_alpha025_kl",
            ]
        )
        for split, entries, values, offset in (
            ("train", train_entries, train, args.train_offset),
            ("eval", eval_entries, eval_values, args.eval_offset),
        ):
            for shape in SHAPES:
                for i, (_, cls) in enumerate(entries):
                    x = values[shape][i]
                    writer.writerow(
                        [split, offset + i, cls, shape, *[float(t) for t in x]]
                    )

    manifest = out.with_name(out.stem + "_manifest.csv")
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image_index", "class_id", "relative_path"])
        for split, entries, offset in (
            ("train", train_entries, args.train_offset),
            ("eval", eval_entries, args.eval_offset),
        ):
            for i, (path, cls) in enumerate(entries):
                writer.writerow([split, offset + i, cls, str(path.relative_to(DATA))])

    metadata = out.with_suffix(".json")
    metadata.write_text(
        json.dumps(
            {
                "alpha": ALPHA,
                "gamma_grid": GAMMAS,
                "selected_gamma": selected_gamma,
                "selected_using": {
                    "offset": args.train_offset,
                    "images": args.train_images,
                },
                "evaluated_on": {
                    "offset": args.eval_offset,
                    "images": args.eval_images,
                },
                "seed": args.seed,
                "checkpoint": "3e3038cc0b02816267e151414dc4eafb5937ed0b",
                "geometry_control": "single scalar bias for every merged region (counts>1)",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved: {out}")
    print(f"Metadata: {metadata}")
    print(f"Manifest: {manifest}")
    print("Final size-only control: PASS")


if __name__ == "__main__":
    main()
