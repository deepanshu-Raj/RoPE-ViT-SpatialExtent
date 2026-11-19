import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_region_shapes import SHAPES, partition
from measure_attention import (
    Images,
    load_model,
    make_region_index,
    select_images,
    vit_rope,
)

from src.ropevit.region_moments import region_moments


def oracle_scores(logits, flat, valid, counts):
    """Exact regional mass, first-order, and second-order scores."""
    b, h, q, _ = logits.shape
    r, width = valid.shape

    values = logits.index_select(-1, flat).reshape(b, h, q, r, width)
    mask = valid[None, None, None]
    n = counts[None, None, None]

    mean = values.masked_fill(~mask, 0).sum(-1) / n
    centered = (values - mean[..., None]).masked_fill(~mask, 0)
    var = centered.square().sum(-1) / n

    exact = values.masked_fill(~mask, -torch.inf).logsumexp(-1)

    first = mean + n.log()
    second = first + 0.5 * var

    return exact, first, second


def geometry_scores(
    q_complex,
    k_complex,
    flat,
    valid,
    counts,
    moments,
    head_dim,
):
    """Fourier-moment approximation using region-averaged keys."""
    b, h, q, f = q_complex.shape
    r, width = valid.shape

    keys = k_complex.index_select(2, flat).reshape(b, h, r, width, f)

    region_keys = (keys * valid[None, None, :, :, None]).sum(3) / counts[
        None, None, :, None
    ]

    coeff = q_complex.conj().unsqueeze(3) * region_keys.unsqueeze(2)

    mean_unscaled = (coeff * moments["first"][None, None, None]).sum(-1).real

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

    var = ((0.5 * (abs_square + square) - mean_unscaled.square()) / head_dim).clamp_min(
        0
    )

    first = counts.log()[None, None, None] + mean_unscaled / math.sqrt(head_dim)

    return first, first + 0.5 * var


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--offset", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert args.num_images > 0
    assert 2400 <= args.offset
    assert args.offset + args.num_images <= 8000, "Development split only"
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
        ],
        dim=0,
    ).to("cuda")

    setup = {}
    for shape in SHAPES:
        regions = partition(shape)
        flat, valid, counts = make_region_index(regions, "cuda")
        moments = region_moments(phases, regions)
        setup[shape] = (flat, valid, counts, moments)

    columns = [
        "image_index",
        "class_id",
        "shape",
        "layer",
        "head",
        "oracle_first_kl",
        "oracle_second_kl",
        "geometry_first_kl",
        "geometry_second_kl",
        "oracle_first_cls_kl",
        "oracle_second_cls_kl",
        "geometry_first_cls_kl",
        "geometry_second_cls_kl",
    ]

    rows = []
    image_means = {s: np.zeros((len(entries), 4)) for s in SHAPES}
    layer_means = {s: np.zeros((12, len(entries), 2)) for s in SHAPES}

    context = {"ids": []}
    checked = set()

    def make_hook(layer):
        def hook(module, args_in, kwargs):
            x = args_in[0]
            b, tokens, c = x.shape
            h = module.num_heads
            d = c // h

            qkv = module.qkv(x).reshape(b, tokens, 3, h, d).permute(2, 0, 3, 1, 4)

            q, k = qkv[:2]

            qr, kr = vit_rope.apply_rotary_emb(
                q[:, :, 1:],
                k[:, :, 1:],
                freqs_cis=kwargs["freqs_cis"],
            )

            q_rot = torch.cat([q[:, :, :1], qr], dim=2)
            k_rot = torch.cat([k[:, :, :1], kr], dim=2)

            logits = ((q_rot * module.scale) @ k_rot.transpose(-2, -1)).float()

            qc = torch.view_as_complex(q_rot.float().reshape(b, h, tokens, -1, 2))
            kc = torch.view_as_complex(k.float().reshape(b, h, tokens, -1, 2))

            for shape, (flat, valid, counts, moments) in setup.items():
                exact, oracle_first, oracle_second = oracle_scores(
                    logits, flat, valid, counts
                )

                geom_first, geom_second = geometry_scores(
                    qc, kc, flat, valid, counts, moments, d
                )

                # Independent singleton identity validation.
                if (layer, shape) not in checked:
                    singleton = counts == 1
                    torch.testing.assert_close(
                        geom_first[..., singleton],
                        exact[..., singleton],
                        atol=2e-4,
                        rtol=2e-5,
                    )
                    checked.add((layer, shape))

                log_ref = exact.log_softmax(-1)
                p_ref = log_ref.exp()

                def kl(scores):
                    return (p_ref * (log_ref - scores.log_softmax(-1))).sum(-1)

                o1, o2, g1, g2 = map(
                    kl,
                    (
                        oracle_first,
                        oracle_second,
                        geom_first,
                        geom_second,
                    ),
                )

                values = (
                    torch.stack(
                        [
                            o1.mean(-1),
                            o2.mean(-1),
                            g1.mean(-1),
                            g2.mean(-1),
                            o1[..., 0],
                            o2[..., 0],
                            g1[..., 0],
                            g2[..., 0],
                        ],
                        dim=-1,
                    )
                    .cpu()
                    .numpy()
                )

                for bi, image_id in enumerate(context["ids"]):
                    for hi in range(h):
                        v = values[bi, hi]

                        rows.append(
                            [
                                image_id,
                                entries[image_id][1],
                                shape,
                                layer,
                                hi,
                                *v.tolist(),
                            ]
                        )

                        image_means[shape][image_id] += v[:4] / (12 * 6)

                        layer_means[shape][layer, image_id] += v[2:4] / 6

        return hook

    handles = [
        block.attn.register_forward_pre_hook(make_hook(layer), with_kwargs=True)
        for layer, block in enumerate(model.blocks)
    ]

    try:
        with torch.inference_mode():
            for step, (images, ids) in enumerate(loader):
                context["ids"] = ids.tolist()
                model(images.to("cuda", non_blocking=True))

                if (step + 1) % 10 == 0 or step + 1 == len(loader):
                    done = min(
                        (step + 1) * args.batch_size,
                        len(entries),
                    )
                    print(
                        f"Processed {done}/{len(entries)}",
                        flush=True,
                    )
    finally:
        for handle in handles:
            handle.remove()

    assert len(rows) == (len(entries) * 12 * 6 * len(SHAPES))

    output = (
        ROOT
        / "results"
        / (
            f"moment_correction_imagenetv2_offset{args.offset}"
            f"_n{args.num_images}_seed{args.seed}.csv"
        )
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)

    # Save deterministic image selection for collaborators.
    manifest = output.with_name(output.stem + "_manifest.csv")
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_index", "class_id", "relative_path"])
        for i, (path, cls) in enumerate(entries):
            writer.writerow(
                [
                    i,
                    cls,
                    str(
                        path.relative_to(
                            ROOT / "data/imagenetv2/"
                            "imagenetv2-matched-frequency-format-val"
                        )
                    ),
                ]
            )

    rng = np.random.default_rng(args.seed)
    bootstrap_indices = rng.integers(
        0,
        len(entries),
        size=(2000, len(entries)),
    )

    print("\nShape           Oracle-1  Oracle-2  Geom-1   Geom-2   Gain [95% CI]")

    for shape in SHAPES:
        data = image_means[shape]
        means = data.mean(axis=0)

        gains = data[:, 2] - data[:, 3]
        boot = gains[bootstrap_indices].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])

        print(
            f"{shape:14s}  "
            f"{means[0]:.5f}   {means[1]:.5f}   "
            f"{means[2]:.5f}  {means[3]:.5f}   "
            f"{gains.mean():+.5f} "
            f"[{lo:+.5f}, {hi:+.5f}]"
        )

    print("\nLayer-wise KL improvement (geometry first - second):")
    print("Layer  " + "  ".join(f"{s:>12s}" for s in SHAPES))

    for layer in range(12):
        improvements = [
            (layer_means[s][layer, :, 0] - layer_means[s][layer, :, 1]).mean()
            for s in SHAPES
        ]
        print(f"{layer:5d}  " + "  ".join(f"{v:+.5f}" for v in improvements))

    print(f"\nSaved: {output}")
    print(f"Manifest: {manifest}")
    print("Moment-correction evaluation: PASS")


if __name__ == "__main__":
    main()
