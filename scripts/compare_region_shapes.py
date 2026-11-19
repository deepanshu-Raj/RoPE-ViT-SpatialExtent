import argparse
import csv

import numpy as np
import torch
from measure_attention import (
    ROOT,
    Images,
    load_model,
    make_region_index,
    regional_scores,
    select_images,
    vit_rope,
)
from torch.utils.data import DataLoader

SHAPES = ("square", "horizontal", "vertical", "disconnected")


def partition(shape):
    """Matched-size partitions of a 14x14 patch grid."""
    regions = [[0]]  # CLS remains a singleton.
    covered = set()

    for oy in (0, 4, 8):
        for ox in (0, 4, 8):

            def idx(y, x):
                return 1 + (oy + y) * 14 + ox + x

            if shape == "square":
                groups = [
                    [(y + dy, x + dx) for dy in range(2) for dx in range(2)]
                    for y in (0, 2)
                    for x in (0, 2)
                ]
            elif shape == "horizontal":
                groups = [[(y, x) for x in range(4)] for y in range(4)]
            elif shape == "vertical":
                groups = [[(y, x) for y in range(4)] for x in range(4)]
            elif shape == "disconnected":
                groups = [
                    [(y, x) for y in range(py, 4, 2) for x in range(px, 4, 2)]
                    for py in range(2)
                    for px in range(2)
                ]
            else:
                raise ValueError(shape)

            for group in groups:
                region = [idx(y, x) for y, x in group]
                regions.append(region)
                covered.update(region)

    for token in range(1, 197):
        if token not in covered:
            regions.append([token])

    assert len(regions) == 89
    assert sum(len(r) == 4 for r in regions) == 36
    assert sum(len(r) == 1 for r in regions) == 53
    assert sorted(t for r in regions for t in r) == list(range(197))
    return regions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--offset", type=int, default=2200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert args.num_images > 0
    assert args.offset >= 2200
    assert args.offset + args.num_images <= 10000
    assert torch.cuda.is_available()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    entries = select_images(args.seed, args.offset, args.num_images)
    loader = DataLoader(
        Images(entries),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = load_model(device)
    region_indices = {
        shape: make_region_index(partition(shape), device) for shape in SHAPES
    }

    rows = []
    image_kl = np.zeros((len(entries), len(SHAPES)))
    context = {"ids": []}

    def make_hook(layer):
        def hook(module, args_in, kwargs):
            x = args_in[0]
            b, n, c = x.shape

            qkv = (
                module.qkv(x)
                .reshape(
                    b,
                    n,
                    3,
                    module.num_heads,
                    c // module.num_heads,
                )
                .permute(2, 0, 3, 1, 4)
            )

            q, k = qkv[0], qkv[1]
            qr, kr = vit_rope.apply_rotary_emb(
                q[:, :, 1:],
                k[:, :, 1:],
                freqs_cis=kwargs["freqs_cis"],
            )
            q = torch.cat((q[:, :, :1], qr), dim=2)
            k = torch.cat((k[:, :, :1], kr), dim=2)

            logits = ((q * module.scale) @ k.transpose(-2, -1)).float()

            for si, shape in enumerate(SHAPES):
                exact, first = regional_scores(logits, *region_indices[shape])

                log_ref = exact.log_softmax(-1)
                log_first = first.log_softmax(-1)
                p = log_ref.exp()

                kl = (p * (log_ref - log_first)).sum(-1)

                tv = 0.5 * (p - log_first.exp()).abs().sum(-1)

                gap = exact - first
                gap_mean = (p * gap).sum(-1, keepdim=True)
                half_var = 0.5 * (p * (gap - gap_mean).square()).sum(-1)

                metrics = (
                    torch.stack(
                        [
                            kl.mean(-1),
                            kl[:, :, 0],
                            tv.mean(-1),
                            half_var.mean(-1),
                        ],
                        dim=-1,
                    )
                    .cpu()
                    .tolist()
                )

                for i, image_id in enumerate(context["ids"]):
                    for head, values in enumerate(metrics[i]):
                        rows.append(
                            [
                                image_id,
                                entries[image_id][1],
                                shape,
                                layer,
                                head,
                                *values,
                            ]
                        )
                        image_kl[image_id, si] += values[0] / 72

        return hook

    handles = [
        block.attn.register_forward_pre_hook(make_hook(layer), with_kwargs=True)
        for layer, block in enumerate(model.blocks)
    ]

    try:
        with torch.inference_mode():
            for step, (images, ids) in enumerate(loader):
                context["ids"] = ids.tolist()
                model(images.to(device, non_blocking=True))

                if (step + 1) % 5 == 0:
                    print(
                        f"Processed {min((step + 1) * args.batch_size, len(entries))}"
                        f"/{len(entries)}",
                        flush=True,
                    )
    finally:
        for handle in handles:
            handle.remove()

    assert len(rows) == len(entries) * 12 * 6 * len(SHAPES)

    output = (
        ROOT
        / "results"
        / (
            f"attention_geometry_imagenetv2_offset{args.offset}"
            f"_n{args.num_images}_seed{args.seed}.csv"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_index",
                "class_id",
                "shape",
                "layer",
                "head",
                "kl",
                "cls_kl",
                "tv",
                "half_variance",
            ]
        )
        writer.writerows(rows)

    # Paired bootstrap over images, not heads or queries.
    rng = np.random.default_rng(args.seed)
    print("\nShape | Mean KL | Difference vs square | 95% CI")

    for si, shape in enumerate(SHAPES):
        difference = image_kl[:, si] - image_kl[:, 0]
        samples = rng.integers(0, len(entries), size=(2000, len(entries)))
        boot = difference[samples].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])

        print(
            f"{shape:13s} | {image_kl[:, si].mean():.5f} | "
            f"{difference.mean():+.5f} | [{lo:+.5f}, {hi:+.5f}]"
        )

    print(f"\nSaved: {output}")
    print("Matched-geometry experiment: PASS")


if __name__ == "__main__":
    main()
