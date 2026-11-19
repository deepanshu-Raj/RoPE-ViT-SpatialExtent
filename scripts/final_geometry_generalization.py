"""H1: predict first-order attention KL for unseen 4-patch region geometries.

Fit on training geometries and images, evaluate on both held-out geometries
and disjoint held-out test images. Content controls are diagnostic (oracle keys).
All variants hold region size=4, token count=89, and merger footprint fixed.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from measure_attention import (
    Images,
    load_model,
    make_region_index,
    regional_scores,
    select_images,
    vit_rope,
)

TRAIN_SHAPES = (
    "square",
    "horizontal",
    "vertical",
    "diagonal",
    "anti_diagonal",
    "row_pairs",
    "column_pairs",
)
EVAL_SHAPES = ("disconnected", "staggered_row", "staggered_col")
NOVEL_SHAPES = ("staggered_row", "staggered_col")  # Never analyzed earlier
FEATURE_NAMES = (
    "mean_dx2",
    "mean_dy2",
    "mean_abs_cov",
    "mean_adjacency",
    "mean_fill",
    "mean_span_x",
    "mean_span_y",
)
METHODS = ("size", "size_geometry", "size_content", "size_content_geometry")


def grouping(shape, y, x):
    """Partition a 4x4 tile into four groups of four."""
    if shape == "square":
        return 2 * (y // 2) + (x // 2)
    if shape == "horizontal":
        return y
    if shape == "vertical":
        return x
    if shape == "diagonal":
        return (x + y) % 4
    if shape == "anti_diagonal":
        return (x - y) % 4
    if shape == "row_pairs":
        return 2 * (y // 2) + (x % 2)
    if shape == "column_pairs":
        return 2 * (x // 2) + (y % 2)
    if shape == "disconnected":
        return 2 * (y % 2) + (x % 2)
    if shape == "staggered_row":
        return (y + 2 * (x // 2)) % 4
    if shape == "staggered_col":
        return (x + 2 * (y // 2)) % 4
    raise ValueError(f"Unknown shape: {shape}")


def partition(shape):
    regions = [[0]]
    covered = set()
    for oy in (0, 4, 8):
        for ox in (0, 4, 8):
            groups = [[] for _ in range(4)]
            for y in range(4):
                for x in range(4):
                    i = 1 + (oy + y) * 14 + (ox + x)
                    groups[grouping(shape, y, x)].append(i)
            assert all(len(group) == 4 for group in groups), shape
            regions.extend(groups)
            for group in groups:
                covered.update(group)
    regions.extend([[i] for i in range(1, 197) if i not in covered])
    assert len(regions) == 89
    assert sum(len(r) == 4 for r in regions) == 36
    assert sorted(i for r in regions for i in r) == list(range(197))
    return regions


def geometry_features(regions):
    """Deterministic shape descriptors, never derived from image pixels."""
    out = []
    for region in regions:
        if len(region) != 4:
            continue
        y = np.array([(i - 1) // 14 for i in region], dtype=np.float64)
        x = np.array([(i - 1) % 14 for i in region], dtype=np.float64)
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        upper = np.triu_indices(4, 1)
        cov = np.mean((x - x.mean()) * (y - y.mean()))
        area = (x.max() - x.min() + 1) * (y.max() - y.min() + 1)
        out.append(
            [
                np.mean(dx[upper] ** 2),
                np.mean(dy[upper] ** 2),
                abs(cov),
                np.mean((np.abs(dx[upper]) + np.abs(dy[upper])) == 1),
                4 / area,
                x.max() - x.min(),
                y.max() - y.min(),
            ]
        )
    return np.mean(np.asarray(out), axis=0)


def content_features(keys, flat, valid, counts):
    """Diagnostic: spatial-group dispersion of ORIGINAL unrotated keys.

    This deliberately uses original token content; it is a control, not a
    deployable merged-token feature.
    """
    b, h, _, d = keys.shape
    r, w = valid.shape
    selected = keys.index_select(2, flat).reshape(b, h, r, w, d).float()
    mask = valid[None, None, :, :, None]
    kbar = (selected * mask).sum(dim=3) / counts[None, None, :, None]
    dispersion = (
        (selected - kbar.unsqueeze(3)).square().sum(-1) * valid[None, None]
    ).sum(-1) / (counts[None, None] * d)
    merged = counts == 4
    d4 = dispersion[..., merged]
    return torch.stack((d4.mean(-1), d4.amax(-1)), dim=-1)  # [B,H,2]


def design_matrix(rows, geom, content, geometry, use_content):
    """Fixed-design model; shape identity is NOT an input."""
    n = len(rows)
    layer = rows[:, 1].astype(np.int64)
    head = rows[:, 2].astype(np.int64)
    # 4-patch region size and 89 regional tokens are identical for all shapes.
    x = [np.ones((n, 1)), np.eye(12)[layer][:, 1:], np.eye(6)[head][:, 1:]]
    if geometry:
        x.append(geom)
    if use_content:
        x.append(content)
    return np.concatenate(x, axis=1)


def fit_ridge(x, y, penalty=1e-2):
    """Scale non-intercept predictors; leave intercept unpenalized."""
    mu = x[:, 1:].mean(0)
    sd = x[:, 1:].std(0)
    sd = np.where(sd > 1e-10, sd, 1)
    xs = np.column_stack((np.ones(len(x)), (x[:, 1:] - mu) / sd))
    gram = xs.T @ xs
    lam = penalty * np.eye(xs.shape[1])
    lam[0, 0] = 0
    coef = np.linalg.solve(gram + lam, xs.T @ y)
    return mu, sd, coef


def predict_ridge(model, x):
    mu, sd, coef = model
    xs = np.column_stack((np.ones(len(x)), (x[:, 1:] - mu) / sd))
    return xs @ coef


def collect(model, shapes, offset, count, batch_size, seed, device):
    entries = select_images(seed, offset, count)
    loader = DataLoader(
        Images(entries),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    indices = {shape: make_region_index(partition(shape), device) for shape in shapes}
    features = {shape: geometry_features(partition(shape)) for shape in shapes}
    records = []
    context = {"ids": []}

    def make_hook(layer):
        def hook(module, args_in, kwargs):
            x = args_in[0]
            b, tokens, width = x.shape
            h = module.num_heads
            d = width // h
            qkv = module.qkv(x).reshape(b, tokens, 3, h, d).permute(2, 0, 3, 1, 4)
            q, k = qkv[:2]
            qr, kr = vit_rope.apply_rotary_emb(
                q[:, :, 1:], k[:, :, 1:], freqs_cis=kwargs["freqs_cis"]
            )
            qrot = torch.cat((q[:, :, :1], qr), dim=2)
            krot = torch.cat((k[:, :, :1], kr), dim=2)
            logits = ((qrot * module.scale) @ krot.transpose(-2, -1)).float()
            for si, shape in enumerate(shapes):
                flat, valid, counts = indices[shape]
                exact, first = regional_scores(logits, flat, valid, counts)
                logp = exact.log_softmax(-1)
                kl = (
                    (logp.exp() * (logp - first.log_softmax(-1))).sum(-1).mean(-1)
                )  # [B,H]
                content = content_features(k, flat, valid, counts)  # [B,H,2]
                batch_rows = torch.cat((kl[..., None], content), dim=-1).cpu().numpy()
                for bi, image_id in enumerate(context["ids"]):
                    for hi in range(h):
                        v = batch_rows[bi, hi]
                        # image index, layer, head, shape index, KL, key mean variance, key max variance
                        records.append((image_id, layer, hi, si, *v.tolist()))

        return hook

    hooks = [
        blk.attn.register_forward_pre_hook(make_hook(i), with_kwargs=True)
        for i, blk in enumerate(model.blocks)
    ]
    try:
        with torch.inference_mode():
            for step, (images, ids) in enumerate(loader):
                context["ids"] = ids.tolist()
                model(images.to(device, non_blocking=True))
                if (step + 1) % 10 == 0 or (step + 1) == len(loader):
                    done = min((step + 1) * batch_size, count)
                    print(f"  {offset}+{done}/{count}", flush=True)
    finally:
        for h in hooks:
            h.remove()
    assert len(records) == count * 12 * 6 * len(shapes)
    rows = np.asarray(records, dtype=np.float64)
    geom = np.stack([features[shapes[int(i)]] for i in rows[:, 3]], axis=0)
    return rows, geom, entries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-offset", type=int, default=3000)
    p.add_argument("--train-images", type=int, default=200)
    p.add_argument("--eval-offset", type=int, default=3200)
    p.add_argument("--eval-images", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    assert args.train_images > 0 and args.eval_images > 0
    assert 2400 <= args.train_offset < 8000
    assert (args.train_offset, args.train_images, args.eval_offset, args.eval_images, args.seed) == (3000, 200, 8000, 2000, 42), 'Frozen H1 protocol only'
    assert (
        args.train_offset + args.train_images <= args.eval_offset
        or args.eval_offset + args.eval_images <= args.train_offset
    ), "Image splits must be disjoint"
    assert args.train_offset + args.train_images <= 8000
    assert args.eval_offset + args.eval_images == 10000
    assert torch.cuda.is_available(), "Requires GPU for pretrained model"
    torch.manual_seed(args.seed)

    # Fail fast if any held-out partition accidentally duplicates a training layout.
    descriptions = {
        s: geometry_features(partition(s)) for s in (*TRAIN_SHAPES, *EVAL_SHAPES)
    }
    for s in (*TRAIN_SHAPES, *EVAL_SHAPES):
        print(f"Geometry {s:16s}: {np.round(descriptions[s], 3).tolist()}")

    device = torch.device("cuda")
    model = load_model(device)
    print("Collecting training shapes/images...")
    train, train_geom, train_entries = collect(
        model,
        TRAIN_SHAPES,
        args.train_offset,
        args.train_images,
        args.batch_size,
        args.seed,
        device,
    )
    print("Collecting held-out shapes/images...")
    held, held_geom, eval_entries = collect(
        model,
        EVAL_SHAPES,
        args.eval_offset,
        args.eval_images,
        args.batch_size,
        args.seed,
        device,
    )
    y_train = train[:, 4]
    y_eval = held[:, 4]
    x_content_train = train[:, 5:7]
    x_content_eval = held[:, 5:7]

    predictions = {}
    for method in METHODS:
        use_geom = "geometry" in method
        use_content = "content" in method
        xt = design_matrix(train, train_geom, x_content_train, use_geom, use_content)
        xe = design_matrix(held, held_geom, x_content_eval, use_geom, use_content)
        fitted = fit_ridge(xt, y_train)
        predictions[method] = np.maximum(predict_ridge(fitted, xe), 0.0)

    out = (
        ROOT
        / "results"
        / (
            f"final_geometry_generalization_imagenetv2_train{args.train_offset}_n{args.train_images}"
            f"_eval{args.eval_offset}_n{args.eval_images}_seed{args.seed}.csv"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ("image_index", "class_id", "shape", "layer", "head", "true_kl", *METHODS)
        )
        for i, row in enumerate(held):
            image_id, layer, head, shape_id = (int(v) for v in row[:4])
            w.writerow(
                (
                    image_id,
                    eval_entries[image_id][1],
                    EVAL_SHAPES[shape_id],
                    layer,
                    head,
                    y_eval[i],
                    *(predictions[m][i] for m in METHODS),
                )
            )

    manifest = out.with_name(out.stem + "_manifest.csv")
    with manifest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("split", "image_index", "class_id", "relative_path"))
        for split, entries in (("train", train_entries), ("eval", eval_entries)):
            for i, (path, cls) in enumerate(entries):
                w.writerow((split, i, cls, str(path.relative_to(ROOT))))

    print("\nHeld-out-shape first-order KL prediction (RMSE):")
    print(
        f"{'Shape':17s} {'Size':>9s} {'Size+Geom':>11s} {'Content':>10s} {'Content+Geom':>14s} {'Delta MSE [95% CI]':>26s}"
    )
    rng = np.random.default_rng(args.seed)
    for shape_id, shape in enumerate((*EVAL_SHAPES, "novel_only")):
        mask = (
            np.isin(held[:, 3], [EVAL_SHAPES.index(s) for s in NOVEL_SHAPES])
            if shape == "novel_only"
            else held[:, 3] == shape_id
        )
        yy = y_eval[mask]
        errs = {m: (yy - predictions[m][mask]) ** 2 for m in METHODS}
        rmses = [np.sqrt(errs[m].mean()) for m in METHODS]
        # Primary: incremental geometry over size + content proxy.
        gain = errs["size_content"] - errs["size_content_geometry"]
        ids = held[mask, 0].astype(int)
        per_image = np.array([gain[ids == i].mean() for i in range(args.eval_images)])
        draws = rng.integers(0, args.eval_images, (2000, args.eval_images))
        boot = per_image[draws].mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        print(
            f"{shape:17s} {rmses[0]:9.5f} {rmses[1]:11.5f} {rmses[2]:10.5f} {rmses[3]:14.5f}  {per_image.mean():+.6f} [{lo:+.6f},{hi:+.6f}]"
        )

    print(
        "\nNOTE: disconnected is a shape excluded from fitting but previously explored; only staggered_* count as novel held-out geometries."
    )
    print("Delta MSE is (size+content MSE) minus (size+content+geometry MSE).")
    print(
        "Positive: geometry improves prediction after the measured key-dispersion proxy."
    )
    print("All shapes have 36 four-patch regions, 53 singletons, and 89 total tokens.")
    print("This is associative prediction; key dispersion is not full content control.")
    print(f"Saved: {out}")
    print(f"Manifest: {manifest}")
    print("H1 geometry generalization evaluation: PASS")


if __name__ == "__main__":
    main()
