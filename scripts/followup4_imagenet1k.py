"""Fourth follow-up (PREREG-2026-12-03): a second dataset, ImageNet-1k validation.

Data: data/imagenet1k/val/<label>/ (prepared by scripts/prepare_imagenet1k_val.py). The
images are ordered by a seeded, class-balanced shuffle (the same algorithm as
measure_attention.select_images, with 50 images per class) and split by position:
  0-9999       confirmatory merged-model contrasts (n=10,000, 10 per class)
  10000-10499  attention-KL replication (n=500)
  all 50,000   uncompressed-accuracy reproduction (baseline)
ImageNetV2 and its frozen test split are not used. Every computation reuses already-verified
code (followup_merged_eval, followup3_eval, followup_clipped_kl), and the gates re-check it.

  python scripts/followup4_imagenet1k.py --experiment baseline --model small
  python scripts/followup4_imagenet1k.py --experiment confirm
  python scripts/followup4_imagenet1k.py --experiment kl
  python scripts/followup4_imagenet1k.py --experiment confirm --smoke   (synthetic images)
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import evaluate_merged_inference as emi  # noqa: E402
import followup3_eval as f3  # noqa: E402
import followup_merged_eval as fme  # noqa: E402
import model_zoo  # noqa: E402
from compare_region_shapes import SHAPES, partition as matched_partition  # noqa: E402
from evaluate_moment_correction import geometry_scores, oracle_scores  # noqa: E402
from followup_clipped_kl import METHODS as KL_METHODS, estimators  # noqa: E402
from measure_attention import Images, make_region_index, vit_rope  # noqa: E402
from src.ropevit.region_moments import region_moments  # noqa: E402

DATA = ROOT / "data" / "imagenet1k" / "val"
SPLITS = {"confirm": (0, 10000), "kl": (10000, 500), "baseline": (0, 50000)}


def select_in1k(seed: int, offset: int, count: int):
    """Class-balanced seeded order over ImageNet-1k val (mirrors measure_attention.select_images)."""
    rng = random.Random(seed)
    classes = list(range(1000))
    rng.shuffle(classes)
    by_class = {}
    for cls in classes:
        files = sorted(p for p in (DATA / str(cls)).iterdir() if p.is_file())
        assert len(files) == 50, f"expected 50 images for class {cls}, found {len(files)}"
        rng.shuffle(files)
        by_class[cls] = files
    entries = [(by_class[c][i], c) for i in range(50) for c in classes]
    return entries[offset:offset + count]


def loader(entries, batch_size):
    return torch.utils.data.DataLoader(Images(entries), batch_size=batch_size, shuffle=False, num_workers=4,
                                       pin_memory=True)


def run_baseline(model, entries, device, out, batch_size):
    rows = []
    with torch.inference_mode():
        for imgs, ids in loader(entries, batch_size):
            pred = model(imgs.to(device, non_blocking=True)).argmax(-1).cpu().numpy()
            for k, i in enumerate(ids.numpy()):
                rows.append((int(i), entries[i][1], int(pred[k]), int(pred[k] == entries[i][1])))
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("position", "class_id", "prediction", "correct"))
        w.writerows(rows)
    print(f"Uncompressed top-1: {100 * np.mean([r[3] for r in rows]):.2f}% (n={len(rows)})")


def run_confirm(model, batches, labels_all, offset, device, out):
    sq = emi.make_config(matched_partition("square"), model.freqs_cis, device)
    fixed = {"fixed18": emi.make_config(fme.budget_partition(18), model.freqs_cis, device),
             "fixed36": emi.make_config(fme.budget_partition(36), model.freqs_cis, device)}
    batched = [(6, "fixed18", "first", fixed["fixed18"]), (9, "fixed36", "first", fixed["fixed36"]),
               (9, "square", "first", sq), (9, "square", "fourier", sq), (9, "square", "size_bias", sq)]
    rows = []
    with torch.inference_mode():
        for step, (images, ids) in enumerate(batches, 1):
            images = images.to(device)
            labels = labels_all[ids]
            ref_ok = (model(images).argmax(-1).cpu().numpy() == labels)

            def add(L, name, method, pred, idx):
                for j, k in enumerate(idx):
                    rows.append((offset + int(ids[k]), int(labels[k]), L, name, method, int(ref_ok[k]),
                                 int(pred[j] == labels[k]), int(pred[j])))

            for L, name, method, cfg in batched:
                add(L, name, method, fme.merged_forward(model, images, cfg, L, method).argmax(-1).cpu().numpy(),
                    range(len(ids)))
            xs = f3.prefix(model, images, 6)
            keys = f3.block_keys(model, xs, 6)
            for k in range(len(ids)):
                pos = offset + int(ids[k])
                for kind in ("adaptive", "random"):
                    gen = torch.Generator().manual_seed(42 * 1_000_003 + pos * 7 + 54) if kind == "random" else None
                    cfg = emi.make_config(f3.bipartite_regions(keys[k], 54, gen), model.freqs_cis, device)
                    add(6, f"{kind}54", "first", f3.suffix(model, xs[k:k + 1], cfg, 6).argmax(-1).cpu().numpy(), [k])
            if step % 50 == 0:
                print(f"processed {len(rows) // 7} images", flush=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("position", "class_id", "merge_layer", "partition", "method", "reference_correct", "correct",
                    "prediction"))
        w.writerows(rows)
    acc = {}
    for r in rows:
        acc.setdefault((r[2], r[3], r[4]), []).append(r[6])
    print(f"Uncompressed top-1: {100 * np.mean([r[5] for r in rows if r[3] == 'fixed18']):.2f}%")
    for key in sorted(acc):
        print(f"L{key[0]} {key[1]:10s} {key[2]:10s} {100 * np.mean(acc[key]):6.2f}%")


def run_kl(model, batches, classes, offset, device, out):
    phases = torch.cat([torch.ones_like(model.freqs_cis[:1]), model.freqs_cis]).to(device)
    setup = {}
    for shape in SHAPES:
        regions = matched_partition(shape)
        flat, valid, counts = make_region_index(regions, device)
        setup[shape] = (flat, valid, counts, region_moments(phases, regions))
    rows, context = [], {"ids": []}

    def make_hook(layer):
        def hook(module, args_in, kwargs):
            x = args_in[0]
            b, t, c = x.shape
            hd = c // module.num_heads
            qkv = module.qkv(x).reshape(b, t, 3, module.num_heads, hd).permute(2, 0, 3, 1, 4)
            q, k = qkv[:2]
            qr, kr = vit_rope.apply_rotary_emb(q[:, :, 1:], k[:, :, 1:], freqs_cis=kwargs["freqs_cis"])
            q_rot, k_rot = torch.cat((q[:, :, :1], qr), dim=2), torch.cat((k[:, :, :1], kr), dim=2)
            logits = ((q_rot * module.scale) @ k_rot.transpose(-2, -1)).float()
            qc = torch.view_as_complex(q_rot.float().reshape(b, module.num_heads, t, -1, 2))
            kc = torch.view_as_complex(k.float().reshape(b, module.num_heads, t, -1, 2))
            for shape, (flat, valid, counts, moments) in setup.items():
                exact, _, _ = oracle_scores(logits, flat, valid, counts)
                first, second = geometry_scores(qc, kc, flat, valid, counts, moments, hd)
                log_ref = exact.log_softmax(-1)
                kl = (log_ref.exp()[..., None] * (log_ref[..., None] - estimators(
                    first, (second - first).clamp_min(0), counts).log_softmax(dim=-2))).sum(dim=-2)
                mean_kl, cls_kl = kl.mean(dim=-2).cpu().numpy(), kl[:, :, 0].cpu().numpy()
                for bi, i in enumerate(context["ids"]):
                    for hi in range(module.num_heads):
                        rows.append([offset + i, classes[i], shape, layer, hi, *mean_kl[bi, hi].tolist(),
                                     *cls_kl[bi, hi].tolist()])
        return hook

    handles = [blk.attn.register_forward_pre_hook(make_hook(i), with_kwargs=True) for i, blk in enumerate(model.blocks)]
    try:
        with torch.inference_mode():
            for images, ids in batches:
                context["ids"] = [int(i) for i in ids]
                model(images.to(device))
    finally:
        for h in handles:
            h.remove()
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "class_id", "shape", "layer", "head", *[f"kl_{m}" for m in KL_METHODS],
                    *[f"cls_kl_{m}" for m in KL_METHODS]])
        w.writerows(rows)
    print(f"KL rows: {len(rows)}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--experiment", choices=("baseline", "confirm", "kl"), required=True)
    p.add_argument("--model", choices=tuple(model_zoo.MODELS), default="small")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--random-weights", action="store_true")
    args = p.parse_args()
    if args.experiment != "baseline" and args.model != "small":
        p.error("confirm and kl use the small model")
    if not args.smoke:
        assert torch.cuda.is_available() and not args.random_weights
    device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"
    torch.manual_seed(args.seed)
    model = model_zoo.load(args.model, device, random_weights=args.random_weights)
    model.freqs_cis = model.freqs_cis.to(device)
    if args.experiment == "confirm":
        f3.gates(model, device)
    offset, count = SPLITS[args.experiment]
    bs = args.batch_size or {"baseline": 64, "confirm": 4, "kl": 4}[args.experiment]
    tag = f"_{args.model}" if args.experiment == "baseline" else ""
    if args.smoke:
        n = 4
        entries = None
        images = torch.randn((n, 3, 224, 224), generator=torch.Generator().manual_seed(0))
        labels = np.zeros(n, dtype=int)
        batches = [(images[i:i + 2], np.arange(i, min(i + 2, n))) for i in range(0, n, 2)]
        out = ROOT / "results" / "tmp" / f"followup4_{args.experiment}{tag}_smoke.csv"
    else:
        entries = select_in1k(args.seed, offset, count)
        labels = np.array([c for _, c in entries])
        batches = ((imgs, ids.numpy()) for imgs, ids in loader(entries, bs))
        out = ROOT / "results" / f"followup4_{args.experiment}{tag}_imagenet1kval_pos{offset}_n{len(entries)}_seed{args.seed}.csv"
        if out.exists():
            raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.experiment == "baseline":
        if args.smoke:
            entries = [(None, 0)] * 4
            rows = [(i, 0, int(model(images[i:i + 1].to(device)).argmax()), 0) for i in range(4)]
            with out.open("w", newline="") as f:
                csv.writer(f).writerows([("position", "class_id", "prediction", "correct"), *rows])
        else:
            run_baseline(model, entries, device, out, bs)
    elif args.experiment == "confirm":
        run_confirm(model, batches, labels, offset, device, out)
    else:
        run_kl(model, batches, list(labels), offset, device, out)
    print(f"Saved: {out.relative_to(ROOT)} ({time.time() - started:.0f} s)")
    print("Follow-up-4 ImageNet-1k: PASS")


if __name__ == "__main__":
    main()
