"""Post-hoc attention-fidelity check of the bound-clipped correction (unused dev images only).

Same measurement as scripts/sweep_variance_shrinkage.py, which is imported and left
unchanged: exact regional attention vs approximations, mean-query and CLS-query KL per
image x shape x layer x head. The estimators are:

  a0       first-order (Fourier first moment + log|R|)
  a025     + 0.25 * sigma^2/2            (the frozen H2 method)
  a1       + sigma^2/2                   (unshrunk)
  clip     + min(sigma^2/2, sqrt(|R|-1) * sigma)   (no tuned constant)
  g1       + 1 * [|R| > 1]               (calibrated size-only bias)

  python scripts/followup_clipped_kl.py --offset 7000 --num-images 200
  python scripts/followup_clipped_kl.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from compare_region_shapes import SHAPES, partition  # noqa: E402
from evaluate_moment_correction import geometry_scores, oracle_scores  # noqa: E402
from measure_attention import Images, load_model, make_region_index, select_images, vit_rope  # noqa: E402
from src.ropevit.region_moments import region_moments  # noqa: E402

METHODS = ("a0", "a025", "a1", "clip", "g1")


def estimators(first, correction, counts):
    """Return [..., R, M] scores for METHODS; correction = sigma^2 / 2 (unshrunk)."""
    sigma = (2 * correction).clamp_min(0).sqrt()
    bound = (counts - 1).clamp_min(0).sqrt() * sigma
    size = (counts > 1).to(first.dtype)
    return torch.stack((first, first + 0.25 * correction, first + correction,
                        first + torch.minimum(correction, bound), first + size.expand_as(first)), dim=-1)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--offset", type=int, default=7000)
    p.add_argument("--num-images", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if not args.smoke:
        assert torch.cuda.is_available()
        assert 5200 <= args.offset and args.offset + args.num_images <= 8000, "unused dev images 5200-7999 only"
    device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"

    torch.manual_seed(args.seed)
    model = load_model(device)
    phases = torch.cat([torch.ones_like(model.freqs_cis[:1]), model.freqs_cis]).to(device)
    setup = {}
    for shape in SHAPES:
        regions = partition(shape)
        flat, valid, counts = make_region_index(regions, device)
        setup[shape] = (flat, valid, counts, region_moments(phases, regions))

    if args.smoke:
        n = 4
        data = [(torch.randn((n, 3, 224, 224), generator=torch.Generator().manual_seed(0)), torch.arange(n))]
        classes = [0] * n
        out = ROOT / "results" / "tmp" / "followup_clipped_kl_smoke.csv"
    else:
        entries = select_images(args.seed, args.offset, args.num_images)
        n = len(entries)
        classes = [c for _, c in entries]
        data = torch.utils.data.DataLoader(Images(entries), batch_size=args.batch_size, shuffle=False,
                                           num_workers=2, pin_memory=True)
        out = ROOT / "results" / f"followup_clipped_kl_imagenetv2_offset{args.offset}_n{n}_seed{args.seed}.csv"
        if out.exists():
            raise FileExistsError(f"refusing to overwrite {out}")
    rows, context = [], {"ids": []}
    overall = {s: np.zeros((n, len(METHODS))) for s in SHAPES}

    def make_hook(layer):
        def hook(module, args_in, kwargs):
            x = args_in[0]
            b, t, c = x.shape
            heads = module.num_heads
            hd = c // heads
            qkv = module.qkv(x).reshape(b, t, 3, heads, hd).permute(2, 0, 3, 1, 4)
            q, k = qkv[:2]
            qr, kr = vit_rope.apply_rotary_emb(q[:, :, 1:], k[:, :, 1:], freqs_cis=kwargs["freqs_cis"])
            q_rot = torch.cat((q[:, :, :1], qr), dim=2)
            k_rot = torch.cat((k[:, :, :1], kr), dim=2)
            logits = ((q_rot * module.scale) @ k_rot.transpose(-2, -1)).float()
            qc = torch.view_as_complex(q_rot.float().reshape(b, heads, t, -1, 2))
            kc = torch.view_as_complex(k.float().reshape(b, heads, t, -1, 2))
            for shape, (flat, valid, counts, moments) in setup.items():
                exact, _, _ = oracle_scores(logits, flat, valid, counts)
                first, second = geometry_scores(qc, kc, flat, valid, counts, moments, hd)
                correction = (second - first).clamp_min(0)
                log_ref = exact.log_softmax(-1)
                p_ref = log_ref.exp()
                scores = estimators(first, correction, counts)
                kl = (p_ref[..., None] * (log_ref[..., None] - scores.log_softmax(dim=-2))).sum(dim=-2)
                mean_kl, cls_kl = kl.mean(dim=-2).cpu().numpy(), kl[:, :, 0].cpu().numpy()
                for bi, image_id in enumerate(context["ids"]):
                    for hi in range(heads):
                        rows.append([image_id, classes[image_id], shape, layer, hi,
                                     *mean_kl[bi, hi].tolist(), *cls_kl[bi, hi].tolist()])
                        overall[shape][image_id] += mean_kl[bi, hi] / (12 * heads)
        return hook

    handles = [blk.attn.register_forward_pre_hook(make_hook(i), with_kwargs=True) for i, blk in enumerate(model.blocks)]
    try:
        with torch.inference_mode():
            for step, (images, ids) in enumerate(data, 1):
                context["ids"] = [int(i) for i in ids]
                model(images.to(device))
                if step % 10 == 0:
                    print(f"processed {min(step * args.batch_size, n)}/{n}", flush=True)
    finally:
        for h in handles:
            h.remove()
    assert len(rows) == n * 12 * 6 * len(SHAPES)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_index", "class_id", "shape", "layer", "head",
                    *[f"kl_{m}" for m in METHODS], *[f"cls_kl_{m}" for m in METHODS]])
        for r in rows:
            r[0] = (args.offset if not args.smoke else 0) + r[0]  # global image index
            w.writerow(r)
    print("Mean KL by shape: " + " ".join(METHODS))
    for s in SHAPES:
        print(f"{s:14s} " + " ".join(f"{v:.5f}" for v in overall[s].mean(0)))
    print(f"Saved: {out.relative_to(ROOT)}")
    print("Follow-up clipped KL: PASS")


if __name__ == "__main__":
    main()
