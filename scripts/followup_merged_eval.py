"""Post-hoc follow-up experiments on UNUSED development images (5200-7999 only).

Two experiments, both end-to-end merged-model top-1:

  clip    Bound-clipped second-order correction. The truncated cumulant term sigma^2/2
          is capped at the provable upper bound of the Jensen gap,
          Delta_R <= sqrt(|R|-1) * sigma_R (paper, Appendix C). It has no tuned constant,
          and is compared with first-order, Fourier alpha=0.25 and size bias gamma=1 on
          the square and disconnected partitions.
  budget  Token budget. m in {9, 18, 27, 36, 49} 2x2 square regions spread evenly over the
          whole 14x14 grid (197 - 3m tokens), first-order merging, merge layers 0..11.

Everything else is unchanged: the merged attention below re-implements
scripts/evaluate_merged_inference.merged_attention (imported helpers, identical maths)
and a gate checks it against the original before any image is evaluated. No existing
file is modified, and test images (8000-9999) are refused.

  python scripts/followup_merged_eval.py --experiment clip   --offset 5200 --num-images 1800
  python scripts/followup_merged_eval.py --experiment budget --offset 5200 --num-images 1800
  python scripts/followup_merged_eval.py --experiment clip --smoke   (synthetic images, no data)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import evaluate_merged_bias_control as ebc  # noqa: E402
import evaluate_merged_inference as emi  # noqa: E402
from compare_region_shapes import partition as matched_partition  # noqa: E402
from measure_attention import Images, load_model, select_images  # noqa: E402

FIRST_UNUSED_DEV = 5200
TEST_START = 8000
METHODS = ("first", "fourier", "clip", "size_bias")
BUDGETS = (9, 18, 27, 36, 49)
ALPHA, GAMMA = 0.25, 1.0


def budget_partition(m: int):
    """m of the 49 2x2 squares tiling the 14x14 grid, evenly spaced in raster order."""
    squares = [[1 + (2 * sy + dy) * 14 + 2 * sx + dx for dy in (0, 1) for dx in (0, 1)]
               for sy in range(7) for sx in range(7)]
    chosen = sorted({int(i) for i in np.round(np.linspace(0, 48, m))})
    assert len(chosen) == m, (m, len(chosen))
    regions = [[0]] + [squares[i] for i in chosen]
    covered = {t for r in regions for t in r}
    regions += [[t] for t in range(1, 197) if t not in covered]
    assert sorted(t for r in regions for t in r) == list(range(197))
    assert len(regions) == 197 - 3 * m
    return regions


def merged_attention(module, x, config, method):
    """Same maths as evaluate_merged_inference.merged_attention, plus 'clip' and 'size_bias'."""
    _, _, counts, moments = config
    b, n, width = x.shape
    heads = module.num_heads
    dim = width // heads
    qkv = module.qkv(x).reshape(b, n, 3, heads, dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(dim=0)
    qc, kc = emi.complex_features(q), emi.complex_features(k)
    first = moments["first"]
    q_rot_c = qc * first[None, None]
    k_rot_c = kc * first[None, None]
    scores = (torch.view_as_real(q_rot_c).flatten(-2) * module.scale) @ torch.view_as_real(
        k_rot_c).flatten(-2).transpose(-2, -1)
    scores = scores + counts.log()[None, None, None, :]
    if method == "size_bias":
        scores = scores + GAMMA * (counts > 1).to(scores.dtype)[None, None, None, :]
    if method in ("fourier", "clip") and n < 197:
        coeff = q_rot_c.conj().unsqueeze(3) * kc.unsqueeze(2)
        mean_unscaled = (coeff * first[None, None, None]).sum(-1).real
        abs_square = torch.einsum("bhqrf,rfg,bhqrg->bhqr", coeff, moments["diff_freq"], coeff.conj()).real
        square = torch.einsum("bhqrf,rfg,bhqrg->bhqr", coeff, moments["sum_freq"], coeff).real
        variance = ((0.5 * (abs_square + square) - mean_unscaled.square()) / dim).clamp_min(0)
        if method == "fourier":
            scores = scores + (0.5 * ALPHA) * variance
        else:  # bound-clipped: min(sigma^2/2, sqrt(|R|-1) * sigma); zero for singletons
            bound = (counts - 1).clamp_min(0).sqrt()[None, None, None, :] * variance.sqrt()
            scores = scores + torch.minimum(0.5 * variance, bound)
    probs = module.attn_drop(scores.softmax(dim=-1))
    output = (probs @ v).transpose(1, 2).reshape(b, n, width)
    return module.proj_drop(module.proj(output))


def merged_forward(model, images, config, merge_layer, method):
    x = model.patch_embed(images)
    x = torch.cat((model.cls_token.expand(images.shape[0], -1, -1), x), dim=1)
    freqs = model.freqs_cis.to(x.device)
    for layer in range(merge_layer):
        x = model.blocks[layer](x, freqs_cis=freqs)
    x = emi.pool_tokens(x, config)
    for layer in range(merge_layer, len(model.blocks)):
        block = model.blocks[layer]
        attention = merged_attention(block.attn, block.norm1(x), config, method)
        x = x + block.drop_path(block.gamma_1 * attention)
        x = x + block.drop_path(block.gamma_2 * block.mlp(block.norm2(x)))
    return model.head(model.norm(x)[:, 0])


def gates(model, configs, device):
    """The re-implementation must reproduce the original code paths before anything runs."""
    g = torch.Generator(device=device).manual_seed(2026)
    x = torch.randn((2, 3, 224, 224), generator=g, device=device)
    sq = configs["square"] if "square" in configs else emi.make_config(matched_partition("square"),
                                                                       model.freqs_cis, device)
    with torch.inference_mode():
        for L in (3, 9):
            checks = {
                "first": emi.merged_forward(model, x, sq, L, 0.0),
                "fourier": emi.merged_forward(model, x, sq, L, ALPHA),
                "size_bias": ebc.merged_forward(model, x, sq, L, "size_bias"),
            }
            for method, reference in checks.items():
                torch.testing.assert_close(merged_forward(model, x, sq, L, method), reference,
                                           atol=3e-4, rtol=2e-4)
            clip = merged_forward(model, x, sq, L, "clip")
            assert torch.isfinite(clip).all()
        singletons = emi.make_config([[i] for i in range(197)], model.freqs_cis, device)
        torch.testing.assert_close(merged_forward(model, x, singletons, 0, "clip"), model(x), atol=3e-4, rtol=2e-4)
    print("Follow-up gates (re-implementation == original; singleton identity): PASS", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--experiment", choices=("clip", "budget"), required=True)
    p.add_argument("--offset", type=int, default=FIRST_UNUSED_DEV)
    p.add_argument("--num-images", type=int, default=1800)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--merge-layers", nargs="+", type=int)
    p.add_argument("--smoke", action="store_true", help="synthetic images, tiny run, output under results/tmp/")
    args = p.parse_args()
    if not args.smoke:
        assert torch.cuda.is_available(), "GPU required"
        assert FIRST_UNUSED_DEV <= args.offset and args.offset + args.num_images <= TEST_START, (
            "follow-ups use only never-used development images 5200-7999")
    layers = args.merge_layers or ([3, 6, 9, 11] if args.experiment == "clip" else [0, 3, 6, 9, 11])
    assert all(0 <= L <= 11 for L in layers)
    device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"

    torch.manual_seed(args.seed)
    model = load_model(device)
    model.freqs_cis = model.freqs_cis.to(device)  # bitwise-identical logits; avoids per-call copy
    if args.experiment == "clip":
        partitions = {s: matched_partition(s) for s in ("square", "disconnected")}
        methods = METHODS
    else:
        partitions = {f"budget{m}": budget_partition(m) for m in BUDGETS}
        methods = ("first",)
    configs = {name: emi.make_config(regs, model.freqs_cis, device) for name, regs in partitions.items()}
    gates(model, configs, device)
    variants = [(L, name, m) for L in layers for name in partitions for m in methods]

    if args.smoke:
        n = 8
        images_all = torch.randn((n, 3, 224, 224), generator=torch.Generator().manual_seed(0))
        labels_all = np.zeros(n, dtype=int)
        batches = [(images_all[i:i + args.batch_size], np.arange(i, min(i + args.batch_size, n)))
                   for i in range(0, n, args.batch_size)]
        out_dir = ROOT / "results" / "tmp"
    else:
        entries = select_images(args.seed, args.offset, args.num_images)
        n = len(entries)
        labels_all = np.array([cls for _, cls in entries])
        loader = torch.utils.data.DataLoader(Images(entries), batch_size=args.batch_size, shuffle=False,
                                             num_workers=2, pin_memory=True)
        batches = ((imgs, ids.numpy()) for imgs, ids in loader)
        out_dir = ROOT / "results"
    out = out_dir / (f"followup_{args.experiment}_imagenetv2_offset{args.offset}_n{n}"
                     f"_layers{'-'.join(map(str, layers))}_seed{args.seed}{'_smoke' if args.smoke else ''}.csv")
    if out.exists() and not args.smoke:
        raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    rows = []
    with torch.inference_mode():
        for step, (images, ids) in enumerate(batches, 1):
            images = images.to(device)
            labels = torch.as_tensor(labels_all[ids], device=device)
            ref = model(images).argmax(-1)
            ref_ok = ref.eq(labels).cpu().numpy()
            for L, name, method in variants:
                pred = merged_forward(model, images, configs[name], L, method).argmax(-1)
                ok = pred.eq(labels).cpu().numpy()
                pred = pred.cpu().numpy()
                tokens = int(configs[name][1].shape[0])
                for k, i in enumerate(ids):
                    rows.append((args.offset + int(i), int(labels_all[i]), L, name, method, tokens,
                                 int(ref_ok[k]), int(ok[k]), int(pred[k])))
            if step % 25 == 0:
                print(f"processed {min(step * args.batch_size, n)}/{n} ({time.time() - started:.0f} s)", flush=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("image_index", "class_id", "merge_layer", "partition", "method", "tokens",
                    "reference_correct", "correct", "prediction"))
        w.writerows(rows)

    df_ref = {}
    for r in rows:
        df_ref[r[0]] = r[6]
    ref_acc = 100 * np.mean(list(df_ref.values()))
    print(f"Reference top-1: {ref_acc:.2f}% (n={n})")
    acc = {}
    for r in rows:
        acc.setdefault((r[2], r[3], r[4]), []).append(r[7])
    for key in sorted(acc):
        print(f"L{key[0]:>2} {key[1]:14s} {key[2]:10s} top-1 {100 * np.mean(acc[key]):6.2f}%")
    print(f"Saved: {out.relative_to(ROOT)}")
    print("Follow-up merged evaluation: PASS")


if __name__ == "__main__":
    main()
