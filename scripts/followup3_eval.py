"""Third follow-up job (PREREG-2026-12-02): adaptive merging and model scale.

Development images 5200-7999 only (never test 8000-9999). Nothing existing is modified;
the merged attention is imported from scripts/followup_merged_eval.py (already verified
against the original code), and a gate re-checks it here.

Experiments (merged-model top-1, first-order unless stated):
  adaptive  Content-adaptive (ToMe-style bipartite) merging at merge layer L. Patch tokens
            alternate into sets A and B, each A token is matched to its most similar B token
            by cosine similarity of block-L keys (mean over heads), and the r best-matched A
            tokens merge into their partners (197 - r tokens). A random-matching control uses
            the same procedure with random scores. Compared with fixed evenly spaced 2x2
            squares at the same token count (m = r/3 squares), and the full fixed grid
            m in {9, 18, 27, 36} for the confirmatory contrasts.
  clip      Model-scale replication: square/disconnected x {first, fourier, clip, size_bias}.
  budget    Model-scale replication: m in {9, 18, 27, 36, 49} fixed squares.

  python scripts/followup3_eval.py --experiment adaptive --offset 5200 --num-images 1800
  python scripts/followup3_eval.py --experiment adaptive --offset 7200 --num-images 800   (confirmatory)
  python scripts/followup3_eval.py --experiment clip --model base --offset 5200 --num-images 1800
  python scripts/followup3_eval.py --experiment adaptive --smoke --random-weights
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
import torch.nn.functional as F  # noqa: E402

import evaluate_merged_inference as emi  # noqa: E402
import followup_merged_eval as fme  # noqa: E402
import model_zoo  # noqa: E402
from compare_region_shapes import partition as matched_partition  # noqa: E402
from measure_attention import Images, select_images  # noqa: E402

R_VALUES = (27, 54, 81)          # merges; 170 / 143 / 116 tokens = fixed m = 9 / 18 / 27 squares
ADAPTIVE_LAYERS = (3, 6, 9)
FIXED_BUDGETS = (9, 18, 27, 36)


# ----------------------------------------------------------------------------- partitions
def bipartite_regions(keys: torch.Tensor, r: int, generator: torch.Generator | None = None):
    """ToMe-style single bipartite merge of the 196 patch tokens (CLS kept separate).

    keys: [196, d] patch keys (token t = index + 1). Returns regions as token-id lists.
    If `generator` is given, similarity scores are replaced by random scores (control).
    """
    n = keys.shape[0]
    a_idx = torch.arange(0, n, 2)
    b_idx = torch.arange(1, n, 2)
    if generator is None:
        k = F.normalize(keys.float(), dim=-1)
        scores = k[a_idx] @ k[b_idx].T
    else:
        scores = torch.rand((len(a_idx), len(b_idx)), generator=generator)
    best_val, best_b = scores.max(dim=1)
    order = best_val.argsort(descending=True).cpu()
    best_b = best_b.cpu()
    merged, kept = order[:r].tolist(), order[r:].tolist()
    groups = {b: [int(b_idx[b]) + 1] for b in range(len(b_idx))}
    for a in merged:
        groups[int(best_b[a])].append(int(a_idx[a]) + 1)
    regions = [[0]] + [sorted(g) for g in groups.values()] + [[int(a_idx[a]) + 1] for a in kept]
    assert len(regions) == 197 - r
    assert sorted(t for reg in regions for t in reg) == list(range(197))
    return regions


# ----------------------------------------------------------------------------- forward pieces
def prefix(model, images, L):
    x = model.patch_embed(images)
    x = torch.cat((model.cls_token.expand(images.shape[0], -1, -1), x), dim=1)
    freqs = model.freqs_cis.to(x.device)
    for layer in range(L):
        x = model.blocks[layer](x, freqs_cis=freqs)
    return x


def block_keys(model, x, L):
    """Mean-over-heads unrotated keys of block L for the patch tokens: [B, 196, head_dim]."""
    attn = model.blocks[L].attn
    b, n, c = x.shape
    qkv = attn.qkv(model.blocks[L].norm1(x)).reshape(b, n, 3, attn.num_heads, c // attn.num_heads)
    return qkv[:, 1:, 1].mean(dim=2)


def suffix(model, x, config, L, method="first"):
    x = emi.pool_tokens(x, config)
    for layer in range(L, len(model.blocks)):
        block = model.blocks[layer]
        attention = fme.merged_attention(block.attn, block.norm1(x), config, method)
        x = x + block.drop_path(block.gamma_1 * attention)
        x = x + block.drop_path(block.gamma_2 * block.mlp(block.norm2(x)))
    return model.head(model.norm(x)[:, 0])


def gates(model, device):
    fme.gates(model, {}, device)  # re-implemented attention == original code paths
    g = torch.Generator(device=device).manual_seed(2026)
    x = torch.randn((2, 3, 224, 224), generator=g, device=device)
    sq = emi.make_config(matched_partition("square"), model.freqs_cis, device)
    with torch.inference_mode():
        for L in (3, 6):
            torch.testing.assert_close(suffix(model, prefix(model, x, L), sq, L),
                                       fme.merged_forward(model, x, sq, L, "first"), atol=3e-4, rtol=2e-4)
        keys = block_keys(model, prefix(model, x[:1], 6), 6)[0]
        regs = bipartite_regions(keys, 54)
        cfg = emi.make_config(regs, model.freqs_cis, device)
        out = suffix(model, prefix(model, x[:1], 6), cfg, 6)
        assert out.shape == (1, 1000) and torch.isfinite(out).all()
    print("Follow-up-3 gates (prefix/suffix split == merged_forward; adaptive partition valid): PASS", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--experiment", choices=("adaptive", "clip", "budget"), required=True)
    p.add_argument("--model", choices=tuple(model_zoo.MODELS), default="small")
    p.add_argument("--offset", type=int, default=5200)
    p.add_argument("--num-images", type=int, default=1800)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="synthetic images; output under results/tmp/")
    p.add_argument("--random-weights", action="store_true", help="smoke tests only")
    args = p.parse_args()
    if not args.smoke:
        assert torch.cuda.is_available(), "GPU required"
        assert not args.random_weights
        assert 5200 <= args.offset and args.offset + args.num_images <= 8000, "dev images 5200-7999 only"
    device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"
    torch.manual_seed(args.seed)
    model = model_zoo.load(args.model, device, random_weights=args.random_weights)
    model.freqs_cis = model.freqs_cis.to(device)
    depth = len(model.blocks)
    gates(model, device)

    if args.experiment == "adaptive":
        layers = ADAPTIVE_LAYERS if depth == 12 else tuple(2 * L for L in ADAPTIVE_LAYERS)
        fixed = {f"fixed{m}": fme.budget_partition(m) for m in FIXED_BUDGETS}
        fixed_variants = [(L, name, "first") for L in (*layers, 9 if depth == 12 else 18) for name in fixed]
        fixed_variants = sorted(set(fixed_variants))
    elif args.experiment == "clip":
        layers = model_zoo.DEFAULT_LAYERS[args.model]
        fixed = {s: matched_partition(s) for s in ("square", "disconnected")}
        fixed_variants = [(L, s, m) for L in layers for s in fixed for m in fme.METHODS]
    else:
        layers = [0, *model_zoo.DEFAULT_LAYERS[args.model]]
        fixed = {f"budget{m}": fme.budget_partition(m) for m in fme.BUDGETS}
        fixed_variants = [(L, s, "first") for L in layers for s in fixed]
    configs = {name: emi.make_config(regs, model.freqs_cis, device) for name, regs in fixed.items()}

    if args.smoke:
        n = 4
        gen = torch.Generator().manual_seed(0)
        images_all = torch.randn((n, 3, 224, 224), generator=gen)
        labels_all = np.zeros(n, dtype=int)
        batches = [(images_all[i:i + args.batch_size], np.arange(i, min(i + args.batch_size, n)))
                   for i in range(0, n, args.batch_size)]
        out_dir = ROOT / "results" / "tmp"
    else:
        entries = select_images(args.seed, args.offset, args.num_images)
        n = len(entries)
        labels_all = np.array([c for _, c in entries])
        loader = torch.utils.data.DataLoader(Images(entries), batch_size=args.batch_size, shuffle=False,
                                             num_workers=2, pin_memory=True)
        batches = ((imgs, ids.numpy()) for imgs, ids in loader)
        out_dir = ROOT / "results"
    out = out_dir / (f"followup3_{args.experiment}_{args.model}_imagenetv2_offset{args.offset}_n{n}"
                     f"_seed{args.seed}{'_smoke' if args.smoke else ''}.csv")
    if out.exists() and not args.smoke:
        raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows, started = [], time.time()
    with torch.inference_mode():
        for step, (images, ids) in enumerate(batches, 1):
            images = images.to(device)
            labels = torch.as_tensor(labels_all[ids], device=device)
            ref_ok = model(images).argmax(-1).eq(labels).cpu().numpy()

            def record(L, name, method, tokens, pred, k=None):
                pred = pred.cpu().numpy()
                ok = (pred == labels.cpu().numpy()[k] if k is not None else pred == labels.cpu().numpy())
                idx = [k] if k is not None else range(len(ids))
                for j, kk in enumerate(idx):
                    i = ids[kk]
                    rows.append((args.offset + int(i), int(labels_all[i]), L, name, method, tokens,
                                 int(ref_ok[kk]), int(np.atleast_1d(ok)[j]), int(np.atleast_1d(pred)[j])))

            for L, name, method in fixed_variants:
                pred = fme.merged_forward(model, images, configs[name], L, method).argmax(-1)
                record(L, name, method, int(configs[name][1].shape[0]), pred)

            if args.experiment == "adaptive":
                for L in layers:
                    xs = prefix(model, images, L)
                    keys = block_keys(model, xs, L)
                    for k in range(len(ids)):
                        image_index = args.offset + int(ids[k])
                        for r in R_VALUES:
                            for kind in ("adaptive", "random"):
                                gen = None
                                if kind == "random":
                                    gen = torch.Generator().manual_seed(args.seed * 1_000_003 + image_index * 7 + r)
                                regs = bipartite_regions(keys[k], r, gen)
                                cfg = emi.make_config(regs, model.freqs_cis, device)
                                pred = suffix(model, xs[k:k + 1], cfg, L).argmax(-1)
                                record(L, f"{kind}{r}", "first", 197 - r, pred, k)
            if step % 25 == 0:
                print(f"processed {min(step * args.batch_size, n)}/{n} ({time.time() - started:.0f} s)", flush=True)

    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("image_index", "class_id", "merge_layer", "partition", "method", "tokens",
                    "reference_correct", "correct", "prediction"))
        w.writerows(rows)
    ref = {r[0]: r[6] for r in rows}
    print(f"Model {args.model}; reference top-1: {100 * np.mean(list(ref.values())):.2f}% (n={n})")
    acc = {}
    for r in rows:
        acc.setdefault((r[2], r[3], r[4]), []).append(r[7])
    for key in sorted(acc):
        print(f"L{key[0]:>2} {key[1]:14s} {key[2]:10s} top-1 {100 * np.mean(acc[key]):6.2f}%")
    print(f"Saved: {out.relative_to(ROOT)}")
    print("Follow-up-3 evaluation: PASS")


if __name__ == "__main__":
    main()
