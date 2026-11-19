"""One-block regional-attention oracle diagnostic for merged RoPE-ViT.

At the first compressed block, hold *merged queries* fixed and factorially
compare approximate vs exact original-token regional mass and pooled vs
within-region attention-conditioned values. Then pass all variants through
identical compressed suffix blocks (alpha=0), except the separately reported
full-alpha=0.25 deployment candidate.

The original 197-token K/V tensor is retained ONLY for oracle diagnostics.
This is not a deployable method or a classification-accuracy upper bound.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_region_shapes import SHAPES, partition
from evaluate_merged_inference import (
    complex_features,
    make_config,
    merged_attention,
    merged_forward,
    pool_tokens,
)
from measure_attention import Images, load_model, select_images

METHODS = (
    "approx_mass_pooled_v",
    "exact_mass_pooled_v",
    "approx_mass_conditional_v",
    "exact_mass_conditional_v",
    "full_alpha025",
)


def compressed_start(model, images, merge_layer, config):
    """Exact pretrained prefix and the same mean-pooled residual states as H3."""
    x = model.patch_embed(images)
    x = torch.cat((model.cls_token.expand(len(images), -1, -1), x), dim=1)
    freqs = model.freqs_cis.to(x.device)
    for block in model.blocks[:merge_layer]:
        x = block(x, freqs_cis=freqs)
    assert x.shape[1] == 197
    return x, pool_tokens(x, config)


def first_block_controls(model, original, merged, config, layer):
    """Return projected attention outputs for 4 factorial controls.

    One set of merged queries is used everywhere. 'Exact regional mass'
    uses all original K; 'conditional V' uses softmax within each original
    region, so exact_mass + conditional_v equals dense 197-key cross-attention
    for these merged queries.
    """
    block = model.blocks[layer]
    attn = block.attn
    flat, valid, counts, moments = config
    b, nr, width = merged.shape
    h = attn.num_heads
    d = width // h
    assert nr == len(counts) and original.shape[1] == 197

    x_merged = block.norm1(merged)
    qkv = attn.qkv(x_merged).reshape(b, nr, 3, h, d).permute(2, 0, 3, 1, 4)
    q, k, v_pooled = qkv.unbind(0)
    qc, kc = complex_features(q), complex_features(k)
    first = moments["first"]

    qr = qc * first[None, None]
    kr = kc * first[None, None]
    approx = (torch.view_as_real(qr).flatten(-2) * attn.scale) @ (
        torch.view_as_real(kr).flatten(-2).transpose(-2, -1)
    )
    approx = approx + counts.log()[None, None, None]

    # The source tokens, not the pooled tokens, supply full K and V.
    src = block.norm1(original)
    full_qkv = attn.qkv(src).reshape(b, 197, 3, h, d).permute(2, 0, 3, 1, 4)
    full_k, full_v = full_qkv[1], full_qkv[2]
    phases = torch.cat(
        (torch.ones_like(model.freqs_cis[:1]), model.freqs_cis), dim=0
    ).to(original.device)
    full_kr = complex_features(full_k) * phases[None, None]
    full_scores = (
        torch.view_as_real(qr).flatten(-2) * attn.scale
    ) @ torch.view_as_real(full_kr).flatten(-2).transpose(-2, -1)

    # Exact regional log-mass is logsumexp over the ORIGINAL patch logits.
    rg, region_width = valid.shape
    region_scores = full_scores.index_select(-1, flat).reshape(
        b, h, nr, rg, region_width
    )
    exact = region_scores.masked_fill(~valid[None, None, None], -torch.inf).logsumexp(
        -1
    )

    # Conditional original values for each merged query and region:
    # E[V_j | j in region b, query i]. For exact regional masses,
    # summing those values recovers full 197-key dense cross-attention.
    region_weights = region_scores.masked_fill(
        ~valid[None, None, None], -torch.inf
    ).softmax(-1)
    grouped_v = full_v.index_select(2, flat).reshape(b, h, rg, region_width, d)
    conditional_v = torch.einsum("bhqru,bhrud->bhqrd", region_weights, grouped_v)

    def ordinary_output(scores):
        return scores.softmax(-1) @ v_pooled

    def conditional_output(scores):
        return torch.einsum("bhqr,bhqrd->bhqd", scores.softmax(-1), conditional_v)

    # Dense/oracle algebra check. One-time per invocation: cheap at 89x197.
    direct = full_scores.softmax(-1) @ full_v
    oracle = conditional_output(exact)
    torch.testing.assert_close(oracle, direct, atol=3e-5, rtol=3e-5)

    # Region probability aggregation identity.
    if not getattr(first_block_controls, "_checked_mass", False):
        direct_mass = (
            full_scores.softmax(-1)
            .index_select(-1, flat)
            .reshape(b, h, nr, rg, region_width)
            .masked_fill(~valid[None, None, None], 0)
            .sum(-1)
        )
        torch.testing.assert_close(exact.softmax(-1), direct_mass, atol=3e-6, rtol=3e-5)
        first_block_controls._checked_mass = True
        print("Exact regional mass and conditional-value identities: PASS", flush=True)

    raw = {
        "approx_mass_pooled_v": ordinary_output(approx),
        "exact_mass_pooled_v": ordinary_output(exact),
        "approx_mass_conditional_v": conditional_output(approx),
        "exact_mass_conditional_v": oracle,
    }

    def project(head_values):
        fused = head_values.transpose(1, 2).reshape(b, nr, width)
        return attn.proj_drop(attn.proj(fused))

    outputs = {name: project(t) for name, t in raw.items()}
    errors = {}
    den = (
        outputs["exact_mass_conditional_v"]
        .square()
        .mean(dim=(1, 2))
        .sqrt()
        .clamp_min(1e-8)
    )
    for name, value in outputs.items():
        err = (value - outputs["exact_mass_conditional_v"]).square().mean(
            dim=(1, 2)
        ).sqrt() / den
        errors[name] = err.cpu().numpy()

    return outputs, errors


def finish_suffix(model, merged, attention_out, config, merge_layer):
    """Identical post-attention path: compressed suffix uses alpha=0."""
    block = model.blocks[merge_layer]
    x = merged + block.drop_path(block.gamma_1 * attention_out)
    x = x + block.drop_path(block.gamma_2 * block.mlp(block.norm2(x)))
    for layer in range(merge_layer + 1, len(model.blocks)):
        block = model.blocks[layer]
        att = merged_attention(block.attn, block.norm1(x), config, alpha=0)
        x = x + block.drop_path(block.gamma_1 * att)
        x = x + block.drop_path(block.gamma_2 * block.mlp(block.norm2(x)))
    return model.head(model.norm(x)[:, 0])


def boot_ci(x, indices):
    return np.quantile(x[indices].mean(axis=1), [0.025, 0.975])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-images", type=int, default=16)
    ap.add_argument("--offset", type=int, default=3400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge-layers", nargs="+", type=int, default=[6, 9])
    ap.add_argument(
        "--shapes", nargs="+", choices=SHAPES, default=["square", "disconnected"]
    )
    args = ap.parse_args()
    assert torch.cuda.is_available()
    assert 0 < args.num_images and 0 < args.batch_size
    assert 2400 <= args.offset and args.offset + args.num_images <= 8000, (
        "Development only"
    )
    assert all(0 <= l < 12 for l in args.merge_layers)
    assert len(set(args.merge_layers)) == len(args.merge_layers)
    assert len(set(args.shapes)) == len(args.shapes)
    torch.manual_seed(args.seed)

    model = load_model("cuda")
    entries = select_images(args.seed, args.offset, args.num_images)
    loader = DataLoader(
        Images(entries),
        batch_size=args.batch_size,
        num_workers=2,
        shuffle=False,
        pin_memory=True,
    )
    configs = {
        s: make_config(partition(s), model.freqs_cis, "cuda") for s in args.shapes
    }

    rows = []
    verified = set()
    with torch.inference_mode():
        for step, (images, idx) in enumerate(loader):
            images = images.to("cuda", non_blocking=True)
            local_ids = idx.tolist()
            labels = torch.tensor([entries[i][1] for i in local_ids], device="cuda")
            reference = model(images).argmax(-1)
            for layer in args.merge_layers:
                # The prefix is independent of region shape.
                original, _ = compressed_start(
                    model, images, layer, configs[args.shapes[0]]
                )
                for shape in args.shapes:
                    config = configs[shape]
                    merged = pool_tokens(original, config)
                    att_outputs, errors = first_block_controls(
                        model, original, merged, config, layer
                    )
                    predictions = {}
                    for method, output in att_outputs.items():
                        logits = finish_suffix(model, merged, output, config, layer)
                        predictions[method] = logits.argmax(-1)
                    predictions["full_alpha025"] = merged_forward(
                        model, images, config, layer, alpha=0.25
                    ).argmax(-1)

                    if (layer, shape) not in verified:
                        baseline = merged_forward(model, images, config, layer, alpha=0)
                        actual = finish_suffix(
                            model,
                            merged,
                            att_outputs["approx_mass_pooled_v"],
                            config,
                            layer,
                        )
                        torch.testing.assert_close(
                            actual, baseline, atol=3e-4, rtol=2e-4
                        )
                        print(
                            f"Original H3 alpha=0 path: layer={layer}, shape={shape} PASS"
                        )
                        verified.add((layer, shape))

                    ref_np = reference.eq(labels).cpu().numpy()
                    for method in METHODS:
                        good = predictions[method].eq(labels).cpu().numpy()
                        pred = predictions[method].cpu().numpy()
                        for j, local_id in enumerate(local_ids):
                            rows.append(
                                {
                                    "image_index": args.offset + local_id,
                                    "class_id": entries[local_id][1],
                                    "layer": layer,
                                    "shape": shape,
                                    "method": method,
                                    "reference_correct": int(ref_np[j]),
                                    "correct": int(good[j]),
                                    "prediction": int(pred[j]),
                                    "attention_relative_rms": (
                                        float(errors[method][j])
                                        if method in errors
                                        else float("nan")
                                    ),
                                }
                            )
            done = min((step + 1) * args.batch_size, len(entries))
            if (step + 1) % 5 == 0 or done == len(entries):
                print(f"Processed {done}/{len(entries)}", flush=True)

    out = (
        ROOT
        / "results"
        / (
            f"regional_oracle_imagenetv2_offset{args.offset}_n{len(entries)}_seed{args.seed}.csv"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = out.with_name(out.stem + "_manifest.csv")
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_index", "class_id", "relative_path"])
        for i, (p, cls) in enumerate(entries):
            writer.writerow(
                [
                    args.offset + i,
                    cls,
                    str(
                        p.relative_to(
                            ROOT
                            / "data/imagenetv2/imagenetv2-matched-frequency-format-val"
                        )
                    ),
                ]
            )

    rng = np.random.default_rng(args.seed)
    boot = rng.integers(0, len(entries), size=(2000, len(entries)))
    print(
        "\nH3 regional oracle diagnostic (four controls change only the FIRST compressed block; full_alpha025 changes the full suffix)"
    )
    print("Method key: approximate mass / exact mass; pooled V / conditional full V")
    print(
        "Layer Shape          Method                     Top-1  vs ref (pp) [95% CI]  vs approx (pp) [95% CI]  Attn rel RMS"
    )
    for layer in args.merge_layers:
        for shape in args.shapes:
            relevant = [r for r in rows if r["layer"] == layer and r["shape"] == shape]
            base = {
                r["image_index"]: r["correct"]
                for r in relevant
                if r["method"] == "approx_mass_pooled_v"
            }
            ref = {
                r["image_index"]: r["reference_correct"]
                for r in relevant
                if r["method"] == "approx_mass_pooled_v"
            }
            print(
                f"Reference top-1 (same images): {100 * np.mean(list(ref.values())):.2f}%"
            )
            for method in METHODS:
                subset = sorted(
                    (r for r in relevant if r["method"] == method),
                    key=lambda r: r["image_index"],
                )
                assert len(subset) == len(entries)
                outcome = np.array([r["correct"] for r in subset], dtype=float)
                delta = outcome - np.array(
                    [base[r["image_index"]] for r in subset], dtype=float
                )
                lo, hi = boot_ci(delta, boot) * 100
                ref_delta = outcome - np.array(
                    [ref[r["image_index"]] for r in subset], dtype=float
                )
                lo_ref, hi_ref = boot_ci(ref_delta, boot) * 100
                rms = np.array(
                    [r["attention_relative_rms"] for r in subset], dtype=float
                )
                rms_str = f"{np.nanmean(rms):.4f}" if np.isfinite(rms).any() else "n/a"
                print(
                    f"{layer:5d} {shape:13s} {method:28s} {outcome.mean() * 100:6.2f}% "
                    f"{ref_delta.mean() * 100:+6.2f} [{lo_ref:+.2f},{hi_ref:+.2f}] "
                    f"{delta.mean() * 100:+6.2f} [{lo:+.2f},{hi:+.2f}] {rms_str:>10s}"
                )
    print(f"\nSaved: {out}\nManifest: {manifest}")
    print(
        "Interpretation: exact regional K/V are oracle-only and not a guaranteed accuracy ceiling."
    )
    print("Regional oracle evaluation: PASS")


if __name__ == "__main__":
    main()
