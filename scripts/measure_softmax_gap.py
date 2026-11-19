import json
import math
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".cache/upstream/rope-vit"))

from models import vit_rope

MODEL_ID = "naver-ai/rope_axial_deit_small_patch16_LS"
REVISION = "3e3038cc0b02816267e151414dc4eafb5937ed0b"


def mixed_partition(side=14):
    """Deterministic mixed 1x1, 2x2, and 4x4 key regions."""
    regions = [[0]]  # Keep CLS as a singleton.

    for oy in range(0, side, 4):
        for ox in range(0, side, 4):
            height = min(4, side - oy)
            width = min(4, side - ox)

            if height == width == 4 and (oy // 4 + ox // 4) % 3 == 0:
                regions.append(
                    [
                        1 + y * side + x
                        for y in range(oy, oy + 4)
                        for x in range(ox, ox + 4)
                    ]
                )
                continue

            for y in range(oy, oy + height, 2):
                for x in range(ox, ox + width, 2):
                    indices = [
                        1 + yy * side + xx
                        for yy in range(y, min(y + 2, oy + height))
                        for xx in range(x, min(x + 2, ox + width))
                    ]

                    if (y // 2 + x // 2) % 3 == 0:
                        regions.extend([[idx] for idx in indices])
                    else:
                        regions.append(indices)

    assert sorted(i for region in regions for i in region) == list(
        range(1 + side * side)
    )
    return regions


def regional_logits(logits, regions):
    exact = []
    first_order = []

    for region in regions:
        scores = logits[..., region]
        exact.append(torch.logsumexp(scores, dim=-1))
        first_order.append(scores.mean(dim=-1) + math.log(len(region)))

    return torch.stack(exact, -1), torch.stack(first_order, -1)


def measure(logits, regions):
    exact, first = regional_logits(logits, regions)

    log_ref = exact.log_softmax(dim=-1)
    log_first = first.log_softmax(dim=-1)

    p_ref = log_ref.exp()
    p_first = log_first.exp()

    gap = exact - first

    kl = (p_ref * (log_ref - log_first)).sum(dim=-1)
    tv = 0.5 * (p_ref - p_first).abs().sum(dim=-1)

    weighted_mean = (p_ref * gap).sum(dim=-1, keepdim=True)
    half_variance = 0.5 * (p_ref * (gap - weighted_mean).square()).sum(dim=-1)

    # Exact regional mass must equal summed original probabilities.
    original = logits.softmax(dim=-1)
    aggregated = torch.stack(
        [original[..., region].sum(dim=-1) for region in regions],
        dim=-1,
    )

    aggregation_error = (aggregated - p_ref).abs().max().item()

    assert aggregation_error < 2e-6
    assert gap.min().item() > -1e-5
    assert torch.isfinite(kl).all()

    return {
        "regions": len(regions),
        "region_sizes": {str(n): sum(len(r) == n for r in regions) for n in [1, 4, 16]},
        "gap_mean": gap.mean().item(),
        "gap_max": gap.max().item(),
        "kl_mean": kl.mean().item(),
        "kl_cls": kl[..., 0].mean().item(),
        "tv_mean": tv.mean().item(),
        "half_variance_mean": half_variance.mean().item(),
        "aggregation_error": aggregation_error,
    }


def main():
    torch.manual_seed(42)
    assert torch.cuda.is_available()

    path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="pytorch_model.bin",
        revision=REVISION,
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
        local_files_only=True,
    )

    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    state.pop("freqs_t_x", None)
    state.pop("freqs_t_y", None)

    model = vit_rope.rope_axial_deit_small_patch16_LS(pretrained=False)
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval()

    captured = {}

    def hook(module, args, kwargs):
        x = args[0]
        freqs = kwargs["freqs_cis"]
        batch, tokens, channels = x.shape

        qkv = (
            module.qkv(x)
            .reshape(batch, tokens, 3, module.num_heads, channels // module.num_heads)
            .permute(2, 0, 3, 1, 4)
        )

        q, k, _ = qkv.unbind(0)

        q_patch, k_patch = vit_rope.apply_rotary_emb(
            q[:, :, 1:], k[:, :, 1:], freqs_cis=freqs
        )

        q = torch.cat([q[:, :, :1], q_patch], dim=2)
        k = torch.cat([k[:, :, :1], k_patch], dim=2)

        captured["logits"] = ((q * module.scale) @ k.transpose(-2, -1)).detach().float()

    handle = model.blocks[0].attn.register_forward_pre_hook(hook, with_kwargs=True)

    with torch.inference_mode():
        image = torch.randn(1, 3, 224, 224, device="cuda")
        model(image)

    handle.remove()

    logits = captured["logits"]
    assert logits.shape == (1, 6, 197, 197)

    # Singleton identity: no approximation error.
    singleton = [[i] for i in range(197)]
    exact, first = regional_logits(logits, singleton)
    assert torch.allclose(exact, first, atol=1e-6, rtol=0)

    results = measure(logits, mixed_partition())

    output = ROOT / "results/softmax_gap_synthetic.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")

    print(json.dumps(results, indent=2))
    print("Singleton identity: PASS")
    print("Regional mass aggregation: PASS")


if __name__ == "__main__":
    main()
