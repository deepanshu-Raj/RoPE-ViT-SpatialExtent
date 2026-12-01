"""Pinned axial RoPE-ViT checkpoints for the follow-up scale experiments.

The small model is loaded exactly as in scripts/measure_attention.load_model. Base and
large use the same loading procedure with their own pinned Hugging Face revisions; all
three share head dimension 64 and the 14x14 patch grid, so the merging code is unchanged.

Download once on a machine with internet (e.g. the cluster login node):
  python scripts/model_zoo.py --download base large
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MODELS = {
    "small": ("naver-ai/rope_axial_deit_small_patch16_LS", "3e3038cc0b02816267e151414dc4eafb5937ed0b",
              "rope_axial_deit_small_patch16_LS", 12),
    "base": ("naver-ai/rope_axial_deit_base_patch16_LS", "626a2a56f288af415a3c5201ac132547ed721a09",
             "rope_axial_deit_base_patch16_LS", 12),
    "large": ("naver-ai/rope_axial_deit_large_patch16_LS", "9b93d8a9ddcad1b1a6b2b89b2105919e0af6203c",
              "rope_axial_deit_large_patch16_LS", 24),
}
# Merge layers at matching relative depths (about 1/4, 1/2, 3/4 and the second-to-last block).
DEFAULT_LAYERS = {"small": [3, 6, 9, 11], "base": [3, 6, 9, 11], "large": [6, 12, 18, 22]}


def checkpoint_path(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    repo, rev, _, _ = MODELS[name]
    return Path(hf_hub_download(repo_id=repo, filename="pytorch_model.bin", revision=rev,
                                cache_dir=str(ROOT / ".cache/huggingface/hub"), local_files_only=True))


def available(name: str) -> bool:
    try:
        return checkpoint_path(name).is_file()
    except Exception:
        return False


def load(name: str, device, random_weights: bool = False):
    import torch
    from measure_attention import load_model, vit_rope

    if name == "small" and not random_weights:
        return load_model(device)  # identical to the frozen experiments
    _, _, ctor, depth = MODELS[name]
    model = getattr(vit_rope, ctor)(pretrained=False)
    if not random_weights:
        state = torch.load(checkpoint_path(name), map_location="cpu", weights_only=True)
        state = state.get("model", state)
        state.pop("freqs_t_x", None)
        state.pop("freqs_t_y", None)
        model.load_state_dict(state, strict=True)
    assert len(model.blocks) == depth
    assert model.embed_dim // model.blocks[0].attn.num_heads == 64
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--download", nargs="+", choices=list(MODELS), required=True)
    args = p.parse_args()
    from huggingface_hub import hf_hub_download

    for name in args.download:
        repo, rev, _, _ = MODELS[name]
        path = hf_hub_download(repo_id=repo, filename="pytorch_model.bin", revision=rev,
                               cache_dir=str(ROOT / ".cache/huggingface/hub"))
        print(f"{name}: {Path(path).stat().st_size / 1e6:.0f} MB at revision {rev[:12]}")


if __name__ == "__main__":
    main()
