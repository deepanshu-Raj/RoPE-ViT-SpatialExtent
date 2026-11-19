import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".cache/upstream/rope-vit"))

from models import vit_rope

MODEL_ID = "naver-ai/rope_axial_deit_small_patch16_LS"

checkpoint_path = hf_hub_download(
    repo_id=MODEL_ID,
    filename="pytorch_model.bin",
    revision="3e3038cc0b02816267e151414dc4eafb5937ed0b",
    local_files_only=True,
)

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

state = checkpoint["model"]
state.pop("freqs_t_x", None)
state.pop("freqs_t_y", None)

model = vit_rope.rope_axial_deit_small_patch16_LS(pretrained=False)
model.load_state_dict(state, strict=True)

model = model.cuda().eval()

with torch.inference_mode():
    x = torch.randn(1, 3, 224, 224, device="cuda")
    logits = model(x)

assert logits.shape == (1, 1000)
assert torch.isfinite(logits).all()

print("Model:", MODEL_ID)
print("Layers:", len(model.blocks))
print("Heads:", model.num_heads)
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Output shape:", tuple(logits.shape))
print("Checkpoint loading and inference: PASS")
