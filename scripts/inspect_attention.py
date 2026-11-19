import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".cache/upstream/rope-vit"))

from models import vit_rope

MODEL_ID = "naver-ai/rope_axial_deit_small_patch16_LS"

# Load verified reference model.
path = hf_hub_download(
    repo_id=MODEL_ID,
    filename="pytorch_model.bin",
    revision="3e3038cc0b02816267e151414dc4eafb5937ed0b",
    local_files_only=True,
)
state = torch.load(path, map_location="cpu", weights_only=True)["model"]

state.pop("freqs_t_x", None)
state.pop("freqs_t_y", None)

model = vit_rope.rope_axial_deit_small_patch16_LS(pretrained=False)
model.load_state_dict(state, strict=True)
model = model.cuda().eval()

captured = {}


def capture_inputs(module, args, kwargs):
    x = args[0]
    freqs = kwargs["freqs_cis"]
    batch, tokens, channels = x.shape

    qkv = (
        module.qkv(x)
        .reshape(batch, tokens, 3, module.num_heads, channels // module.num_heads)
        .permute(2, 0, 3, 1, 4)
    )

    q, k, v = qkv.unbind(0)

    # The CLS token (index 0) does not receive RoPE.
    q_patch, k_patch = vit_rope.apply_rotary_emb(
        q[:, :, 1:], k[:, :, 1:], freqs_cis=freqs
    )
    q = torch.cat([q[:, :, :1], q_patch], dim=2)
    k = torch.cat([k[:, :, :1], k_patch], dim=2)

    logits = (q * module.scale) @ k.transpose(-2, -1)
    probabilities = logits.softmax(dim=-1)

    reconstructed = module.proj_drop(
        module.proj(
            (module.attn_drop(probabilities) @ v)
            .transpose(1, 2)
            .reshape(batch, tokens, channels)
        )
    )

    captured["logits"] = logits.detach()
    captured["probabilities"] = probabilities.detach()
    captured["reconstructed"] = reconstructed.detach()


def capture_output(module, args, output):
    captured["original"] = output.detach()


attention = model.blocks[0].attn
pre = attention.register_forward_pre_hook(capture_inputs, with_kwargs=True)
post = attention.register_forward_hook(capture_output)

torch.manual_seed(42)

with torch.inference_mode():
    x = torch.randn(1, 3, 224, 224, device="cuda")
    model(x)

pre.remove()
post.remove()

logits = captured["logits"]
probabilities = captured["probabilities"]

error = (captured["original"] - captured["reconstructed"]).abs().max().item()

row_sum_error = (probabilities.sum(dim=-1) - 1).abs().max().item()

assert logits.shape == (1, 6, 197, 197)
assert torch.isfinite(logits).all()
assert error < 1e-5
assert row_sum_error < 1e-5

print("Logits shape:", tuple(logits.shape))
print("Logits range:", logits.min().item(), logits.max().item())
print("Attention output max error:", error)
print("Softmax row-sum max error:", row_sum_error)
print("Attention reconstruction: PASS")
