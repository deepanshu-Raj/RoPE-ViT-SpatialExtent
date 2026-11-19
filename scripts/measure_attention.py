import argparse
import csv
import random
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".cache/upstream/rope-vit"))

from measure_softmax_gap import mixed_partition
from models import vit_rope

DATA = ROOT / "data/imagenetv2/imagenetv2-matched-frequency-format-val"
MODEL_ID = "naver-ai/rope_axial_deit_small_patch16_LS"
REVISION = "3e3038cc0b02816267e151414dc4eafb5937ed0b"


class Images(Dataset):
    def __init__(self, entries):
        self.entries = entries
        self.transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, _ = self.entries[index]
        with Image.open(path) as im:
            image = self.transform(im.convert("RGB"))
        return image, index


def select_images(seed, offset, count):
    rng = random.Random(seed)
    classes = list(range(1000))
    rng.shuffle(classes)

    files_by_class = {}
    for cls in classes:
        files = sorted(p for p in (DATA / str(cls)).iterdir() if p.is_file())
        assert len(files) == 10, f"Expected 10 images for class {cls}"
        rng.shuffle(files)
        files_by_class[cls] = files

    entries = [
        (files_by_class[cls][round_idx], cls)
        for round_idx in range(10)
        for cls in classes
    ]
    return entries[offset : offset + count]


def make_region_index(regions, device):
    width = max(map(len, regions))
    indices = torch.zeros((len(regions), width), dtype=torch.long)
    counts = torch.tensor([len(r) for r in regions], dtype=torch.float32)

    for i, region in enumerate(regions):
        indices[i, : len(region)] = torch.tensor(region)

    indices = indices.to(device)
    counts = counts.to(device)

    valid = torch.arange(width, device=device)[None, :] < counts[:, None]
    return indices.flatten(), valid, counts


def regional_scores(logits, flat_indices, valid, counts):
    b, h, q, _ = logits.shape
    regions, width = valid.shape

    selected = logits.index_select(-1, flat_indices)
    selected = selected.reshape(b, h, q, regions, width)

    exact = selected.masked_fill(~valid, -torch.inf).logsumexp(-1)
    mean = selected.masked_fill(~valid, 0).sum(-1) / counts
    first = mean + counts.log()

    return exact, first


def load_model(device):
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
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert 0 < args.num_images
    assert 0 <= args.offset
    assert args.offset + args.num_images <= 10000
    assert torch.cuda.is_available()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    entries = select_images(args.seed, args.offset, args.num_images)
    loader = DataLoader(
        Images(entries),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = load_model(device)
    regions = mixed_partition()
    flat_indices, valid, counts = make_region_index(regions, device)

    rows = []
    context = {"ids": []}

    def make_hook(layer):
        def hook(module, args_in, kwargs):
            x = args_in[0]
            freqs = kwargs["freqs_cis"]
            b, n, c = x.shape

            qkv = (
                module.qkv(x)
                .reshape(b, n, 3, module.num_heads, c // module.num_heads)
                .permute(2, 0, 3, 1, 4)
            )

            q, k = qkv[0], qkv[1]

            q_patch, k_patch = vit_rope.apply_rotary_emb(
                q[:, :, 1:], k[:, :, 1:], freqs_cis=freqs
            )

            q = torch.cat([q[:, :, :1], q_patch], dim=2)
            k = torch.cat([k[:, :, :1], k_patch], dim=2)

            logits = ((q * module.scale) @ k.transpose(-2, -1)).float()

            exact, first = regional_scores(logits, flat_indices, valid, counts)

            log_ref = exact.log_softmax(-1)
            log_first = first.log_softmax(-1)
            p_ref = log_ref.exp()

            gap = exact - first
            kl = (p_ref * (log_ref - log_first)).sum(-1)
            tv = 0.5 * (p_ref - log_first.exp()).abs().sum(-1)

            gap_mean = (p_ref * gap).sum(-1, keepdim=True)
            half_var = 0.5 * (p_ref * (gap - gap_mean).square()).sum(-1)

            metrics = (
                torch.stack(
                    [
                        kl.mean(-1),
                        kl[:, :, 0],
                        tv.mean(-1),
                        half_var.mean(-1),
                        gap.mean(dim=(-2, -1)),
                        gap.amax(dim=(-2, -1)),
                    ],
                    dim=-1,
                )
                .cpu()
                .tolist()
            )

            for i, image_id in enumerate(context["ids"]):
                for head, values in enumerate(metrics[i]):
                    rows.append(
                        [
                            image_id,
                            entries[image_id][1],
                            layer,
                            head,
                            *values,
                        ]
                    )

        return hook

    handles = [
        block.attn.register_forward_pre_hook(make_hook(layer), with_kwargs=True)
        for layer, block in enumerate(model.blocks)
    ]

    try:
        with torch.inference_mode():
            for step, (images, ids) in enumerate(loader):
                context["ids"] = ids.tolist()
                model(images.to(device, non_blocking=True))

                if (step + 1) % 5 == 0 or step + 1 == len(loader):
                    completed = min((step + 1) * args.batch_size, len(entries))
                    print(f"Processed {completed}/{len(entries)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    output = (
        ROOT
        / "results"
        / (f"attention_gap_imagenetv2_offset{args.offset}_n{args.num_images}.csv")
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "image_index",
        "class_id",
        "layer",
        "head",
        "kl",
        "cls_kl",
        "tv",
        "half_variance",
        "gap_mean",
        "gap_max",
    ]

    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)

    assert len(rows) == len(entries) * 12 * 6

    print("\nLayer | KL | CLS KL | Half variance")
    for layer in range(12):
        subset = [r for r in rows if r[2] == layer]
        means = [sum(r[column] for r in subset) / len(subset) for column in (4, 5, 7)]
        print(f"{layer:5d} | {means[0]:.5f} | {means[1]:.5f} | {means[2]:.5f}")

    print(f"\nSaved: {output}")
    print("Real-image attention measurements: PASS")


if __name__ == "__main__":
    main()
