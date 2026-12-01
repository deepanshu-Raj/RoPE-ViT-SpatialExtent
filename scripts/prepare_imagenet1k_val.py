"""Download and unpack the ImageNet-1k validation set (50,000 images) for the job-4 experiments.

Source: Hugging Face dataset ILSVRC/imagenet-1k, pinned revision, 14 validation parquet files.
It is gated, so first accept the terms at https://huggingface.co/datasets/ILSVRC/imagenet-1k
and log in with `huggingface-cli login` (or set HF_TOKEN). Requires pyarrow
(`pip install pyarrow` inside the venv).

Output (inside the git-ignored data/ folder of this repository):
  data/imagenet1k/val/<label>/<original file name>     label 0..999 in the standard ILSVRC
                                                       order, the same as data/imagenetv2/
  data/imagenet1k/val_manifest.csv                     relative_path,label,sha256
and a small committed summary: results/imagenet1k_val_summary.json (counts and a hash of
the manifest, so others can check they have the same data).

  python scripts/prepare_imagenet1k_val.py          # idempotent; verifies an existing copy
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "ILSVRC/imagenet-1k"
REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
FILES = [f"data/validation-{i:05d}-of-00014.parquet" for i in range(14)]
OUT = ROOT / "data" / "imagenet1k" / "val"
MANIFEST = ROOT / "data" / "imagenet1k" / "val_manifest.csv"
SUMMARY = ROOT / "results" / "imagenet1k_val_summary.json"


def verify() -> dict | None:
    if not OUT.is_dir():
        return None
    counts = {int(p.name): sum(1 for _ in p.iterdir()) for p in OUT.iterdir() if p.is_dir()}
    complete = len(counts) == 1000 and all(v == 50 for v in counts.values())
    return {"classes": len(counts), "images": sum(counts.values()), "complete": complete}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--force", action="store_true", help="re-extract even if a complete copy exists")
    args = p.parse_args()
    state = verify()
    if state and state["complete"] and MANIFEST.exists() and not args.force:
        print(f"ImageNet-1k val already complete: {state}")
    else:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            print("pyarrow is required: pip install pyarrow", file=sys.stderr)
            return 2
        from huggingface_hub import hf_hub_download

        OUT.mkdir(parents=True, exist_ok=True)
        rows = []
        for name in FILES:
            path = hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                                   cache_dir=str(ROOT / ".cache" / "huggingface" / "hub"))
            table = pq.read_table(path, columns=["image", "label"])
            for image, label in zip(table.column("image").to_pylist(), table.column("label").to_pylist()):
                data = image["bytes"]
                fname = Path(image.get("path") or f"{hashlib.sha256(data).hexdigest()[:16]}.JPEG").name
                folder = OUT / str(int(label))
                folder.mkdir(exist_ok=True)
                (folder / fname).write_bytes(data)
                rows.append((f"{int(label)}/{fname}", int(label), hashlib.sha256(data).hexdigest()))
            print(f"{name}: {len(rows)} images so far", flush=True)
        rows.sort()
        with MANIFEST.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("relative_path", "label", "sha256"))
            w.writerows(rows)
        state = verify()
    if not state or not state["complete"]:
        print(f"INCOMPLETE ImageNet-1k val: {state}", file=sys.stderr)
        return 1
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    SUMMARY.write_text(json.dumps({"source": REPO, "revision": REVISION, "split": "validation", **state,
                                   "manifest_sha256": digest}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"ImageNet-1k val ready: {state}; manifest sha256 {digest[:16]}...; summary -> {SUMMARY.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
