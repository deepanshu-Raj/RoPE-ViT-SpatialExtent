"""Freeze validated development scripts into one-shot ImageNetV2 holdout runners.

Run once from the RoPE-ViT repository root. This script does not access any images,
run experiments, or alter the original development scripts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
SCRIPTS = ROOT / "scripts"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def patch_once(text: str, before: str, after: str, filename: str) -> str:
    count = text.count(before)
    if count != 1:
        raise RuntimeError(
            f"{filename}: expected exactly one occurrence of {before!r}, got {count}; source changed"
        )
    return text.replace(before, after, 1)


CONFIGS = (
    {
        "src": "evaluate_geometry_generalization.py",
        "dst": "final_geometry_generalization.py",
        "edits": (
            (
                "assert 2400 <= args.eval_offset < 8000",
                "assert (args.train_offset, args.train_images, args.eval_offset, args.eval_images, args.seed) == (3000, 200, 8000, 2000, 42), 'Frozen H1 protocol only'",
            ),
            (
                "assert args.eval_offset + args.eval_images <= 8000",
                "assert args.eval_offset + args.eval_images == 10000",
            ),
            (
                'f"geometry_generalization_imagenetv2_train',
                'f"final_geometry_generalization_imagenetv2_train',
            ),
            ("and disjoint development images.", "and disjoint held-out test images."),
        ),
        "command": "python scripts/final_geometry_generalization.py --train-offset 3000 --train-images 200 --eval-offset 8000 --eval-images 2000 --batch-size 4 --seed 42",
    },
    {
        "src": "sweep_variance_shrinkage.py",
        "dst": "final_variance_correction.py",
        "edits": (
            (
                "ALPHAS = (0.0, 0.1, 0.25, 0.5, 1.0)",
                "ALPHAS = (0.0, 0.25, 1.0)  # frozen primary, zero, unscaled controls",
            ),
            (
                "assert 2400 <= args.offset and args.offset + args.num_images <= 8000",
                "assert (args.offset, args.num_images, args.seed) == (8000, 2000, 42), 'Frozen H2 protocol only'",
            ),
            (
                'f"variance_shrinkage_imagenetv2_offset',
                'f"final_variance_correction_imagenetv2_offset',
            ),
            (
                'print("Variance shrinkage development sweep: PASS")',
                'print("Final variance correction: PASS")',
            ),
        ),
        "command": "python scripts/final_variance_correction.py --num-images 2000 --offset 8000 --batch-size 4 --seed 42",
    },
    {
        "src": "compare_size_bias_control.py",
        "dst": "final_size_bias_control.py",
        "edits": (
            (
                "assert 2400 <= args.eval_offset and args.eval_offset + args.eval_images <= 8000",
                "assert (args.train_offset, args.train_images, args.eval_offset, args.eval_images, args.seed) == (3600, 200, 8000, 2000, 42), 'Frozen H2 bias protocol only'",
            ),
            (
                "selected_gamma = GAMMAS[gamma_index]",
                "selected_gamma = GAMMAS[gamma_index]\n    assert selected_gamma == 1.0, 'Development-calibrated gamma must remain 1.0'",
            ),
            (
                'f"size_bias_control_imagenetv2_train',
                'f"final_size_bias_control_imagenetv2_train',
            ),
            (
                "Collecting untouched development-validation data...",
                "Collecting held-out test data...",
            ),
            ("Held-out development-validation mean KL:", "Held-out test mean KL:"),
            (
                'print("Size-only calibration control: PASS")',
                'print("Final size-only control: PASS")',
            ),
        ),
        "command": "python scripts/final_size_bias_control.py --train-offset 3600 --train-images 200 --eval-offset 8000 --eval-images 2000 --batch-size 4 --seed 42",
    },
    {
        "src": "evaluate_merged_bias_control.py",
        "dst": "final_merged_classification.py",
        "edits": (
            (
                "assert 2400 <= args.offset and args.offset + args.num_images <= 8000",
                "assert (args.offset, args.num_images, args.seed) == (8000, 2000, 42), 'Frozen H3 protocol only'\n    assert args.merge_layers == [6, 9, 11] and args.shapes == ['square', 'disconnected'], 'Frozen H3 configurations only'",
            ),
            (
                'f"merged_bias_control_imagenetv2_offset',
                'f"final_merged_classification_imagenetv2_offset',
            ),
        ),
        "command": "python scripts/final_merged_classification.py --num-images 2000 --offset 8000 --batch-size 4 --merge-layers 6 9 11 --shapes square disconnected --seed 42",
    },
)


def main() -> None:
    output = []
    for entry in CONFIGS:
        src = SCRIPTS / entry["src"]
        dst = SCRIPTS / entry["dst"]
        if not src.is_file():
            raise FileNotFoundError(src)
        if dst.exists():
            raise FileExistsError(
                f"Refusing to overwrite previously frozen file: {dst}"
            )
        original = src.read_text()
        edited = original
        for before, after in entry["edits"]:
            edited = patch_once(edited, before, after, entry["src"])
        compile(edited, str(dst), "exec")
        output.append((src, dst, original, edited, entry["command"]))

    manifest_path = ROOT / "results" / "final_holdout_protocol.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing protocol: {manifest_path}"
        )

    # All four files were validated before writing anything.
    for _, dst, _, edited, _ in output:
        dst.write_text(edited)

    manifest = {
        "dataset": "ImageNetV2 MatchedFrequency",
        "test_offset": 8000,
        "test_images": 2000,
        "sampling_seed": 42,
        "primary_H1": "Novel staggered_row/staggered_col: content-only versus content+geometry, image-paired difference in MSE",
        "primary_H2": "Image-paired mean KL: alpha 0 minus alpha 0.25, equal weight across four shapes",
        "H2_controls": ["alpha 1", "gamma 1 calibrated on dev images 3600-3799"],
        "primary_H3": "Layer 9 square: top-1 alpha 0.25 minus alpha 0, paired by image",
        "H3_secondary": "Layer 11 square: gamma 1 minus alpha 0; layers 6 and 9 plus disconnected are descriptive stress tests",
        "caveats": [
            "No test-based retuning",
            "Oracle content features are diagnostic, not deployable",
            "Timing excludes standardized production benchmarking",
        ],
        "runners": [
            {
                "source": str(src.relative_to(ROOT)),
                "source_sha256": sha256(original),
                "frozen_script": str(dst.relative_to(ROOT)),
                "frozen_sha256": sha256(edited),
                "command": command,
            }
            for src, dst, original, edited, command in output
        ],
    }
    manifest_path.parent.mkdir(exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Frozen scripts and protocol: {manifest_path}")
    for entry in manifest["runners"]:
        print(entry["command"])
    print("Freeze: PASS. Run the four commands once, without method changes.")


if __name__ == "__main__":
    main()
