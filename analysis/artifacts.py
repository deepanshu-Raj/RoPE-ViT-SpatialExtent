"""Generate docs/ARTIFACTS.md: every results file -> producer, split, EXP section, paper use."""

from __future__ import annotations

import fnmatch
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (glob, producing script, split / images, docs/EXPERIMENTS.md section, used in)
REGISTRY = [
    ("softmax_gap_synthetic.json", "measure_softmax_gap.py", "synthetic input", "5.2", "text"),
    ("attention_gap_imagenetv2_offset0_n200.csv", "measure_attention.py", "exploratory 0-199", "5.3", "replication only"),
    ("attention_gap_imagenetv2_offset200_n2000.csv", "measure_attention.py", "exploratory 200-2199", "5.3", "s02, tab_layers_explore"),
    ("attention_geometry_imagenetv2_offset2200_n200_seed42.csv", "compare_region_shapes.py", "exploratory 2200-2399", "5.4", "s03, tab_shapes_explore"),
    ("moment_correction_smoke.csv", "ad hoc (no script; square, layer 0, images 2200-2215)", "exploratory", "-", "unused"),
    ("moment_correction_imagenetv2_offset2400_n16_seed42*.csv", "evaluate_moment_correction.py", "dev pilot 2400-2415", "5.6", "unused pilot"),
    ("moment_correction_imagenetv2_offset2400_n200_seed42*.csv", "evaluate_moment_correction.py", "dev 2400-2599", "5.6", "tab_moments_dev"),
    ("variance_shrinkage_imagenetv2_offset2400_n16_seed42.csv", "sweep_variance_shrinkage.py", "dev pilot 2400-2415", "5.7", "unused pilot"),
    ("variance_shrinkage_imagenetv2_offset2600_n200_seed42.csv", "sweep_variance_shrinkage.py", "dev 2600-2799 (alpha selection)", "5.7", "s06, tab_alpha_dev"),
    ("merged_inference_imagenetv2_offset2800_n16_seed42*.csv", "evaluate_merged_inference.py", "dev pilot 2800-2815", "5.9", "restore cross-check"),
    ("merged_inference_imagenetv2_offset2800_n200_layers3-11_seed42.csv", "evaluate_merged_inference.py", "dev 2800-2999", "5.9", "text"),
    ("merged_inference_imagenetv2_offset2800_n200_seed42_manifest.csv", "evaluate_merged_inference.py", "dev 2800-2999", "5.9", "manifest"),
    ("merged_inference_imagenetv2_offset2800_n200_layers6-9_seed42.csv", "evaluate_merged_inference.py (2026-11 rerun)", "dev 2800-2999", "5.9 restore", "text"),
    ("geometry_generalization_imagenetv2_train3000_n16_eval3200_n16_seed42*.csv", "evaluate_geometry_generalization.py", "dev pilot", "5.8", "unused pilot"),
    ("geometry_generalization_imagenetv2_train3000_n200_eval3200_n200_seed42*.csv", "evaluate_geometry_generalization.py", "dev train 3000-3199, eval 3200-3399", "5.8", "tab_h1_dev"),
    ("regional_oracle_imagenetv2_offset3400_n16_seed42*.csv", "evaluate_regional_oracle.py", "dev pilot 3400-3415", "5.10", "unused pilot"),
    ("regional_oracle_imagenetv2_offset3400_n200_seed42*.csv", "evaluate_regional_oracle.py", "dev 3400-3599", "5.10", "s11, tab_oracle_dev"),
    ("size_bias_control_imagenetv2_train3600_n16_eval3800_n16_seed42*", "compare_size_bias_control.py", "dev pilot", "5.11", "unused pilot"),
    ("size_bias_control_imagenetv2_train3600_n200_eval3800_n200_seed42*", "compare_size_bias_control.py", "dev train 3600-3799, eval 3800-3999", "5.11", "s10, tab_sizebias_dev"),
    ("merged_bias_control_imagenetv2_offset4000_n200_*", "evaluate_merged_bias_control.py", "dev 4000-4199", "5.11", "tab_h3_dev"),
    ("merged_bias_control_imagenetv2_offset4200_n1000_*", "evaluate_merged_bias_control.py (2026-11 depth sweep)", "dev 4200-5199", "7 (post-hoc)", "s08c"),
    ("followup_clipped_kl_*", "followup_clipped_kl.py (2026-11 post-hoc)", "dev 7000-7199", "7.7", "s13, sec. 6"),
    ("followup_clip_*", "followup_merged_eval.py --experiment clip (2026-11 post-hoc)", "dev 5200-6999", "7.7", "s13, sec. 6"),
    ("followup_budget_*", "followup_merged_eval.py --experiment budget (2026-11 post-hoc)", "dev 5200-6999", "7.7", "s14, sec. 6"),
    ("followup3_adaptive_small_*offset7200*", "followup3_eval.py --experiment adaptive (confirmatory)", "reserve dev 7200-7999", "7.8", "sec. 6, app. D"),
    ("followup3_adaptive_small_*offset5200*", "followup3_eval.py --experiment adaptive", "dev 5200-6999", "7.8", "s15, app. D"),
    ("followup3_clip_*", "followup3_eval.py --experiment clip (scale)", "dev 5200-6999", "7.8", "tab_scale, app. D"),
    ("followup3_budget_*", "followup3_eval.py --experiment budget (scale)", "dev 5200-6999", "7.8", "s16, app. D"),
    ("followup3_kl_*", "followup3_kl.py (scale)", "dev 7000-7199", "7.8", "app. D"),
    ("followup4_baseline_*", "followup4_imagenet1k.py --experiment baseline", "ImageNet-1k val (all 50,000)", "7.9", "sec. 2, app. D"),
    ("followup4_confirm_*", "followup4_imagenet1k.py --experiment confirm", "ImageNet-1k val positions 0-9999", "7.9", "sec. 6, app. D"),
    ("followup4_kl_*", "followup4_imagenet1k.py --experiment kl", "ImageNet-1k val positions 10000-10499", "7.9", "app. D"),
    ("imagenet1k_val_summary.json", "prepare_imagenet1k_val.py", "ImageNet-1k val data summary", "7.9", "provenance"),
    ("final_holdout_protocol.json", "freeze_final_holdout.py", "protocol", "5.12", "tab_hashes"),
    ("final_geometry_generalization_*", "final_geometry_generalization.py (frozen)", "TEST 8000-9999; fit on dev 3000-3199", "5.13", "s04, tab_h1_test"),
    ("final_variance_correction_*", "final_variance_correction.py (frozen)", "TEST 8000-9999", "5.14", "s05, s07, tab_h2_test"),
    ("final_size_bias_control_*", "final_size_bias_control.py (frozen)", "TEST 8000-9999; gamma fit on dev 3600-3799", "5.14", "s05, tab_h2_test"),
    ("final_merged_classification_*", "final_merged_classification.py (frozen)", "TEST 8000-9999", "5.15", "s08, s09, tab_h3_test"),
    ("paper_numbers.json", "python -m analysis.build numbers", "derived", "-", "all \\pn macros"),
    ("runs.jsonl", "scripts/log_run.py", "run log", "-", "provenance"),
    ("jobs/job56908/*", "slurm/followup.sbatch", "development / synthetic", "7.7", "follow-up"),
    ("jobs/job56924/*", "slurm/followup3.sbatch", "development / synthetic", "7.8", "model scaling"),
    ("jobs/job57727/*", "slurm/followup4.sbatch", "ImageNet-1k validation", "7.9", "replication"),
    ("jobs/*", "slurm/benchmark_and_depth_sweep.sbatch", "synthetic inputs / dev", "7 (post-hoc)", "s12, tab_latency"),
    ("provenance/*", "slurm/collect_provenance.sh", "provenance", "-", "appendix A"),
]


def tracked_results() -> list[str]:
    return sorted(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "results").rglob("*")
        if p.is_file()
        and p.name != ".gitkeep"
        and not {"tmp", "raw"}.intersection(
            p.relative_to(ROOT / "results").parts
        )
    )


def build() -> int:
    lines = [
        "# Artifact map",
        "",
        "Generated by `python -m analysis.build docs`. Every retained file under `results/`, with its producer,",
        "image split, docs/EXPERIMENTS.md section and where the paper uses it. Splits: exploratory 0-2399,",
        "development 2400-7999, TEST 8000-9999 (used once, frozen protocol).",
        "",
        "| file | bytes | sha256 (prefix) | producer | split | EXP | used in |",
        "|---|---:|---|---|---|---|---|",
    ]
    unmapped = []
    for rel in tracked_results():
        name = rel[len("results/"):]
        match = next((r for r in REGISTRY if fnmatch.fnmatch(name, r[0])), None)
        path = ROOT / rel
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else "-"
        size = path.stat().st_size if path.is_file() else 0
        if match is None:
            unmapped.append(name)
            match = (None, "?", "?", "?", "?")
        lines.append(f"| `{name}` | {size:,} | `{digest}` | {match[1]} | {match[2]} | {match[3]} | {match[4]} |")
    lines += ["", "Lost file: the dev layer-6/9 per-image CSV for EXP 5.9 was overwritten by the layer-3/11 run "
              "(same name; overwritten file matched `*_layers3-11`). See `slurm/restore_l6_l9.sh`."]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "ARTIFACTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"docs: ARTIFACTS.md with {len(lines) - 10} files; unmapped: {unmapped or 'none'}")
    return 1 if unmapped else 0


def manifest() -> int:
    """Write MANIFEST.sha256 from the *staged* blobs (bytes exactly as a checkout will have them).

    Stage everything first (git add), then run `python -m analysis.build manifest`, then stage
    MANIFEST.sha256 itself. Verify on a Linux checkout with `sha256sum -c MANIFEST.sha256`.
    """
    staged = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-s"], capture_output=True, text=True,
                            check=True).stdout.splitlines()
    lines = []
    for row in staged:
        meta, path = row.split("\t", 1)
        if path == "MANIFEST.sha256":
            continue
        blob = meta.split()[1]
        data = subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob", blob], capture_output=True,
                              check=True).stdout
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {path}")
    (ROOT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"manifest: {len(lines)} files")
    return 0
