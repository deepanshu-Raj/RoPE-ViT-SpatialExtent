# Experiments

All experiments use pretrained RoPE-ViT models without fine-tuning. Model setup, datasets and reproduction commands are documented in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md).

See [ARTIFACTS.md](ARTIFACTS.md) for result-file mappings.

## Primary Experiments

### Dataset and reproducibility

Dataset: ImageNetV2 MatchedFrequency (10,000 images, 1,000 classes). Source: https://huggingface.co/datasets/vaishaal/ImageNetV2

Archive SHA-256: f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c

The archive is POSIX TAR, despite its .tar.gz extension. Extract with `tar -xf`, not `tar -xzf`.

Preprocessing: bicubic resize 256, center crop 224, ImageNet mean/std normalization.

Sampling: deterministic, class-shuffled, seed 42. The image selection algorithm is in `scripts/measure_attention.py`.

Planned split by shuffled image index:
- Exploratory: 0–2399
- Development: 2400–7999
- Held-out test: 8000–9999 (evaluated once under frozen protocol, Section 5.12)

Official model evaluation preprocessing remains to be verified. Final methods and primary contrasts were frozen before held-out evaluation; see Section 5.12 and `results/final_holdout_protocol.json`.

### 5.1 Pretrained model and attention validation

Scripts:
- `scripts/model_smoke.py`
- `scripts/inspect_attention.py`

Model: naver-ai/rope_axial_deit_small_patch16_LS Checkpoint revision: 3e3038cc0b02816267e151414dc4eafb5937ed0b

Verified:
- 21,984,232 parameters
- 12 layers, 6 heads, head dimension 64
- Input: (1, 3, 224, 224)
- Output: (1, 1000)
- Attention logits: (1, 6, 197, 197)
- Attention reconstruction max error: 0.0
- Softmax normalization max error: 3.58e-7

Status: PASS.

The reported ImageNet-1k top-1 accuracy of approximately 80.9% has not yet been independently reproduced.

### 5.2 Synthetic softmax-gap experiment

Script: `scripts/measure_softmax_gap.py`

83 regions: 57 singleton, 23 size-four, 3 size-sixteen.

Results:
- Mean softmax gap: 0.33583
- Maximum gap: 43.57554
- Mean KL: 0.43959
- Half weighted-gap variance: 0.16984
- Maximum mass aggregation error: 4.77e-7

Singleton identity and probability aggregation: PASS.

Interpretation: The numerical implementation is consistent, but synthetic inputs are not evidence of natural-image behavior.

### 5.3 Real-image attention-gap measurements

Script: `scripts/measure_attention.py`

Commands:
- `python scripts/measure_attention.py --num-images 200 --batch-size 8 --seed 42`
- `python scripts/measure_attention.py --num-images 2000 --offset 200 --batch-size 8 --seed 42`

Observed on 2,000 images:

| Layer | Mean KL | CLS KL | Half gap variance |
|---|---:|---:|---:|
| 0 | 0.24341 | 0.01322 | 0.23383 |
| 1 | 0.20812 | 0.01111 | 0.24551 |
| 2 | 0.38876 | 0.01003 | 0.38964 |
| 3 | 0.68918 | 0.00448 | 0.74761 |
| 4 | 0.23678 | 0.00387 | 0.32724 |
| 5 | 0.16231 | 0.00599 | 0.20238 |
| 6 | 0.16816 | 0.00633 | 0.20752 |
| 7 | 0.23878 | 0.01291 | 0.31737 |
| 8 | 0.27341 | 0.10613 | 0.38279 |
| 9 | 0.28180 | 0.05369 | 0.41286 |
| 10 | 0.31287 | 0.08515 | 0.50210 |
| 11 | 0.23322 | 0.45146 | 0.31286 |

Findings:
- Substantial first-order attention error on natural images.
- Similar results in the 200- and 2,000-image samples.
- Large final-layer CLS-query error.
- Weighted gap variance is an imperfect KL predictor.

These are offline, fixed-query measurements, not actual compressed-model inference.

### 5.4 Controlled region-shape comparison

Script: `scripts/compare_region_shapes.py`

Command:
`python scripts/compare_region_shapes.py --num-images 200 --offset 2200 --batch-size 8 --seed 42`

Each variant merges 144 patches into 36 size-four regions. 52 patches and CLS remain singleton. All configurations contain 89 regional tokens.

| Geometry | Mean KL | Difference vs square | Paired 95% CI |
|---|---:|---:|---|
| Square | 0.16756 | 0 | — |
| Horizontal | 0.21307 | +0.04551 | [0.04177, 0.04927] |
| Vertical | 0.24905 | +0.08149 | [0.07772, 0.08518] |
| Disconnected | 0.40907 | +0.24152 | [0.23817, 0.24491] |

Finding: Region grouping substantially affects first-order KL at matched sizes, token counts, and evaluation images.

Limitation: Different geometries also group different content. H1's held-out-shape predictive test remains pending.

### 5.5 Fourier-moment implementation

Files:
- `src/ropevit/region_moments.py`
- `tests/test_region_moments.py`

Command:
`PYTHONPATH="$PWD" python tests/test_region_moments.py`

Validated:
- Mean logits against independent real-valued dot products
- Population variance against direct patch-level computation
- Count-weighted region moment additivity
- Singleton identity in pretrained attention

A factor-of-two complex-dot-product normalization error was detected and corrected. Earlier self-consistent tests were insufficient to detect it.

Corrected independent tests: PASS.

### 5.6 H2: Second-order correction evaluation

Script: `scripts/evaluate_moment_correction.py`

Command:
`python scripts/evaluate_moment_correction.py --num-images 200 --offset 2400 --batch-size 4 --seed 42`

Scope: 200 development images, 12 layers, 6 heads, 4 region geometries.

Methods:
- Oracle-1: exact regional logit mean + log count
- Oracle-2: Oracle-1 + half true logit variance
- Geometry-1: Fourier mean using averaged unrotated keys
- Geometry-2: Geometry-1 + half Fourier variance estimate

| Geometry | Oracle-1 | Oracle-2 | Geometry-1 | Geometry-2 |
|---|---:|---:|---:|---:|
| Square | 0.16323 | 0.37491 | 0.16417 | 0.19578 |
| Horizontal | 0.21099 | 0.42030 | 0.21330 | 0.23814 |
| Vertical | 0.24082 | 0.42544 | 0.24423 | 0.23568 |
| Disconnected | 0.40016 | 0.81977 | 0.40591 | 0.57240 |

KL gain = Geometry-1 minus Geometry-2. Positive indicates an improvement.

| Geometry | Gain | Paired bootstrap 95% CI |
|---|---:|---|
| Square | -0.03161 | [-0.03306, -0.03014] |
| Horizontal | -0.02485 | [-0.02612, -0.02360] |
| Vertical | +0.00856 | [+0.00734, +0.00971] |
| Disconnected | -0.16649 | [-0.17170, -0.16162] |

Findings:
- Unscaled second-order correction worsens overall KL
  for three of four geometries.
- Layers 2–4 contribute disproportionately to failures.
- Most remaining layers show smaller positive gains.
- Even oracle second-order performs worse than oracle first-order.

Possible explanation: The truncated cumulant approximation may become unreliable with large or skewed within-region logit distributions.

This explanation requires diagnostic verification.

Important limitation: The current estimator averages original unrotated keys within each region. It is not purely geometry-only and is not yet a deployable compressed inference implementation.

The unscaled alpha=1 correction is unsupported; subsequent development-selected alpha=0.25 and held-out results appear in Sections 5.7/5.14.

### 5.7 Variance shrinkage (development)

Script: `scripts/sweep_variance_shrinkage.py`. Pilot: offset 2400, 16 images. Independent development validation: offset 2600, 200 images, seed 42. Sweep alpha in {0, 0.1, 0.25, 0.5, 1}. The Fourier method uses average unrotated regional keys and positional moments; the variance term is scaled by alpha before softmax.

| Shape | alpha=0 KL | alpha=0.25 KL | alpha=0.5 KL | alpha=1 KL |
|---|---:|---:|---:|---:|
| Square | 0.16779 | 0.15924 | 0.15508 | 0.19774 |
| Horizontal | 0.21797 | 0.17890 | 0.17534 | 0.24123 |
| Vertical | 0.24776 | 0.19320 | 0.18752 | 0.23782 |
| Disconnected | 0.41103 | 0.23981 | 0.24924 | 0.56991 |

Although alpha=0.5 achieves slightly better mean-query KL on compact
shapes, it worsens CLS-query KL on vertical (0.10642 vs. 0.05830 for
alpha=0.25) and disconnected (0.13899 vs. 0.06082) geometries.
**Development-selected global alpha=0.25**; no per-layer, head, or
shape-specific optimization. Unscaled alpha=1 fails especially in
layers 2–4. This selection is exploratory, not originally preregistered.

### 5.8 H1 geometry generalization (development)

Script: `scripts/evaluate_geometry_generalization.py`. Train: offset 3000, n=200. Disjoint development evaluation: offset 3200, n=200. Train on square, horizontal, vertical, diagonal, anti-diagonal, row-pairs and column-pairs; evaluate on disconnected and two novel staggered shapes. Every partition has 36 size-four merged regions, 53 singletons and 89 tokens. Fixed ridge regression predicts per-image/layer/head first-order KL using layer/head indicators, seven shape descriptors and optionally two original-key dispersion controls. No shape identifier is provided to the model.

| Eval shape | Size+content RMSE | +geometry RMSE | Delta MSE [paired 95% CI] |
|---|---:|---:|---|
| Disconnected (previously explored) | 0.49742 | 0.48527 | 0.011943 [0.011371, 0.012512] |
| Staggered row (novel) | 0.57080 | 0.55342 | 0.019543 [0.018786, 0.020324] |
| Staggered col (novel) | 0.57431 | 0.55679 | 0.019817 [0.019067, 0.020608] |
| Novel only | 0.57256 | 0.55511 | 0.019680 [0.018839, 0.020442] |

This is held-out-*shape* prediction and an associative result, not a causal decomposition of position versus content. The original-key feature is only a limited, oracle-accessible content proxy.

### 5.9 H3 merged-token inference and depth trade-off (development)

Script: `scripts/evaluate_merged_inference.py`. Tokens are merged after a chosen transformer layer (197 -> 89), and remaining blocks run with merged hidden states and region-aware RoPE. Six singleton-identity checks at merge layers 0, 6, 11 and alpha 0/0.25 reproduced the original model logits exactly.

Development: offset 2800, n=200; uncompressed top-1: 65.50%.

| Merge layer | Square first-order top-1 | Square Fourier alpha=0.25 top-1 | Nominal block MAC reduction |
|---|---:|---:|---:|
| 3 | 31.00% | 29.00% | 42.6% |
| 6 | 58.00% | 58.00% | 28.4% |
| 9 | 60.00% | 60.00% | 14.2% |
| 11 | 65.00% | 65.00% | 4.7% |

Earlier merging loses much more classification accuracy. Fourier
correction adds substantial Python/kernel runtime and does not produce
an established end-to-end speedup. Nominal block MACs exclude patch
embedding and correction overhead. Runs for layers 6/9 and 3/11
originally used the same result filename; the latter was copied to
`results/merged_inference_imagenetv2_offset2800_n200_layers3-11_seed42.csv`.
If unavailable, rerun the distinct 6/9 configuration *on development*
for its per-image archive (do not alter the frozen test protocol).

### 5.10 First-compressed-block oracle diagnosis (development)

Script: `scripts/evaluate_regional_oracle.py`. Offset 3400, n=200; reference top-1: 70.50%. Exact regional probability mass and conditional-value identities PASS; first-order merged-model path equivalence PASS. Four controls cross approximate vs. exact regional attention mass with pooled vs. attention-conditioned original values, changing ONLY the first compressed block.

| Layer / shape | Approximate mass + pooled V top-1 | Exact mass + conditional V top-1 |
|---|---:|---:|
| 6 / square | 59.00% | 61.00% |
| 6 / disconnected | 48.50% | 50.00% |
| 9 / square | 66.00% | 67.50% |
| 9 / disconnected | 62.50% | 64.00% |

The exact-mass/conditional-value control reconstructs original attention output at the first compressed block (relative RMS error 0), but cannot restore already-pooled hidden states or later-block errors. It is not deployable, nor a guaranteed accuracy ceiling. Most paired accuracy CIs overlap zero.

### 5.11 Calibrated size-bias controls (development)

Script: `scripts/compare_size_bias_control.py`. Calibrate one global bias gamma on offset 3600, n=200; validate on offset 3800, n=200. Training candidates: 0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2. Selected gamma=1 before final test. It adds a constant to logits for regions with more than one constituent patch.

| Shape | First-order KL | Size-only gamma=1 KL | Fourier alpha=0.25 KL |
|---|---:|---:|---:|
| Square | 0.17030 | 0.13868 | 0.16171 |
| Horizontal | 0.21921 | 0.16894 | 0.18002 |
| Vertical | 0.25030 | 0.18595 | 0.19452 |
| Disconnected | 0.41493 | 0.31965 | 0.24210 |

Fourier vs size-only gain, equal shape weighting, +0.00872 KL [0.00722, 0.01038], entirely driven by disconnected regions. Size-only wins for the other three shapes.

Script: `scripts/evaluate_merged_bias_control.py`. Classification development sample: offset 4000, n=200; reference 67.00% top-1. Baseline-equivalence PASS.

| Layer / shape | First top-1 | Size gamma=1 top-1 | Fourier alpha=0.25 top-1 |
|---|---:|---:|---:|
| 6 / square | 56.50% | 51.50% | 57.00% |
| 6 / disconnected | 46.00% | 37.00% | 46.00% |
| 9 / square | 63.50% | 63.00% | 63.50% |
| 9 / disconnected | 59.50% | 59.50% | 59.50% |
| 11 / square | 66.50% | 69.00% | 66.50% |
| 11 / disconnected | 62.00% | 64.50% | 62.00% |

The calibrated size bias does not uniformly improve classification.
Results: `results/size_bias_control_imagenetv2_train3600_n200_eval3800_n200_seed42.csv`,
`results/merged_bias_control_imagenetv2_offset4000_n200_layers6-9-11_shapessquare-disconnected_seed42.csv`.

### 5.12 Confirmatory protocol — frozen before test

Frozen on November 18, 2026, with source and frozen-script SHA-256 hashes in
`results/final_holdout_protocol.json`. Four frozen runners and test
configuration were established BEFORE examining results from the final
ImageNetV2 MatchedFrequency split (indices 8000–9999, n=2000, seed 42,
batch size 4). This deterministic slice includes two images per class.
No retuning based on final outcomes.

Primary comparisons:
- H1: novel staggered shapes, geometry increment over size/content
  predictors, measured by paired prediction MSE.
- H2: alpha=0.25 vs. alpha=0, mean KL equally weighted over four shapes.
  Alpha=1 and development-calibrated gamma=1 are controls.
- H3: layer 9, square, Fourier alpha=0.25 vs. first-order alpha=0,
  paired top-1 difference. Layer 11 size bias and other configurations
  were declared secondary.

Executed commands:

    python scripts/final_geometry_generalization.py --train-offset 3000 --train-images 200 --eval-offset 8000 --eval-images 2000 --batch-size 4 --seed 42
    python scripts/final_variance_correction.py --num-images 2000 --offset 8000 --batch-size 4 --seed 42
    python scripts/final_size_bias_control.py --train-offset 3600 --train-images 200 --eval-offset 8000 --eval-images 2000 --batch-size 4 --seed 42
    python scripts/final_merged_classification.py --num-images 2000 --offset 8000 --batch-size 4 --merge-layers 6 9 11 --shapes square disconnected --seed 42

All scripts completed successfully with internal checks PASS.

### 5.13 Final held-out H1 — geometry prediction

| Test geometry | Size RMSE | Size+geom RMSE | Size+content RMSE | Size+content+geom RMSE | Delta MSE [paired 95% CI] |
|---|---:|---:|---:|---:|---|
| Disconnected (previously explored) | 0.48949 | 0.47845 | 0.49151 | 0.47932 | 0.011829 [0.011633, 0.012019] |
| Staggered row (novel) | 0.56137 | 0.54556 | 0.56414 | 0.54664 | 0.019446 [0.019183, 0.019709] |
| Staggered col (novel) | 0.56431 | 0.54819 | 0.56679 | 0.54922 | 0.019609 [0.019318, 0.019884] |
| **Novel only** | **0.56285** | **0.54688** | **0.56547** | **0.54793** | **0.019528 [0.019272, 0.019789]** |

On the two genuinely novel patterns, geometry lowers MSE by about 6.1% relative to the size+content proxy baseline. The key-dispersion proxy alone slightly worsens RMSE versus size alone; it is an incomplete content control. **H1 supported as predictive association** for these shapes, not as causal evidence or universal shape generalization.

### 5.14 Final held-out H2 — variance and size controls

| Geometry | First alpha=0 KL | Fourier alpha=0.25 KL | Unscaled alpha=1 KL | Calibrated gamma=1 KL |
|---|---:|---:|---:|---:|
| Square | 0.16844 | 0.15984 | 0.20011 | 0.13720 |
| Horizontal | 0.21747 | 0.17830 | 0.24144 | 0.16763 |
| Vertical | 0.24881 | 0.19315 | 0.24001 | 0.18476 |
| Disconnected | 0.41296 | 0.24005 | 0.57856 | 0.31880 |

Paired KL improvements (first minus Fourier alpha=0.25):
- Square: +0.00860 [0.00858, 0.00863]
- Horizontal: +0.03917 [0.03898, 0.03935]
- Vertical: +0.05566 [0.05530, 0.05601]
- Disconnected: +0.17291 [0.17234, 0.17350]

Across shapes with equal weights: alpha=0 KL = 0.26192; alpha=0.25 KL = 0.19284, approximately 26.4% lower. The size bias KL = 0.20210. Fourier versus size KL gain +0.00926 [0.00878, 0.00973], entirely due to disconnected geometry; size-only is better on compact shapes. Unscaled alpha=1 fails in three of four shapes. **H2 supported for the shrunk correction**, NOT the originally proposed unscaled method.

Outputs:
- `results/final_variance_correction_imagenetv2_offset8000_n2000_seed42.csv`
- `results/final_size_bias_control_imagenetv2_train3600_n200_eval8000_n2000_seed42.csv`
- `results/final_size_bias_control_imagenetv2_train3600_n200_eval8000_n2000_seed42.json`

### 5.15 Final held-out H3 — merged-model top-1

Uncompressed reference top-1 on the SAME 2,000 ImageNetV2 images: **70.40%**. All merged runs reduce 197 tokens to 89 at the specified layer.

| Layer / shape | First-order top-1 | Size gamma=1 top-1 | Fourier alpha=0.25 top-1 |
|---|---:|---:|---:|
| 6 / square | 60.95% | 56.00% | 60.85% |
| 6 / disconnected | 49.90% | 41.25% | 49.65% |
| **9 / square (primary)** | **67.10%** | **65.95%** | **67.15%** |
| 9 / disconnected | 62.15% | 61.25% | 62.05% |
| 11 / square | 69.90% | 70.10% | 69.90% |
| 11 / disconnected | 68.50% | 69.20% | 68.55% |

**Primary H3**: layer 9 square, Fourier-minus-first-order +0.05
percentage points, paired 95% CI [0.00, 0.15]; this is smaller than
the originally targeted >=0.5 pp and does not support H3. Versus
uncompressed: Fourier at layer 9 square -3.25 pp [-4.55, -2.00].

Secondary: gamma=1, layer 11 disconnected improves +0.70 pp [+0.10, +1.30] over first-order, but remains -1.20 pp [-2.20, -0.20] versus uncompressed. One of many secondary comparisons; intervals are NOT adjusted for multiplicity. Conversely, gamma=1 at layer 6 square hurts by -4.95 pp [-6.30, -3.60].

Output:
`results/final_merged_classification_imagenetv2_offset8000_n2000_layers6-9-11_shapessquare-disconnected_seed42.csv`.

## 7. Follow-up experiments

### 7.1 Number verification and erratum
The analysis pipeline recomputed all 213 values printed in sections 5.2–5.15, bootstrap CIs
included, from the per-image result files. It replays each script's `default_rng(42)` draws.
Every value reproduces to the printed digit except one erratum. In 5.14 the equal-weight
Fourier alpha=0.25 KL is printed as 0.19284, but the per-image mean is 0.19283. The printed
value is the mean of the four rounded per-shape cells.

### 7.2 Lost development file (5.9, merge layers 6/9)
The per-image CSV for the n=200 run at offset 2800 with layers 6/9 was overwritten by the
later layers-3/11 run, which used the same file name. The overwritten file was
byte-identical to `merged_inference_imagenetv2_offset2800_n200_layers3-11_seed42.csv`. The
5.9 cells 58.00/58.00/60.00/60.00 are therefore currently not backed by an archived file.
`slurm/restore_l6_l9.sh` reruns the unmodified script on the same images under a
collision-free name (prediction R1 in docs/PROTOCOL.md).

### 7.3 Freeze provenance
`scripts/check_frozen.py` confirms the following:
- 8/8 protocol hashes match.
- Each frozen runner equals its source plus the documented edits.
- Every local module imported by the frozen runners was committed before the freeze and is
  unchanged since, with one exception: `scripts/evaluate_merged_inference.py`. The H3
  runner imports helpers from it, and it was first recorded in version control 17 minutes after
  the protocol freeze. It is unchanged since then, but its content at run time is not
  attested by a hash.

Commit order is not execution order. `slurm/collect_provenance.sh` collects Slurm accounting records and file times to document when the test runs executed.

### 7.4 New descriptive analyses of frozen outputs (no new runs)
- **Primary H2 contrast CI (not printed in 5.14):** the equal-weight KL(alpha=0) − KL(alpha=0.25) is +0.06909 [+0.06884, +0.06934], a relative reduction of 26.4%.
- **H1 mechanism:** the geometry descriptors are constant within a shape, so adding them shifts each shape's predictions by one offset: +0.09722 (staggered row) and +0.10065 (staggered col), with zero within-shape spread. R^2 on the novel shapes is 0.184 without geometry and 0.234 with it. The test of shape generalization therefore rests on two shapes.
- **H3 primary result:** at layer 9, square, Fourier vs first-order differ on one image (1 gained, 0 lost; exact McNemar p = 1.00). Per-image correctness agrees on 99.95% of images. gamma=1 changes correctness on 5.1% of images.
- **alpha=1 failure:** the per-layer KL increase and the p-weighted correction spread both peak in layers 2–4 (development data, offset 2600). An elementary bound, 0 <= Delta <= sqrt(|R|-1)·sigma, implies the full sigma^2/2 correction must overshoot once sigma > 2·sqrt(3) for 4-patch regions (paper, Appendix C).

### 7.5 Post-freeze runs (pre-registered in docs/PROTOCOL.md, PREREG-2026-11-30)
- **Systems benchmark:** `scripts/benchmark_latency.py`, synthetic inputs only.
- **Development depth sweep:** merge layers 0–11, unused dev images 4200–5199, using `scripts/evaluate_merged_bias_control.py` unmodified.
- **Restore:** see 7.2.

All three run as one job, `slurm/benchmark_and_depth_sweep.sbatch`. Results and the scoring of each prediction will be appended here when available.

### 7.6 Post-freeze results: cluster job 56902 (appended 2026-11-30)
- **Run:** one NVIDIA L40S, finished 2026-11-30 18:41 -06:00. All 10 steps exited 0. Every attempt is logged in `results/runs.jsonl`, and outputs are under `results/jobs/job56902/`. Predictions are scored in docs/PROTOCOL.md ("PREREG-2026-11-30 outcomes"): 18 of 19 claims confirmed.
- **Restore (7.2 resolved):** the rerun reproduced 58.00/58.00 (layer 6) and 60.00/60.00 (layer 9) top-1, with reference 65.50. Reference correctness matches the layers-3/11 archive on 200/200 images, and the manifest is byte-identical. File: `results/merged_inference_imagenetv2_offset2800_n200_layers6-9_seed42.csv`.
- **Latency.** Settings: eager fp32, synthetic inputs, 3 interleaved rounds of 20 warm-up + 100 timed iterations, median.
  - Batch 1: no variant is faster than unmerged; first-order after layer 9 runs at 0.94x.
  - Batch 128, first-order: 1.18x (layer 9), 1.43x (layer 6), 2.55x (layer 0), matching or exceeding the nominal MAC reductions.
  - Fourier alpha=0.25 is slower than unmerged at every layer and batch size: 0.29x at layer 9 and 0.12x at layer 3 (batch 128). Its peak memory is 7854 MiB versus 587 MiB.
  - gamma=1 runs within 2.1% of first-order at batch >= 32.
  - Keeping `freqs_cis` on the CPU changes baseline latency by 3.5% at batch 1 and 0.3% at batch 32.
- **Dev depth sweep** (images 4200–5199, n=1000; reference 68.90%):
  - Square first-order top-1 rises with merge depth, from 31.90% at L=0 to 68.50% at L=11, never dropping more than 1.1 pp between adjacent layers. L=9 gives 65.80%, L=6 gives 60.60%.
  - Fourier is within 0.2 pp (square) and 0.5 pp (disconnected) of first-order for L >= 6.
  - gamma=1 is at least 5.3 pp worse for L <= 6.
- **Provenance** (`results/provenance/job56902/`):
  - The frozen runners and protocol file were written at 23:19:55 and committed at 23:20:09 (-06:00).
  - The four held-out result files were written at 23:21:45, 23:23:06, 23:24:39 and 23:25:58, inside interactive Slurm job 42331 (h100, 20:32–01:19).
  - The bytecode cache of `evaluate_merged_inference.py` records source mtime 22:43:14 and size 14152 bytes, matching the current file. The helper therefore predates the freeze; this is timestamp evidence, not a hash.

### 7.7 Post-hoc follow-ups: cluster job 56908 (appended 2026-11-30)
These runs were pre-registered as PREREG-2026-12-01 in docs/PROTOCOL.md before the job. They use only never-used development images and synthetic inputs; images 7200–7999 remain unused. The job ran on one L40S and all 5 steps exited 0. Gates confirmed that the re-implemented attention equals the original code. 11 of 14 predictions held.

- **Bound-clipped correction:** first-order + min(sigma^2/2, sqrt(|R|-1)·sigma), with no tuned constant.
  - *Attention KL* (images 7000–7199, n=200), equal weight: first-order 0.26604, alpha=0.25 0.19629, clip 0.19951, gamma=1 0.20499, alpha=1 0.32082. Clip therefore recovers about 95% of the tuned alpha=0.25 gain.
  - *Merged top-1* (images 5200–6999, n=1800; reference 71.11%), paired versus first-order:

    | Merge layer | Shape | clip | alpha=0.25 | gamma=1 |
    |---|---|---|---|---|
    | 3 | square | −10.11 [−11.89, −8.33] pp | −2.28 pp | −10.22 pp |
    | 3 | disconnected | −6.89 pp | | |
    | 6 | square | −0.67 pp | | |
    | 6 | disconnected | −1.89 pp | | |
    | >= 9 | both | within ±0.2 pp | | |

  - *Conclusion:* a correction closer to the attention-mass target can be worse for accuracy. Predictions C6 and C7 were refuted.
- **Token budget:** m in {9, 18, 27, 36, 49} 2x2 squares spread over the whole grid, first-order merging, merge layers 0/3/6/9/11 (images 5200–6999). All six predictions held.
  - *Mild merging:* m=9 after layer 9 costs 0.33 pp.
  - *Aggressive merging:* m=49 after layer 0 runs at 4.50x at batch 128 with 12.50% top-1.
  - *Batch 1:* no configuration is more than 1.01x faster.
  - *Operating point (descriptive, chosen after seeing the grid):* at the same ~1.17x batch-128 speed-up, 18 regions after layer 6 reach 69.83%, versus 67.72% for 36 regions after layer 9. The paired difference is +2.11 [+0.78, +3.39] pp.
- **Files:**
  - `results/followup_clipped_kl_imagenetv2_offset7000_n200_seed42.csv`
  - `results/followup_clip_imagenetv2_offset5200_n1800_layers3-6-9-11_seed42.csv`
  - `results/followup_budget_imagenetv2_offset5200_n1800_layers0-3-6-9-11_seed42.csv`
  - `results/jobs/job56908/`

### 7.8 Third follow-up: cluster job 56924 (appended 2026-12-01)
This job was pre-registered as PREREG-2026-12-02. It spent the last reserve images, 7200–7999, on three confirmatory contrasts; everything else is exploratory development data. All 14 steps exited 0, and 16 of 19 claims held (scores in docs/PROTOCOL.md).

- **Confirmatory, small model, n=800:**
  - adaptive r=54 vs random r=54 after layer 6: +2.38 [+0.38, +4.50] pp. **Confirmed.**
  - 18 fixed squares after layer 6 vs 36 after layer 9: +2.00 [+0.00, +4.00] pp. Same size as on development (+2.11), but **not confirmed**: the lower bound is 0.
  - adaptive vs fixed 18 squares after layer 6: +0.38 [−1.50, +2.12] pp. **Not confirmed.**
- **Adaptive merging on development images 5200–6999** (n=1800):
  - Adaptive beats random at every depth and budget: up to +22.06 pp after layer 3 at 116 tokens; +3.11 pp after layer 6 at 143 tokens.
  - Adaptive beats fixed squares mainly when merging is early: +2.89 [+1.44, +4.39] pp after layer 3 at 143 tokens, but +0.33 [−0.78, +1.56] pp after layer 6.
- **Scale** (images 5200–6999, alpha and gamma transferred from Small):
  - Reference top-1: Small 71.11%, Base 73.33%, Large 75.33%.
  - Equal-weight attention KL, first-order → alpha=0.25 → alpha=1: Base 0.638 → 0.565 → 0.706; Large 0.355 → 0.280 → 0.434.
  - Fourier vs first-order top-1 differs by at most 0.11 pp from mid-depth on, for both models.
  - The cost of 36 merged squares at three-quarter depth is Small 3.39, Base 1.00 and Large 1.00 pp.
- **Latency (batch 128):**
  - bf16 roughly halves the unmerged latency: Small 72.7 → 39.8 ms, Base 226.4 → 104.9 ms, Large 729.3 → 301.0 ms.
  - Merging keeps its relative gain: Small budget-36 after L9 is 1.20x in bf16 vs 1.17x in fp32.
  - Base and Large reach 1.17x (budget-36 at three-quarter depth), and 4.41x and 4.15x (budget-49 at layer 0).
- **Files:** `results/followup3_*` (8 CSVs) and `results/jobs/job56924/`.

### 7.9 Fourth follow-up: ImageNet-1k validation, cluster job 57727 (appended 2026-12-05)
This job was pre-registered as PREREG-2026-12-03. It used the 50,000 ImageNet-1k validation images (Hugging Face `ILSVRC/imagenet-1k`, revision `49e2ee26`; manifest hash in `results/imagenet1k_val_summary.json`). The project had never used them; ImageNetV2 was not used. All 7 steps exited 0, and 8 of 9 claims held.

- **Uncompressed top-1** (all 50,000 images): Small 80.99% (reported 80.9%), Base 83.73%, Large 84.58%.
- **Confirmatory contrasts** (small model, positions 0–9999, n=10,000):

  | Contrast | Paired difference | Outcome |
  |---|---|---|
  | 18 squares after L6 − 36 squares after L9 | +0.92 [+0.43, +1.40] pp | confirmed |
  | adaptive r=54 − random r=54 after L6 | +2.28 [+1.77, +2.81] pp | confirmed |
  | adaptive r=54 − fixed 18 squares after L6 | +0.33 [−0.11, +0.78] pp | not confirmed |
  | Fourier alpha=0.25 − first-order at L9 (square) | +0.01 [−0.02, +0.04] pp | equivalence confirmed |
  | merging cost of 36 squares after L9 | 1.92 [1.46, 2.39] pp | in predicted range |

- **Attention KL** (positions 10000–10499, n=500), equal weight: first-order 0.2639, alpha=0.25 0.1941, alpha=1 0.3193. On square regions gamma=1 (0.1376) beats alpha=0.25 (0.1605).
- **Files:** `results/followup4_*` (5 CSVs), `results/imagenet1k_val_summary.json`, `results/jobs/job57727/`.
