# Experimental Protocol

## Hypotheses

- H1: Geometry predicts first-order KL beyond region size.
- H2: Geometry-only variance correction reduces KL.
- H3: Practical correction improves top-1 by at least 0.5 pp.

## Evaluation Decisions

- Initial P0 quantitative predictions and H1/H2 negligible-effect
  thresholds were not specified.
- Alpha=0.25, gamma=1, evaluation geometries and the primary H3
  configuration were selected on development data.
- The evaluation protocol was frozen on November 18, 2026.
- ImageNetV2 indices 8000–9999 constitute the held-out test set.
- Confidence intervals use paired image-level bootstrap resampling.
- The evaluated Fourier estimator also depends on shared key content.
- Follow-up experiments were designed after the primary evaluation.
  Their predictions were drafted with assistance and reviewed by an author.

Exact configurations and runner checksums are recorded in the
[frozen protocol](../results/final_holdout_protocol.json).

## Follow-up Predictions and Outcomes

### PREREG-2026-11-30

Systems benchmarking and depth sweep. Job 56902. Synthetic inputs and development images 4200–5199.

| ID | Confidence | Prediction | Outcome | Observation |
|---|---|---|---|---|
| P1 | high | Noise floor: `harness_L12` has S in [0.95, 1.05] at every B. | confirmed | harness S = 0.962, 0.990, 0.992, 1.005 |
| P2 | medium | The re-implemented attention costs at most 15% at the same token count: `singleton_L0` has S in [0.85, 1.05] at every B. | confirmed | singleton_L0 S = 1.002, 0.975, 0.980, 0.993 |
| P3 | medium-high | Batch 1 is launch-bound: first-order S <= 1.25 at B = 1 for every L, far below the nominal 1/(1 - r_nom). | confirmed | max first-order S at B=1 = 1.003 |
| P4 | medium | Batch 128 approaches the nominal savings: first-order realized reduction 1 - 1/S is in [0.7 r_nom, r_nom + 0.05] for L in {0, 3, 6, 9}. | confirmed | realized reduction L0 60.8% (nom 56.8), L3 45.4% (nom 42.6), L6 30.0% (nom 28.4), L9 14.9% (nom 14.2) |
| P5 | high | First-order S is non-decreasing in B for every L <= 9 (tolerance 0.03). | confirmed | 10/10 layers non-decreasing in B |
| P6 | high | **The Fourier alpha=0.25 correction is slower than the unmerged baseline**: S < 1 for every L in {3, 6, 9, 11} and every B. Its nominal cost is +3.8 to +34.6 % MACs, and it materializes complex64 intermediates of about 12.2 MB per image per merged block. | confirmed | max Fourier S = 0.851 |
| P6b | medium | At B = 128, the Fourier/baseline latency ratio is >= 1.3 at L = 11 and >= 3.0 at L = 3, well above the nominal ratios (1.04 and 1.35), because the branch is memory-bound. | confirmed | Fourier/baseline at B=128: L11 1.79, L3 8.25 |
| P7 | high | At B >= 32, the gamma=1 size bias is within +/- 5 % of first-order latency at the same L. At B = 1 it is at most 15 % slower (extra small kernels). | confirmed | max abs(size/first - 1) B>=32 2.1%, B=1 slowdown 9.7% |
| P8 | high | Shape does not affect latency: `first_L6_disconnected` / `first_L6` latency ratio is in [0.97, 1.03] at every B. | confirmed | disconnected/square = 0.999, 1.001, 1.002, 0.999 |
| P9 | high | Peak memory at B = 128: Fourier is >= 3x the baseline at every L. First-order is between 0.5x and 1.1x the baseline. | confirmed | Fourier mem ratio min 13.36; first-order range 0.66-1.00 |
| P10 | medium | Leaving `freqs_cis` on the CPU (the upstream default, one host-to-device copy per forward) changes baseline latency by < 5 % at B = 1 and B = 32. | confirmed | baseline change 3.5%, 0.3% |
| R1 | high | Top-1 reproduces 58.00 / 58.00 (layer 6, alpha 0 / 0.25) and 60.00 / 60.00 (layer 9), with reference 65.50, each within +/- 0.5 pp (one image). Reference predictions match the surviving layers-3/11 archive on >= 199 of 200 images, and the manifest is byte-identical. | confirmed | L6 a0: 58.00, L6 a0.25: 58.00, L9 a0: 60.00, L9 a0.25: 60.00; ref 65.50; agree 200/200 |
| D1 | medium | Uncompressed reference top-1 is in [63, 73] %. | confirmed | reference 68.90% |
| D2 | medium-high | Square first-order top-1 never drops by more than 2.0 pp between adjacent merge layers as L increases. Also top1(L=11) - top1(L=6) >= 4 pp and top1(L=6) - top1(L=3) >= 15 pp. | confirmed | max adjacent drop 1.10 pp; L11-L6 7.90; L6-L3 26.50 |
| D3 | medium | Square first-order minus reference is in [-2, +1] pp at L = 11, in [-8, -1.5] pp at L = 9 and in [-15, -5] pp at L = 6, and is <= -25 pp at L = 3. Low confidence: top-1 at L = 0 is below 30 %. | confirmed | L3 -34.80, L6 -8.30, L9 -3.10, L11 -0.40 pp vs reference |
| D3-low | medium | Square first-order minus reference is in [-2, +1] pp at L = 11, in [-8, -1.5] pp at L = 9 and in [-15, -5] pp at L = 6, and is <= -25 pp at L = 3. Low confidence: top-1 at L = 0 is below 30 %. | refuted | L0 square first-order top-1 31.90% (predicted < 30%) |
| D4 | high | Disconnected first-order top-1 <= square first-order top-1 at every L <= 9. | confirmed | disconnected <= square for L<=9 |
| D5 | medium | \|Fourier - first-order\| <= 1.0 pp for square and <= 1.5 pp for disconnected, at every L >= 6. No prediction for L <= 5. | confirmed | max abs(Fourier - first) L>=6: square 0.20, disc 0.50 |
| D6 | medium | Square gamma=1 minus first-order is <= -2 pp at every L <= 6, and in [-1, +3] pp at L = 11. | confirmed | max gamma-first for L<=6 -5.30; L11 -0.60 |

**Confirmed: 18/19.**

### PREREG-2026-12-01

Clipped correction and token budgets. Job 56908. Predictions recorded November 30. Development images 5200–7199.

| ID | Confidence | Prediction | Outcome | Observation |
|---|---|---|---|---|
| C1 | high | Clip KL is below the unshrunk alpha=1 KL on every shape. | confirmed | clip < alpha=1 on square 0.1669/0.2050, horizontal 0.1896/0.2464, vertical 0.1954/0.2433, disconnected 0.2462/0.5886 |
| C2 | medium | Clip KL is below first-order (alpha=0) KL on every shape. | confirmed | clip < first-order on square 0.1669/0.1721, horizontal 0.1896/0.2217, vertical 0.1954/0.2513, disconnected 0.2462/0.4190 |
| C3 | medium | Equal-weight clip KL is at most 1.15 × the alpha=0.25 KL: the tuning-free method nearly matches the tuned shrinkage. | confirmed | equal-weight clip 0.19951 vs 1.15 x alpha=0.25 0.22573 |
| C4 | low | Clip beats alpha=0.25 on disconnected regions. | refuted | disconnected clip 0.24620 vs alpha=0.25 0.24439 |
| C5 | medium | The size-only gamma=1 still beats clip on square regions. | confirmed | square gamma=1 0.13935 vs clip 0.16692 |
| C6 | high | abs(clip − first-order) is at most 1.0 pp at every merge layer >= 6, for both square and disconnected: accuracy is unaffected. | refuted | max abs(clip - first) for L>=6: 1.89 pp |
| C7 | medium | abs(clip − first-order) is at most 2.0 pp at merge layer 3. | refuted | L3 clip - first: -6.89, -10.11 |
| C8 | high | Uncompressed reference top-1 is in [63, 73]%. | confirmed | reference 71.11% |
| B1 | high | At every merge layer, top-1 is non-increasing in m (1 pp tolerance). | confirmed | top-1 non-increasing in m at each L (1 pp tolerance) |
| B2 | medium | At layer 9, m=9 (170 tokens) costs at most 1.5 pp versus the reference, and m=49 (50 tokens) costs at least 5 pp. | confirmed | L9: m=9 costs 0.33 pp, m=49 costs 5.44 pp |
| B3 | medium | At layer 9, budget m=36 (squares spread over the whole grid) is within 2 pp of the original square-36 partition (top-left 12×12 block) on the same images. | confirmed | L9 budget36 67.72% vs square-36 67.78% |
| B4 | high | Batch-128 speed-up is non-decreasing in m for every L <= 9 (0.03 tolerance). | confirmed | batch-128 speed-up non-decreasing in m for L<=9 (0.03 tolerance) |
| B5 | medium | m=49 merged after layer 0 reaches at least 3.0× speed-up at batch 128. The nominal reduction is 4.2×, and 89 tokens gave 2.55×. | confirmed | budget49 L0 at batch 128: 4.50x |
| B6 | high | At batch 1, no budget variant is more than 1.10× faster than unmerged. | confirmed | max batch-1 speed-up 1.01x |

**Confirmed: 11/14.**

### PREREG-2026-12-02

Adaptive merging and model scaling. Job 56924. Predictions recorded November 30. Reserve images 7200–7999 for K1–K3. Other comparisons are exploratory. Directional 95% CIs must exclude zero; 98.3% Bonferroni-adjusted CIs are also reported.

| ID | Confidence | Prediction | Outcome | Observation |
|---|---|---|---|---|
| K1 | medium-high | 18 fixed squares merged after layer 6 beat 36 fixed squares after layer 9 (the same speed, about 1.17x). | refuted | fixed18@L6 - fixed36@L9 = +2.00 [+0.00, +4.00] pp; Bonferroni 98.3% [-0.38, +4.50] (n=800) |
| K2 | medium | Adaptive r=54 after layer 6 beats fixed 18 squares after layer 6 (same 143 tokens). | refuted | adaptive54@L6 - fixed18@L6 = +0.38 [-1.50, +2.12] pp; Bonferroni 98.3% [-1.75, +2.62] (n=800) |
| K3 | high | Adaptive r=54 after layer 6 beats random matching r=54 after layer 6. | confirmed | adaptive54@L6 - random54@L6 = +2.38 [+0.38, +4.50] pp; Bonferroni 98.3% [+0.00, +5.00] (n=800) |
| A1 | high | Adaptive beats random at every (L, r) in {3, 6, 9} x {27, 54, 81}. | confirmed | adaptive - random: L3r27 +3.94, L3r54 +9.06, L3r81 +22.06, L6r27 +2.06, L6r54 +3.11, L6r81 +7.72, L9r27 +0.83, L9r54 +1.00, L9r81 +3.22 |
| A2 | medium | Adaptive is at least as good as fixed squares (within −0.5 pp) at every (L, r). | confirmed | adaptive - fixed: L3r27 +1.28, L3r54 +2.89, L3r81 +2.22, L6r27 +0.39, L6r54 +0.33, L6r81 +2.00, L9r27 +0.17, L9r54 -0.06, L9r81 +0.56 |
| A3 | medium | At layer 6, the adaptive advantage over fixed grows with merging: Δ(r=81) > Δ(r=27). | confirmed | L6 adaptive-fixed r81 +2.00 vs r27 +0.39 |
| S1 | high | Uncompressed top-1 on images 5200–6999 orders Small < Base < Large. | confirmed | reference top-1 small 71.11, base 73.33, large 75.33 |
| S2-base | high | For Base and Large, alpha=0.25 lowers equal-weight KL versus first-order, and alpha=1 is worse than alpha=0.25. | confirmed | eq KL a0 0.6378, a025 0.5654, a1 0.7058 |
| S3-base | medium | For Base and Large, the transferred gamma=1 still beats first-order KL on square regions. | confirmed | square KL g1 0.5244 vs a0 0.5416 |
| S4-base | high | For Base and Large, abs(Fourier − first-order) top-1 is at most 1.0 pp at every merge layer from mid-depth on (Base L>=6, Large L>=12): H3 replicates. | confirmed | max abs(Fourier - first) at L>=6: 0.11 pp |
| S2-large | high | For Base and Large, alpha=0.25 lowers equal-weight KL versus first-order, and alpha=1 is worse than alpha=0.25. | confirmed | eq KL a0 0.3550, a025 0.2796, a1 0.4337 |
| S3-large | medium | For Base and Large, the transferred gamma=1 still beats first-order KL on square regions. | confirmed | square KL g1 0.2338 vs a0 0.2533 |
| S4-large | high | For Base and Large, abs(Fourier − first-order) top-1 is at most 1.0 pp at every merge layer from mid-depth on (Base L>=6, Large L>=12): H3 replicates. | confirmed | max abs(Fourier - first) at L>=12: 0.11 pp |
| S5 | low-medium | Larger models lose less accuracy from merging 36 squares at three-quarter depth (Small L9, Base L9, Large L18): drop(Large) < drop(Base) < drop(Small). | refuted | budget-36 drop at 3/4 depth: small 3.39 pp, base 1.00 pp, large 1.00 pp |
| T1 | high | Under bf16, the Small unmerged model at batch 128 is faster than in fp32 (72.7 ms in job 56902). | confirmed | small baseline batch 128: bf16 39.8 ms vs fp32 72.7 ms |
| T2 | medium | The Small budget-36/L9 batch-128 speed-up under bf16 is within ±10% of its fp32 value. | confirmed | budget36 L9 speed-up bf16 1.20x vs fp32 1.17x |
| T3-base | high | For Base and Large in fp32 at batch 128, budget-36 at three-quarter depth gives at least 1.10x, and budget-49 at layer 0 gives at least 3.0x. | confirmed | batch 128: budget36 L9 1.17x, budget49 L0 4.41x |
| T3-large | high | For Base and Large in fp32 at batch 128, budget-36 at three-quarter depth gives at least 1.10x, and budget-49 at layer 0 gives at least 3.0x. | confirmed | batch 128: budget36 L18 1.17x, budget49 L0 4.15x |
| T4 | medium | Base at batch 1 (fp32): no merged variant is faster than 1.15x. | confirmed | base batch-1 best speed-up 1.00x |

**Confirmed: 16/19.**

### PREREG-2026-12-03

ImageNet-1k replication. Job 57727. Predictions recorded December 1. Accuracy contrasts: 10,000 images; KL: 500 images; baseline accuracy: 50,000 images. K1–K3 require directional 95% CIs excluding zero.

| ID | Confidence | Prediction | Outcome | Observation |
|---|---|---|---|---|
| R0 | high | Small, uncompressed, all 50,000 images: top-1 within ±0.5 pp of the reported 80.9%. This also validates the label alignment. | confirmed | small top-1 80.99% vs reported 80.9% |
| R1 | high | Uncompressed top-1 orders Small < Base < Large. | confirmed | small 80.99%, base 83.73%, large 84.58% |
| K1 | medium-high | 18 fixed squares after layer 6 beat 36 fixed squares after layer 9 (equal speed). | confirmed | +0.92 [+0.43, +1.40] pp (n=10000) |
| K2 | low-medium | Adaptive r=54 after layer 6 beats fixed 18 squares after layer 6. | refuted | +0.33 [-0.11, +0.78] pp (n=10000) |
| K3 | high | Adaptive r=54 after layer 6 beats random matching r=54 after layer 6. | confirmed | +2.28 [+1.77, +2.81] pp (n=10000) |
| E1 | high | H3 replicates as an equivalence: Fourier alpha=0.25 minus first-order (layer 9, square) has a 95% CI entirely inside (−0.5, +0.5) pp. | confirmed | Fourier - first, L9 square: +0.01 [-0.02, +0.04] pp |
| E4 | medium | Merging 36 squares after layer 9 costs between 1 and 5 pp versus uncompressed (n=10,000). | confirmed | uncompressed - 36 squares after L9: +1.92 [+1.46, +2.39] pp |
| E2 | high | H2 replicates: equal-weight KL is lower with alpha=0.25 than alpha=0, and alpha=1 is worse than alpha=0.25 (n=500). | confirmed | eq KL a0 0.2639, a025 0.1941, a1 0.3193 |
| E3 | medium | On square regions, the size-only gamma=1 beats alpha=0.25 in KL. | confirmed | square KL g1 0.1376 vs a025 0.1605 |

**Confirmed: 8/9.**

