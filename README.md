# When Does Spatial Extent Matter in Merged-Token Vision Transformers?

[Deepanshu Raj](https://github.com/deepanshu-Raj) · [Shiva Tipireddy](https://github.com/t-srk)

University of Chicago · December 2026

<p align="center">
  <a href="poster/Poster-RoPE-ViT-SpatialExtent.pdf">
    <img src="poster/Poster-RoPE-ViT-SpatialExtent.png" alt="Research poster" width="100%">
  </a>
</p>

<p align="center">
  <a href="poster/Poster-RoPE-ViT-SpatialExtent.pdf">Research Poster (PDF)</a>
</p>

## Overview

We investigate how spatial geometry influences attention
approximation and classification accuracy when image patches
are merged in pretrained rotary-position-encoded Vision
Transformers (RoPE-ViTs).

Our experiments examine three questions:

- Does geometry predict attention approximation error beyond
  region size and measured content dispersion?
- Can Fourier-moment variance correction improve attention fidelity?
- Do improvements in attention fidelity translate into better
  classification accuracy and computational efficiency?

## Key Findings

- Geometry reduces prediction MSE by 6.1% on two novel
  region geometries.
- Shrunk Fourier variance correction reduces mean attention
  KL divergence by 26.4%.
- Improved attention fidelity yields only a 0.05 percentage-point
  classification gain in the primary held-out comparison.
- The implemented Fourier correction introduces substantial
  computational and memory overhead.

## Code Map

```text
src/ropevit/
├── region_moments.py     Fourier region moments and logit statistics
└── cost_model.py         Computational cost estimates

scripts/                  Model evaluation and experimental pipelines
analysis/                 Statistical analysis and figure generation
slurm/                    GPU experiment orchestration
configs/                  Experimental configurations
results/                  Experimental records and numerical summaries
figures/                  Research figures
poster/                   Research poster
docs/                     Experimental protocol and numerical verification
tests/                    Mathematical and implementation tests
```

## Spatial Geometry and Attention Error

Rotary positional embeddings encode spatial relationships within
attention keys. Merging patches therefore introduces an approximation
whose error depends on both region size and spatial arrangement.

<p align="center">
  <img src="figures/s01_partitions.png" alt="Size-matched region partitions" width="65%">
</p>

We compare partitions at identical region sizes and token counts,
varying their spatial geometry while retaining the same input images.

<p align="center">
  <img src="figures/s04_h1_geometry.png" alt="Held-out geometry prediction results" width="85%">
</p>

Adding geometric descriptors reduces held-out prediction MSE by
**6.1%** on two novel region shapes, beyond size and content features.
This establishes predictive utility rather than causal separation
of positional and content effects.

## Fourier Correction

The exact regional attention logit contains a Jensen gap omitted
by the first-order approximation. We estimate the missing term
using Fourier positional moments and shared regional key content.

<p align="center">
  <img src="figures/s05_h2_test.png" alt="Held-out attention KL across correction methods" width="80%">
</p>

A development-selected shrinkage coefficient of 0.25 reduces mean
attention KL by **26.4%**. However, a calibrated size-only bias
performs better on compact regions, and the unscaled variance
correction is unstable.

## Downstream Accuracy

We evaluate actual merged-token inference by reducing 197 tokens
to 89 and processing the remaining transformer blocks using
region-aware attention.

<p align="center">
  <img src="figures/s08_h3_depth.png" alt="Classification accuracy across merge depths" width="85%">
</p>

Despite improved attention fidelity, the Fourier correction
produces only **+0.05 percentage points** of top-1 improvement
in the primary held-out configuration, below the hypothesized
+0.5 percentage-point target.

ImageNet-1k replication similarly yields a negligible improvement
of +0.01 percentage points.

## Computational Efficiency

<p align="center">
  <img src="figures/s12_latency.png" alt="Measured GPU inference latency" width="85%">
</p>

On an NVIDIA L40S at batch size 128, merging after layer 9 achieves
**1.18×** baseline speed with first-order attention, compared with
**0.29×** using the Fourier correction.

Follow-up experiments suggest that selecting what and when to merge
offers greater practical benefits than correcting local attention
distributions alone.

## Reproduce

The committed experimental records support statistical analysis and
figure generation without repeating GPU experiments.

Requires Python 3.12.

```bash
sha256sum -c MANIFEST.sha256

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt

python -m analysis.build numbers
python -m analysis.build figures
python -m analysis.build docs
python scripts/check_frozen.py
```

Full model and dataset preparation, GPU experiments, and environment
configuration are documented in the reproduction guide.

- [Reproduction instructions](REPRODUCIBILITY.md)
- [Experimental methodology and results](docs/EXPERIMENTS.md)
- [Experimental protocol](docs/PROTOCOL.md)
- [Frozen evaluation protocol](results/final_holdout_protocol.json)
- [Artifact inventory](docs/ARTIFACTS.md)
- [Numerical verification](docs/NUMBERS_CHECK.md)

## Citation

```bibtex
@misc{raj2026spatialextent,
  title  = {When Does Spatial Extent Matter in Merged-Token Vision Transformers?},
  author = {Raj, Deepanshu and Tipireddy, Shiva},
  year   = {2026},
  url    = {https://github.com/deepanshu-Raj/RoPE-ViT-SpatialExtent}
}
```

## Acknowledgements

We thank the CMSC 35200 course staff at the University of Chicago
for their feedback.

[AI Disclosure](AI_DISCLOSURE.md)
