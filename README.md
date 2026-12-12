# When Does Spatial Extent Matter in Merged-Token Vision Transformers?

Deepanshu Raj and Shiva Tipireddy

University of Chicago — Deep Learning Systems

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

## Repository Structure

| Directory | Description |
|---|---|
| src/ | Fourier moments and computational cost models |
| scripts/ | Experimental implementations and evaluation |
| analysis/ | Statistical analysis and figure generation |
| results/ | Experimental results and associated metadata |
| figures/ | Research visualizations |
| tests/ | Correctness and reproducibility tests |
| slurm/ | GPU experiment launchers |
| docs/ | Artifact inventory and protocol verification |

## Quick Start

The reported statistics and figures can be reproduced from
the included experimental results without a GPU.

Requires Python 3.12.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-analysis.txt

    python scripts/check_frozen.py
    python -m analysis.build numbers
    python -m analysis.build figures

See REPRODUCIBILITY.md for complete instructions.

## Research Records

- [Experimental record](docs/EXPERIMENTS.md)
- [Hypotheses and predictions](docs/PROTOCOL.md)
- [Frozen evaluation protocol](results/final_holdout_protocol.json)
- [Artifact inventory](docs/ARTIFACTS.md)
- [Numerical verification](docs/NUMBERS_CHECK.md)
- [AI use and author contributions](AI_DISCLOSURE.md)
