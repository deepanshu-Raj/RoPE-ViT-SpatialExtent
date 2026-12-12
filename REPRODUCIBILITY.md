# Reproducibility

## 1. Reproducing Reported Results

The repository includes per-image experimental results,
benchmark measurements, dataset manifests and evaluation
configurations. The statistical analysis does not require
model checkpoints, image datasets or a GPU.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt

python scripts/check_frozen.py
python -m analysis.build numbers
python -m analysis.build figures
python -m analysis.build docs
```

The numerical pipeline recomputes 2,050 statistics, including
213 values checked against the experimental record.

Generated statistics are stored in results/paper_numbers.json.

## 2. Correctness Tests

With the analysis environment activated:

```sh
python -m pytest -q \
    --ignore=tests/test_region_moments.py \
    --deselect=tests/test_followup3.py::test_bipartite_regions_partition_the_grid
```

The excluded tests additionally require PyTorch. Run them
in an environment containing both the GPU and analysis
dependencies:

```sh
python -m pytest -q tests/test_region_moments.py \
    tests/test_followup3.py::test_bipartite_regions_partition_the_grid
```

## 3. GPU Environment

Original experiments used the University of Chicago Cronus
cluster with NVIDIA L40S and H100 NVL GPUs.

Reference software:

| Component | Version |
|---|---|
| Python | 3.12.12 |
| PyTorch | 2.14.1+cu130 |
| TorchVision | 0.29.1+cu130 |
| CUDA | 13.0 |
| timm | 1.0.22 |
| Hugging Face Hub | 2.4.0 |

Create a separate GPU environment:

```sh
python -m venv .venv-gpu
source .venv-gpu/bin/activate

python -m pip install torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu130

python -m pip install timm==1.0.22 huggingface_hub==2.4.0
python -m pip install -r requirements-analysis.txt
```

Historical environment snapshots are available under results/jobs/.

## 4. Models

Clone the pinned upstream RoPE-ViT implementation:

```sh
mkdir -p .cache/upstream

git clone https://github.com/naver-ai/rope-vit.git \
    .cache/upstream/rope-vit

git -C .cache/upstream/rope-vit checkout \
    48d8df50250056a837672609bf764d80fb545869

export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export PYTHONPATH="$PWD"

python scripts/model_zoo.py --download small base large
```

Checkpoint identifiers and revisions are pinned in
scripts/model_zoo.py.

## 5. Datasets

### ImageNetV2

Source:
https://huggingface.co/datasets/vaishaal/ImageNetV2

Use the MatchedFrequency variant and extract it under:

    data/imagenetv2/imagenetv2-matched-frequency-format-val/

The original archive SHA-256 is:

    f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c

Image selection uses seed 42.

| Split | Image indices | Count |
|---|---|---:|
| Exploratory | 0–2399 | 2,400 |
| Development | 2400–7999 | 5,600 |
| Held-out | 8000–9999 | 2,000 |

### ImageNet-1k

Source:
https://huggingface.co/datasets/ILSVRC/imagenet-1k

Accept the dataset access terms and authenticate with
Hugging Face before downloading.

```sh
python -m pip install pyarrow
python scripts/prepare_imagenet1k_val.py
```

The dataset revision is pinned in the preparation script.
Dataset images and model weights are not distributed here.

## 6. Frozen Held-Out Experiments

Run GPU experiments in a separate reproduction checkout
to avoid overwriting the released experimental records.

```sh
python scripts/check_frozen.py

python scripts/final_geometry_generalization.py \
    --train-offset 3000 --train-images 200 \
    --eval-offset 8000 --eval-images 2000 \
    --batch-size 4 --seed 42

python scripts/final_variance_correction.py \
    --num-images 2000 --offset 8000 \
    --batch-size 4 --seed 42

python scripts/final_size_bias_control.py \
    --train-offset 3600 --train-images 200 \
    --eval-offset 8000 --eval-images 2000 \
    --batch-size 4 --seed 42

python scripts/final_merged_classification.py \
    --num-images 2000 --offset 8000 \
    --batch-size 4 --merge-layers 6 9 11 \
    --shapes square disconnected --seed 42
```

The remaining experimental commands and configurations
are documented in docs/EXPERIMENTS.md.

## 7. Systems and Follow-Up Experiments

Slurm launchers are provided in slurm/ for:

- Latency, throughput, memory and depth sweeps.
- Variance clipping and token-budget experiments.
- Adaptive merging and model-scale comparisons.
- ImageNet-1k validation experiments.

The launchers use the Cronus configuration by default.
Adjust the partition, scheduler settings and GPU environment
for other clusters.

Several launchers skip experiments when their output files
already exist. Archive the relevant outputs outside the
reproduction checkout before requesting fresh executions.

## 8. Protocol Integrity and Provenance

The four frozen evaluation runners and their development
sources retain their original hashes. Verification checks
all eight hashes and four runner re-derivations.

Historical dependency verification is preserved in
docs/frozen_provenance.json.

One imported helper, scripts/evaluate_merged_inference.py,
was first committed after the protocol freeze. Its exact
contents at the time of the original evaluation cannot be
established by the frozen runner hashes alone.

The original experiment and prediction records are retained
to distinguish exploratory, development-selected, held-out
and follow-up analyses.

Historical execution metadata records checksums at the time of measurement. MANIFEST.sha256 verifies the distributed artifacts.

## 9. Limitations

The variance correction estimates positional logit variance
under shared regional key content. Bounds derived for true
within-region logit variance do not automatically establish
the behavior of this estimator.

The reported statistics and CPU correctness tests were
validated during release preparation. Full GPU experiments
were not rerun as part of that validation.

GPU timing and memory measurements are hardware-,
precision- and implementation-dependent.

Historical execution logs have machine-specific repository paths redacted.
