# Solu-opt: PPO-Guided Masked-Absorbing Diffusion for Rapid Peptide Solubility Engineering

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Solu-opt is a property-driven peptide generative framework that integrates **masked-absorbing discrete diffusion models** with **curriculum-based proximal policy optimization (PPO)** to enable rapid, controllable solubility modulation of peptide therapeutics and hormones while strictly preserving secondary structures.

## Overview

Beyond target binding affinity, critical physicochemical properties—such as solubility, thermostability, and aggregation propensity—must be simultaneously optimized to ensure manufacturability, formulation viability, and therapeutic efficacy. Solu-opt addresses this challenge through a self-contained two-stage training paradigm:

1. **Offline Incremental Learning**: A bidirectional Transformer denoiser is trained to reconstruct masked amino acid sequences conditioned on secondary structure and solubility, establishing foundational generative capabilities.
2. **Curriculum-Guided PPO Fine-tuning**: Dual end-to-end discriminators serve as on-policy reward estimators, progressively guiding the model from preliminary solubility adjustment to strict threshold optimization via an easy-to-hard curriculum.

The framework is rigorously validated through a **comparative Monte Carlo baseline protocol**, which quantifies the generative improvement of trained models against a zero-knowledge uniform-sampling baseline.

## Key Features

- **Controllable Solubility Optimization**: Directionally adjust peptide solubility (increase or decrease) with user-specified guidance factors.
- **Structure-Preserving Generation**: Maintains native secondary structure motifs (α-helix, β-sheet, coil) via ESMFold-predicted structural constraints.
- **Curriculum-Based PPO**: Self-contained two-stage training ensures stable convergence and avoids early-stage collapse.
- **Monte Carlo Validation**: Standardized statistical framework for assessing generative capability boundaries.
- **High Throughput**: Generates optimized peptide variants at ~2.1 seconds per sequence on a single GPU.

## Installation

### Environment Setup

We recommend using [Conda](https://docs.conda.io/) for environment management. Create the environment from the provided `environment.yml`:

```yaml
name: esmfold
channels:
  - conda-forge
  - bioconda
  - pytorch
dependencies:
  - conda-forge::python=3.7
  - conda-forge::setuptools=59.5.0
  - conda-forge::pip
  - conda-forge::openmm=7.5.1
  - conda-forge::pdbfixer
  - conda-forge::cudatoolkit==11.3.*
  - conda-forge::einops
  - conda-forge::fairscale
  - conda-forge::omegaconf
  - conda-forge::hydra-core
  - conda-forge::pandas
  - conda-forge::pytest
  - bioconda::hmmer==3.3.2
  - bioconda::hhsuite==3.3.0
  - bioconda::kalign2==2.04
  - pytorch::pytorch=1.12.*
  - pip:
      - biopython==1.79
      - deepspeed==0.5.9
      - dm-tree==0.1.6
      - ml-collections==0.1.0
      - numpy==1.21.2
      - PyYAML==5.4.1
      - requests==2.26.0
      - scipy==1.7.1
      - tqdm==4.62.2
      - typing-extensions==3.10.0.2
      - pytorch_lightning==1.5.10
      - wandb==0.12.21
      - git+https://github.com/NVIDIA/dllogger.git
```

Run:
```bash
conda env create -f environment.yml
conda activate esmfold
```

### Clone Repository

```bash
git clone https://github.com/yourusername/Solu-opt.git
cd Solu-opt
pip install -e .
```

## Quick Start

### 1. Pre-training / Incremental Learning
Train the masked diffusion denoiser on peptide sequence-structure-solubility data:
```bash
python train_incremental.py \
  --data_path data/peptide_dataset.csv \
  --save_dir checkpoints/incremental \
  --epochs 50
```

### 2. PPO-Guided Fine-tuning
Optimize the denoiser for solubility modulation using curriculum PPO:
```bash
python train_ppo.py \
  --ckpt checkpoints/incremental/best.pt \
  --solubility_target 0.8 \
  --curriculum easy-to-hard \
  --save_dir checkpoints/ppo
```

### 3. Inference / Peptide Optimization
Generate solubility-optimized variants for a template peptide:
```bash
python optimize.py \
  --template_seq "KTFEDTKVKVMEKTEVTVWDGRTVLEMT" \
  --template_struct "HHHHHHHHHHHHHHCCCCCCHHHHHHHHH" \
  --target_solu 0.8 \
  --ckpt checkpoints/ppo/final.pt \
  --num_variants 1000 \
  --output results/optimized_sequences.csv
```

### 4. Comparative Monte Carlo Validation
Evaluate model improvement against the zero-knowledge baseline:
```bash
python evaluate_mc.py \
  --model_ckpt checkpoints/ppo/final.pt \
  --baseline_ckpt checkpoints/untrained.pt \
  --templates data/test_templates.csv \
  --n_samples 1000 \
  --output results/mc_validation.json
```

## Project Structure

```
Solu-opt/
├── data/                   # Training and test datasets
├── models/                 # Model architectures (diffusion, PPO, discriminators)
├── train_incremental.py    # Offline incremental learning script
├── train_ppo.py            # Curriculum PPO fine-tuning script
├── optimize.py             # Inference and peptide optimization
├── evaluate_mc.py          # Monte Carlo validation framework
├── utils/                  # Helper functions for data processing and metrics
├── checkpoints/            # Model checkpoints
├── results/                # Output sequences and evaluation metrics
└── environment.yml         # Conda environment specification
```

## Citation

If you use Solu-opt in your research, please cite:

```bibtex
@article{Liao2026Solu-opt,
  title={Solu-opt: PPO-Guided Masked-Absorbing Diffusion for Rapid Peptide Solubility Engineering},
  author={Liao, Sisheng and Xu, Gang and Li, Jin and Ma, Jianpeng},
  year={2026},
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

This work was supported by [Funding Source]. We thank the developers of ESM-2, ESMFold, and PyTorch for their open-source contributions to the community.
