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

## Project Structure

solu-opt/
    ├── training/                          # Pre-training, incremental learning, and PPO training scripts
    │   └── ...
    ├── solu_regression/                   # Solubility probability regression discriminator (SoluReg) implementation
    │   └── ...
    ├── solu_regression_weights/           # SoluReg model checkpoints
    │   └── ...
    ├── models/                            # Solu-opt model implementation
    │   └── ...
    ├── models_weights/                    # Solu-opt model checkpoints
    │   └── ...
    ├── diffusion/                         # Diffusion framework implementation
    │   └── ...
    ├── infering/                          # Inference scripts
    │   ├── infering.ipynb                 # Comparative inference: PPO, incremental, and no-prior-knowledge models
    │   └── ...                            # PPO-only inference
    ├── dsspclassifier/                    # DSSP-classifier secondary structure classification discriminator implementation
    │   └── ...
    ├── dsspclassifier_weights/            # DSSP-classifier model checkpoints
    │   └── ...
    ├── data_incre_1/                      # Incremental learning datasets
    │   └── ...
    ├── results/                           # Monte Carlo validation: raw generated sequences and statistical results
    │   └── ...
    └── esm2_t33_650M_UR50D/             # ESMFold tokenizer vocabulary

| Directory | Description |
|-----------|-------------|
| `training/` | Pre-training, incremental learning, and PPO training code |
| `solu_regression/` | Implementation of the solubility probability regression discriminator (SoluReg) |
| `solu_regression_weights/` | Model parameters for SoluReg |
| `models/` | Implementation of the Solu-opt model |
| `models_weights/` | Model parameters for Solu-opt |
| `diffusion/` | Diffusion framework implementation |
| `infering/` | Inference code, including comparative inference (PPO, incremental, and no-prior-knowledge models) and PPO-only inference |
| `dsspclassifier/` | Implementation of the DSSP-classifier secondary structure classification discriminator |
| `dsspclassifier_weights/` | Model parameters for DSSP-classifier |
| `data_incre_1/` | Datasets for incremental learning |
| `results/` | Raw generated sequences and statistical results from Monte Carlo validation |
| `esm2_t33_650M_UR50D/` | Tokenizer vocabulary for ESMFold |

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

### Quick Start

1. Install the environment according to `environment.yaml`.
2. Download the model weights from the links in `readme_data_and_weight_url.txt`, and replace the corresponding placeholder files.
3. Update `infering/test.csv`:
   - `Sequence`: Your template peptide sequence.
   - `Secstructure`: Secondary structure predicted by ESMFold + DSSP.
   - `predicted_probability`: Solubility probability predicted by DeepSoluE.
4. Run `infering/infering_single.ipynb` for inference. One template peptide generates 1,000 solubility-adjusted variants by default.

## Citation

If you use Solu-opt in your research, please cite:

```bibtex
@article{Liao2026Solu-opt,
  title={Solu-opt: PPO-Guided Masked-Absorbing Diffusion for Rapid Peptide Solubility Engineering},
  author={Liao, Sisheng and Hou, Dongyue and Xu, Gang and Li, Jin and Ma, Jianpeng},
  year={2026},
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

This work was supported by [Funding Source]. We thank the developers of ESM-2, ESMFold, and PyTorch for their open-source contributions to the community.
