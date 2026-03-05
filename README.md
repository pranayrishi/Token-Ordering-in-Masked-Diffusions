# Reproduction: "Train for the Worst, Plan for the Best"

**Paper**: Kim, Shah, Kontonis, Kakade, Chen. "Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions." ICML 2025. arXiv:2502.06768v3.

## Overview

This repository reproduces all experiments from the paper, which studies:
1. **Training Complexity**: MDMs learn exponentially many infilling subproblems vs L for ARMs
2. **Inference Flexibility**: Adaptive token ordering dramatically improves MDM performance

## Key Experiments
- **Figure 2 (Left)**: Scaling law comparison (ARM vs MDM vs π-learners)
- **Figure 2 (Right)**: L&O-NAE-SAT error imbalance
- **Figure 3**: Generative perplexity (vanilla vs adaptive inference)
- **Table 1**: L&O-NAE-SAT accuracy
- **Table 2**: Sudoku puzzle accuracy
- **Table 3**: Zebra puzzle accuracy
- **Table 4**: LLaDA 8B results
- **Table 5**: Hard Sudoku generalization

## Setup

```bash
conda create -n mdm_reproduce python=3.10 -y
conda activate mdm_reproduce
pip install -r requirements.txt
```

## Project Structure

```
├── configs/                  # Experiment configurations
├── data/                     # Dataset storage
├── models/                   # Model architectures and training
│   ├── architectures/        # Transformer implementations
│   ├── training/             # Training loops
│   └── inference/            # Inference strategies
├── scripts/                  # Data preparation scripts
├── evaluation/               # Evaluation scripts
├── plotting/                 # Figure generation
├── results/                  # Experiment outputs
└── figures/                  # Generated figures
```

## Quick Start

1. **Prepare data**: `python scripts/generate_lo_nae_sat.py`
2. **Train MDM**: `python models/training/train_mdm.py --config configs/lo_nae_sat.yaml`
3. **Evaluate**: `python evaluation/evaluate_lo_nae_sat.py`
4. **Plot**: `python plotting/plot_figure2.py`

## Hardware Requirements
- **Minimum**: 1× NVIDIA A100 80GB for small models (6M-170M params)
- **LLaDA 8B**: 1× A100 80GB or 2× A6000 48GB
- **Storage**: ~500GB for SlimPajama, ~10GB for puzzles
