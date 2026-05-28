# SBSR

Official implementation of **"From Top-k Ranked Lists to Adaptive-Size Sets: Calibrated Session-Based Set Recommendation"**.

This repository provides a calibrated adaptive set recommendation framework for session-based recommendation (SBR). Instead of returning a fixed-size top-*K* list for every session, the framework outputs variable-size prediction sets whose size adapts to session difficulty while achieving a user-specified hit-rate target.

Two set recommendation methods are included:
- **LCSC** (Least-Cardinality Set Calibration): minimizes average set size through a calibrated probability threshold.
- **RASC** (Regularized Adaptive Set Calibration): further improves session-level adaptiveness via a rank-aware cumulative scoring rule.

Both methods are applied as lightweight post-processing layers on top of pre-trained SBR models, without changing their training objectives.

## Project Structure

```
sbsr/
├── dataset.py                          # Shared data loading utilities
├── set_rec/                            # Set recommendation methods
│   ├── methods.py                      #   LCSC and RASC implementations
│   └── evaluate.py                     #   Model-agnostic evaluation runner
├── sasrec/                             # SASRec base model
│   ├── model.py                        #   Self-attentive session encoder
│   ├── train.py                        #   Training script
│   └── evaluate_set_rec.py             #   Set recommendation evaluation
├── miasrec/                            # MiaSRec base model
│   ├── model.py                        #   TransNet + entmax attention
│   ├── train.py                        #   Training script
│   └── evaluate_set_rec.py             #   Set recommendation evaluation
├── atten_mixer_plus/                   # Atten-Mixer+ base model
│   ├── model.py                        #   Adaptive intent scaling + soft allocation
│   ├── train.py                        #   Training script
│   └── evaluate_set_rec.py             #   Set recommendation evaluation
├── datasets/                           # Preprocessed benchmark datasets
│   ├── yoochoose64/
│   ├── retailrocket/
│   └── diginetica/
└── technical_report.pdf
```

## Requirements

- Python 3.10
- PyTorch 2.4.1
- NumPy 1.26.3
- Pandas 2.2.3
- tqdm
- entmax (for MiaSRec)

## Usage

All commands should be run from the `sbsr/` directory.

### 1. Training a Base Model

Each base model has its own training script. The default hyperparameters are set for the yoochoose64 dataset.

**SASRec:**
```bash
python sasrec/train.py --dataset-dir datasets/yoochoose64/
```

**MiaSRec:**
```bash
python miasrec/train.py --dataset-dir datasets/yoochoose64/
```

**Atten-Mixer+:**
```bash
python atten_mixer_plus/train.py --dataset-dir datasets/yoochoose64/
```

Models are saved to the `saved_models/` directory by default.

### 2. Set Recommendation Evaluation

After training, evaluate a model with LCSC and/or RASC using the corresponding `evaluate_set_rec.py`:

```bash
# SASRec + RASC and LCSC
python sasrec/evaluate_set_rec.py \
    --dataset-dir datasets/yoochoose64/ \
    --model-path saved_models/<model_weights>.pth \
    --methods rasc,lcsc

# MiaSRec + RASC only
python miasrec/evaluate_set_rec.py \
    --dataset-dir datasets/yoochoose64/ \
    --model-path saved_models/<model_weights>.pth \
    --methods rasc

# Atten-Mixer+ + LCSC only
python atten_mixer_plus/evaluate_set_rec.py \
    --dataset-dir datasets/yoochoose64/ \
    --model-path saved_models/<model_weights>.pth \
    --methods lcsc
```

### 3. Key Evaluation Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--alpha` | 0.1 | Miscoverage level (target coverage = 1 - alpha) |
| `--methods` | rasc,lcsc | Comma-separated set recommendation methods |
| `--fixed-k` | 20 | k for top-k baseline and difficulty metrics (PDC, QGap) |
| `--lambda` | 0.05 | RASC regularization strength |
| `--k-reg` | 5 | RASC rank penalty exempt positions |

### 4. Evaluation Metrics

The evaluation reports:
- **Coverage** -- empirical hit rate of the prediction set
- **Average set size** -- mean number of items per set (smaller is better)
- **PDC@k** (Pairwise Difficulty Concordance) -- measures whether difficult sessions receive larger sets
- **QGap@k** (Quarter HR@k Gap) -- measures the hit-rate gap between easy and difficult sessions

## Datasets

Three benchmark datasets are included in preprocessed format under `datasets/`:

| Dataset | Sessions | Items | Interactions | Avg length |
|---------|----------|-------|--------------|------------|
| Yoochoose64 | 133,642 | 16,257 | 430,573 | 3.22 |
| Retailrocket | 318,177 | 49,340 | 865,798 | 2.72 |
| Diginetica | 204,442 | 42,443 | 775,891 | 3.80 |

Each dataset directory contains:
- `train.txt` -- training sessions
- `calibration.txt` -- calibration set for conformal prediction
- `test.txt` -- test sessions
- `num_items.txt` -- total number of items

## Acknowledgments

The base model implementations are adapted from the following repositories:

- SASRec: https://github.com/kang205/SASRec
- MiaSRec: https://github.com/jin530/miasrec
- Atten-Mixer: https://github.com/Peiyance/Atten-Mixer-torch
