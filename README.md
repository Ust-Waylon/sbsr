# SBSR

Implementation of **"From Top-k Ranked Lists to Adaptive-Size Sets: Calibrated Session-Based Set Recommendation"**.

This repository converts a frozen session-based recommender into a set-valued recommender. Instead of returning the same top-*K* list for every session, the methods output a variable-size set whose size can track session difficulty, under a user-specified hit-rate target.

Two set recommendation methods are included:

- **LCSC** (Least-Cardinality Set Calibration): includes items whose calibrated probabilities exceed a learned threshold.
- **RASC** (Regularized Adaptive Set Calibration): further improves session-level adaptiveness with a rank-aware cumulative scoring rule.

Both methods are lightweight post-processing layers. They do not change the backbone training objective.

## Evaluation protocol

The reported protocol uses four splits:

| Split | File | Role |
|---|---|---|
| Train | `datasets/<ds>/train.txt` | Backbone training only |
| Validation | `datasets/<ds>/valid.txt` | Fit temperature *T*; choose the matching Top-*K* |
| Calibration | `datasets/<ds>/calibration.txt` | Fit the set threshold *γ* only |
| Test | `datasets/<ds>/test.txt` | Report numbers; never used for tuning |

RASC uses frozen user-specified defaults *λ* = 0.02 and *k*<sub>reg</sub> = 5. The paper evaluates a prespecified grid 1−*α* ∈ {0.5, 0.7, 0.9}. Matching Top-*K* is the smallest *K* with validation HR@*K* at least the target, then frozen for test.

`valid.txt` is the leftover of the original validation split after `calibration.txt` was taken from its tail (5,000 sessions on Yoochoose64; 1,000 on Retailrocket and Diginetica).

## Project structure

```
sbsr/
├── dataset.py                          # Shared data loading utilities
├── set_rec/                            # Set recommendation methods
│   ├── methods.py                      #   LCSC, RASC, Naive, Naive-TS
│   └── evaluate.py                     #   Model-agnostic evaluation runner
├── sasrec/                             # SASRec backbone
│   ├── model.py
│   ├── train.py
│   └── evaluate_set_rec.py
├── miasrec/                            # MiaSRec backbone
│   ├── model.py
│   ├── train.py
│   └── evaluate_set_rec.py
├── atten_mixer_plus/                   # Atten-Mixer+ backbone
│   ├── model.py
│   ├── train.py
│   └── evaluate_set_rec.py
├── experiments/                        # Paper evaluation suite
│   ├── run_corrected.py                #   50 / 70 / 90 grid on frozen checkpoints
│   └── aggregate.py                    #   Tables from saved JSON results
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

Run all commands from the `sbsr/` directory.

### 1. Training a backbone

Default hyperparameters match the Yoochoose64 setting used in the paper.

```bash
python sasrec/train.py --dataset-dir datasets/yoochoose64/
python miasrec/train.py --dataset-dir datasets/yoochoose64/
python atten_mixer_plus/train.py --dataset-dir datasets/yoochoose64/
```

Checkpoints are written to `saved_models/` by default (this directory is gitignored).

### 2. Single-checkpoint set evaluation

```bash
python sasrec/evaluate_set_rec.py \
    --dataset-dir datasets/yoochoose64/ \
    --model-path saved_models/<model_weights>.pth \
    --methods rasc,lcsc \
    --lambda 0.02

python miasrec/evaluate_set_rec.py \
    --dataset-dir datasets/yoochoose64/ \
    --model-path saved_models/<model_weights>.pth \
    --methods rasc,lcsc,naive,naive_ts \
    --lambda 0.02
```

Temperature *T* is fit on `valid.txt` unless `--temperature` is set. The calibration split is used only for *γ*.

### 3. Paper evaluation suite

Place frozen checkpoints under `saved_models/` with the names expected by `experiments/run_corrected.py` (for example `sasrec_yoochoose64.pth`). Then:

```bash
PYTHONPATH=. python experiments/run_corrected.py --model sasrec --out-dir results/corrected
PYTHONPATH=. python experiments/run_corrected.py --model miasrec --out-dir results/corrected
PYTHONPATH=. python experiments/run_corrected.py --model atten_mixer_plus --out-dir results/corrected
PYTHONPATH=. python experiments/aggregate.py --in-dir results/corrected
```

### 4. Key evaluation parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--alpha` | 0.1 | Miscoverage level (target hit rate = 1 − alpha) |
| `--methods` | rasc,lcsc | Comma-separated methods: rasc, lcsc, naive, naive_ts |
| `--fixed-k` | 20 | *k* for the top-*k* difficulty split used by PDC and QGap |
| `--lambda` | 0.02 | RASC regularization strength (frozen default) |
| `--k-reg` | 5 | RASC rank-penalty exempt prefix (frozen default) |
| `--temperature` | unset | Override *T*; default is to fit *T* on validation |

### 5. Evaluation metrics

The evaluation reports:

- **Coverage**: empirical hit rate of the prediction set
- **Average set size**: mean number of items per set. Under the paper protocol this stays comparable to the matching fixed-size Top-*K* baseline; the main size story is the contrast between easy and hard sessions
- **Size quantiles**: min, p25, median, p75, max
- **PDC@k** (Pairwise Difficulty Concordance): whether difficult sessions receive larger sets
- **QGap@k** (Quarter HR@k Gap): hit-rate gap between the smallest-set and largest-set session groups

## Datasets

Three benchmark datasets are included in preprocessed form under `datasets/`:

| Dataset | Sessions | Items | Interactions | Avg length |
|---------|----------|-------|--------------|------------|
| Yoochoose64 | 133,642 | 16,257 | 430,573 | 3.22 |
| Retailrocket | 318,177 | 49,340 | 865,798 | 2.72 |
| Diginetica | 204,442 | 42,443 | 775,891 | 3.80 |

Each dataset directory contains:

- `train.txt`: training sessions
- `valid.txt`: validation sessions (temperature and matching *K*)
- `calibration.txt`: calibration sessions (threshold *γ*)
- `test.txt`: test sessions
- `num_items.txt`: total number of items

## Acknowledgments

The backbone implementations are adapted from:

- SASRec: https://github.com/kang205/SASRec
- MiaSRec: https://github.com/jin530/miasrec
- Atten-Mixer: https://github.com/Peiyance/Atten-Mixer-torch
