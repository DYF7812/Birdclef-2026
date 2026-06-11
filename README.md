# ProtoSSM — BirdCLEF+ 2026 115th Place Solution

[中文](./README.zh-CN.md) | English

This repository contains the complete implementation of the **ProtoSSM** approach from the [BirdCLEF+ 2026 competition 115th place solution](https://www.kaggle.com/competitions/birdclef-2026/writeups/protossm-sed-blend-and-why-rank-space-taxonomy-smo), including data preprocessing, model training, OOF diagnostics, and dry-run inference testing.

## Approach Overview

ProtoSSM is a bird sound recognition framework based on a **Selective State Space Model (SSM)**:

- Extracts audio embeddings and logits from **Google Perch v2** as input features
- Models temporal dependencies across 12 five-second windows per recording with a bidirectional SSM
- Fuses class prototype similarity (ProtoSSM head) with Perch logits via a learned alpha gate for species prediction
- Optionally integrates a distilled SED ONNX branch for rank-space fusion to improve recall on rare classes

## Repository Structure

```
.
├── notebooks/
│   ├── birdclef2026-data-process.ipynb   # Step 1: Perch feature extraction (Kaggle Notebook)
│   ├── bc2026-train-new.ipynb            # Step 2: ProtoSSM training + inference (Kaggle Notebook)
│   └── bc2026-train-new.py              # Script version of bc2026-train-new.ipynb for local runs
├── scripts/                             # Shared utility scripts used by the notebooks
│   ├── base_config.py                   # Hyperparameter base classes (BaseCFG / ProtoCFG)
│   ├── bc2026_utils.py                  # Audio I/O, Perch loading, SED ONNX helpers
│   ├── ssm_models.py                    # ProtoSSMv2 / ResidualSSM / SelectiveSSM definitions
│   ├── fold_data_prep.py               # PackedSet packing and OOF fold splitting
│   ├── train_data_prep.py              # Label handling, pseudo-labels, CAB feature building
│   ├── post_process.py                  # Temporal smoothing, TopN post-processing, fusion
│   ├── eval_sed_oof.py                  # Fold-wise SED OOF inference
│   ├── stack_ridgecv.py                 # RidgeCV fusion weight fitting
│   ├── pseudo_labels_prep.py           # Pseudo-label construction
│   ├── pseudo_iter_infer.py            # Iterative pseudo-label inference
│   ├── diag_utils.py                    # OOF diagnostic logging utilities
│   ├── metrics_utils.py                 # AUC metric computation
│   ├── model_utils.py                   # Fast AUC and other base utilities
│   └── env_utils.py                     # Runtime environment detection (IS_KAGGLE / IS_SUBMITTING / wheel install)
├── data/                                # Local competition data (10 .ogg files for dry-run only)
│   ├── sample_submission.csv
│   ├── taxonomy.csv
│   ├── train.csv
│   └── train_soundscapes/
├── outputs/                             # Runtime outputs and cache (see below)
├── main.py                              # Local run entry point
└── README.md
```

## Local Setup

### Requirements

- Python 3.10+ (3.12 recommended to match the Kaggle environment)

```bash
pip install numpy pandas scipy scikit-learn torch soundfile \
            onnxruntime pyarrow joblib catboost scikit-multilearn
```

Optional acceleration:

```bash
pip install numba   # JIT-accelerated fast_auc / fast_logloss; falls back to pure NumPy if absent
```

| Package                                 | Purpose                                                         |
| --------------------------------------- | --------------------------------------------------------------- |
| `numpy` `pandas` `scipy` `scikit-learn` | Core scientific computing                                       |
| `torch`                                 | ProtoSSM training (CPU by default)                              |
| `soundfile`                             | Audio file I/O                                                  |
| `onnxruntime` ≥ 1.24.4                  | Perch v2 ONNX inference / SED ONNX inference                   |
| `pyarrow`                               | Parquet cache read/write                                        |
| `joblib`                                | Parallel task execution                                         |
| `catboost`                              | CAB branch (optional)                                           |
| `scikit-multilearn`                     | `combined_kfold` multilabel stratified sampling (optional)      |
| `numba`                                 | `fast_auc` / `fast_logloss` JIT acceleration (optional)         |

### Required Cache Files

Before running locally, place the following files under `outputs/birdclef2026_cache/` (download from Kaggle datasets or extract yourself):

```
outputs/
└── birdclef2026_cache/
    ├── soundscapes_meta.parquet          # Row-level metadata for the 66 labelled soundscape files
    ├── soundscapes_perch_cache.npz       # Perch features for the 66 labelled soundscapes (embeddings + logits + labels)
    ├── nolabels_soundscapes_meta.parquet # Unlabelled soundscape metadata (full site list required for training)
    └── perch_v2.onnx                    # Perch v2 ONNX model (required for dry-run online feature extraction)
```

> **Notes**
>
> - `soundscapes_*` files are generated by `birdclef2026-data-process.ipynb`.
> - `perch_v2.onnx` can be downloaded from [justinchuby/Perch-onnx (HuggingFace)](https://huggingface.co/justinchuby/Perch-onnx). Training is unaffected without it, but the dry-run will fail.
> - Local runs currently support the **ProtoSSM trunk only**. To enable SED fusion (set `CFG.stack.sed_enable` to `True`), download the SED ONNX files from [bc2026-distilled-sed-public](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed/input) and place them under `outputs/sed-onnx/`.
> - To enable the CatBoost (CAB) branch with short-audio data (set `CFG.cab.enabled` and `CFG.cab.use_focus_data` to `True`, `CFG.cab.load_model` to `False`), use `birdclef2026-data-process.ipynb` to extract short-audio Perch features and save the resulting `all_train_perch_cache.npz` to `outputs/birdclef2026_cache/`.

### Running Locally

`main.py` automatically sets `IS_IN_LOCAL=1` and adds `scripts/` to `sys.path` on startup:

```bash
python main.py
```

You can also use a named preset:

```bash
python main.py --birdclef-train-new   # equivalent to running the default script
```

## Running on Kaggle

### Datasets and Models

Add the following inputs to your Kaggle Notebook:

| Type          | Name / Link                                                                                                         | Purpose                                              |
| ------------- | ------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Competition   | BirdCLEF+ 2026                                                                                                      | Raw audio and labels                                 |
| Dataset       | `bc2026-utility-scripts` (self-created)                                                                             | Utility scripts from the `scripts/` directory        |
| Dataset       | `birdclef-cache` (self-created)                                                                                     | Perch feature cache from `birdclef2026-data-process.ipynb` |
| Dataset       | [bc2026-distilled-sed-public](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed/input)                 | Community-distilled SED ONNX models                  |
| Dataset       | `ortwheel` (self-created)                                                                                           | `onnxruntime-1.24.4` `.whl` for offline installation |
| Model         | [Google Perch V2 CPU](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorflow2/perch_v2_cpu/1) | `assets/labels.csv` for Perch label mapping          |
| Model/Dataset | Perch v2 ONNX (self-created, see below)                                                                             | Online Perch feature extraction                      |

> `perch_v2.onnx` can be downloaded from [justinchuby/Perch-onnx (HuggingFace)](https://huggingface.co/justinchuby/Perch-onnx) and uploaded as a Kaggle dataset or model.

### OnnxRuntime Installation

The notebook includes built-in offline installation logic (see `env_utils.py`). Simply place the `.whl` file in the `ortwheel` dataset and it will be installed automatically:

```
onnxruntime-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

## Acknowledgements

- [Google Bird Vocalization Classifier (Perch)](https://github.com/google-research/perch)
- Community-distilled SED model: [@tuckerarrants](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed)
- [BirdCLEF+ 2026 Competition](https://www.kaggle.com/competitions/birdclef-2026)
