"""
bc2026_utils.py — Shared utilities for BirdCLEF 2026 feature extraction pipelines.

Provides constants, audio I/O helpers, and Perch model loading and inference
functions used by both the data-process and train-infer notebooks.
"""

# Public API — everything listed here is available via `from bc2026_utils import *`
__all__ = [
    # Constants
    "SAMPLE_RATE_HZ",
    "SEGMENT_SECONDS",
    "WINDOWS_PER_MINUTE",
    "PERCH_EMBED_DIM",
    "PERCH_MODEL_DIR",
    "SOUNDSCAPE_FNAME_RE",
    # Audio I/O
    "parse_soundscape_filename",
    "read_soundscape_60s",
    "read_train_audio_focus_5s",
    # Model loading
    "load_perch_model",
    "ONNX_PERCH_MODEL_PATH",
    "build_perch_competition_mapping",
    "FAMILY_TE_MODE_OFF",
    "FAMILY_TE_MODE_MAX",
    "FAMILY_TE_MODE_MEAN",
    "FAMILY_TE_MODE_BOTH",
    "FAMILY_TE_MODES",
    # Feature extraction
    "extract_soundscapes_perch",
    "extract_focus_perch_embeddings",
    # Family proxy TE (embedding -> full logits -> family max/mean)
    "build_perch_family_proxy_map",
    "compute_family_te_from_perch_logits",
    # Project diagnostics
    "masked_prob_stats_and_recall",
    "build_train_perch_class_groups",
    "macro_auc_by_train_perch_groups",
    "analyze_soundscapes_perch_logits",
    "build_sed_fusion_weight_vector",
    "build_stack_cab_mass_vector",
    "stack_sed_fusion_mass_upper_bound",
    # Distilled public SED ONNX (mel + multi-fold ORT stack helpers)
    "SED_DISTILLED_PUBLIC_SR_HZ",
    "SED_DISTILLED_PUBLIC_CHUNK_SEC",
    "SED_DISTILLED_PUBLIC_FILE_SEC",
    "build_sed_distilled_public_onnx_mel_batch",
    "build_sed_distilled_public_onnx_mel_batch_from_waveform",
    "list_sed_fold_onnx_paths",
    "load_sed_onnx_inference_sessions",
    "run_distilled_sed_onnx_on_mel",
    "sed_onnx_branch_probs_from_ogg_paths",
    "pack_soundscape_filenames_to_ogg_paths",
    # Train soundscape row inventory (data-process cache) for SED ONNX file order vs window slices
    "unique_filenames_soundscapes_meta_parquet",
]

# --- Standard library ---
import re
from math import gcd
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

# -----------------------------------------------------------------------------
# Perch family-proxy TE — extraction mode (offline cache + online test inference).
# Use with ``family_te_mode`` in extract_soundscapes_perch / extract_focus_perch_embeddings.
# -----------------------------------------------------------------------------
FAMILY_TE_MODE_OFF = "off"
FAMILY_TE_MODE_MAX = "max"
FAMILY_TE_MODE_MEAN = "mean"
FAMILY_TE_MODE_BOTH = "both"
FAMILY_TE_MODES = (FAMILY_TE_MODE_OFF, FAMILY_TE_MODE_MAX, FAMILY_TE_MODE_MEAN, FAMILY_TE_MODE_BOTH)
import pandas as pd

from base_config import BaseCFG

# Env for TensorFlow (applied before any lazy `import tensorflow`; ONNX Perch never imports TF).
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Environment-aware GPU configuration:
_HAS_GPU = os.environ.get("CUDA_VERSION") is not None
if _HAS_GPU:
    # Prevent TF from hogging all VRAM when loading SavedModels (e.g. Perch TF backend)
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
else:
    # Keep local GPU visibility unchanged; hide GPU only for non-local runtimes
    # where CUDA_VERSION is absent to avoid cuInit noise.
    _RUN_IN_LOCAL = "IS_IN_LOCAL" in os.environ
    if not _RUN_IN_LOCAL:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

_tf_module = None


def _import_tensorflow():
    """
    Lazy-import TensorFlow only when loading Perch TF SavedModel.
    ONNX Perch + numpy feeds avoid importing TF entirely in those notebooks.
    """
    global _tf_module
    if _tf_module is None:
        import tensorflow as tf

        _tf_module = tf
    return _tf_module


# -----------------------------------------------------------------------------
# Audio / model geometry constants
# -----------------------------------------------------------------------------
SAMPLE_RATE_HZ = 32_000
SEGMENT_SECONDS = 5
WINDOWS_PER_MINUTE = 12          # 60 s / 5 s
PERCH_EMBED_DIM = 1536

# Kaggle: shane18-exported Perch v2 ONNX (see copyedit/bc2026-onnxruntime.ipynb)
ONNX_PERCH_MODEL_PATH = "/kaggle/input/models/shane18/perch-v2-onnx/onnx/default/1/perch_v2.onnx"
_RUN_IN_LOCAL = "IS_IN_LOCAL" in os.environ
if _RUN_IN_LOCAL:
    from pathlib import Path
    ONNX_PERCH_MODEL_PATH = Path("outputs/birdclef2026_cache/perch_v2.onnx")

# Default Kaggle input path for Perch v2 SavedModel
PERCH_MODEL_DIR = Path(
    "/kaggle/input/models/google/bird-vocalization-classifier/tensorflow2/perch_v2_cpu/1"
)

# Regex to parse soundscape filenames:
# BC2026_{Train|Test|Aug}_{file_id}_{site}_{YYYYMMDD}_{HHMMSS}.ogg
SOUNDSCAPE_FNAME_RE = re.compile(
    r"BC2026_(?:Train|Test|Aug)_(\d+)_(S\d+)_(\d{8})_(\d{6})\.ogg", re.IGNORECASE
)


# -----------------------------------------------------------------------------
# Soundscape filename parsing
# -----------------------------------------------------------------------------
def parse_soundscape_filename(name: str) -> dict:
    """
    Extract metadata fields from a soundscape filename.

    Pattern: BC2026_{Train|Test|Aug}_{file_id}_{site}_{YYYYMMDD}_{HHMMSS}.ogg

    Returns a dict with file_id, site, date (YYYYMMDD str), time_utc, hour_utc (int).
    Unrecognised names return None / sentinel values (site='UNK', hour_utc=0).
    """
    m = SOUNDSCAPE_FNAME_RE.match(str(name))
    if not m:
        return {
            "file_id": None,
            "site": "UNK",
            "date": "",
            "time_utc": None,
            "hour_utc": 0,
        }
    file_id, site, ymd, hms = m.groups()
    return {
        "file_id": file_id,
        "site": site,
        "date": ymd,
        "time_utc": hms,
        "hour_utc": int(hms[:2]),
    }


# -----------------------------------------------------------------------------
# Audio I/O helpers
# -----------------------------------------------------------------------------
def read_soundscape_60s(path: Path, sr: int = SAMPLE_RATE_HZ) -> np.ndarray:
    """
    Read a soundscape .ogg file, mix to mono, and pad/trim to exactly 60 s.

    If the file sample rate differs from sr, the audio is resampled via
    scipy.signal.resample_poly so the pipeline never crashes on mismatched files.
    Any read or resample error returns a silence array of the correct length.

    Returns a float32 array of shape (sr * 60,).
    """
    from scipy.signal import resample_poly
    import soundfile as sf

    file_samples = sr * 60
    try:
        y, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
        if file_sr != sr:
            g = gcd(sr, file_sr)
            y = resample_poly(y, sr // g, file_sr // g).astype(np.float32)
    except Exception as exc:
        print(f"[warn] cannot read {Path(path).name}: {exc} — substituting silence")
        y = np.zeros(file_samples, dtype=np.float32)

    if len(y) < file_samples:
        y = np.pad(y, (0, file_samples - len(y)))
    elif len(y) > file_samples:
        y = y[:file_samples]
    return y.astype(np.float32, copy=False)


def read_train_audio_focus_5s(path: Path, sr: int = SAMPLE_RATE_HZ) -> np.ndarray:
    """
    Read one train_audio .ogg and convert it to exactly 5 s mono waveform.

    Rules:
    - length < 5 s: circularly repeat (tile) until 5 s.
    - length == 5 s: keep as is.
    - length > 5 s: find the highest-energy 5 s window via fast cumulative-sum RMS proxy.

    Returns a float32 array of shape (sr * SEGMENT_SECONDS,).
    """
    import soundfile as sf
    seg_samples = sr * SEGMENT_SECONDS
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if file_sr != sr:
        raise ValueError(
            f"Sample rate mismatch in {path}: got {file_sr} Hz, expected {sr} Hz."
        )

    n = len(y)
    if n == 0:
        return np.zeros(seg_samples, dtype=np.float32)
    if n == seg_samples:
        return y.astype(np.float32, copy=False)
    if n < seg_samples:
        reps = int(np.ceil(seg_samples / n))
        return np.tile(y, reps)[:seg_samples].astype(np.float32, copy=False)

    # Fast RMS-energy argmax over 5 s windows with 1 s hop using cumulative sums.
    max_start_sec = int((n - seg_samples) // sr)
    if max_start_sec <= 0:
        return y[:seg_samples].astype(np.float32, copy=False)

    starts = np.arange(max_start_sec + 1, dtype=np.int64) * sr
    ends = starts + seg_samples
    sq = y.astype(np.float64, copy=False) ** 2
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    mean_sq = (csum[ends] - csum[starts]) / float(seg_samples)
    best_idx = int(np.argmax(mean_sq))
    best_start = int(starts[best_idx])
    return y[best_start: best_start + seg_samples].astype(np.float32, copy=False)


def masked_prob_stats_and_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute masked probability stats and recall diagnostics for multi-label predictions."""
    y_np = np.asarray(y_true)
    p_np = np.asarray(y_prob)
    m_np = np.asarray(mask).reshape(-1) > 0.5

    if y_np.ndim == 3:
        y_np = y_np.reshape(-1, y_np.shape[-1])
    if p_np.ndim == 3:
        p_np = p_np.reshape(-1, p_np.shape[-1])
    if y_np.ndim != 2 or p_np.ndim != 2 or y_np.shape != p_np.shape:
        raise ValueError(f"y_true/y_prob must have same 2D shape, got {y_np.shape} vs {p_np.shape}")
    if y_np.shape[0] != m_np.shape[0]:
        raise ValueError(f"mask length {m_np.shape[0]} does not match rows {y_np.shape[0]}")

    if not np.any(m_np):
        return {
            "mean_prob": float("nan"),
            "max_prob": float("nan"),
            "recall_micro": float("nan"),
            "recall_macro": float("nan"),
        }

    y_m = y_np[m_np].astype(np.float32, copy=False)
    p_m = p_np[m_np].astype(np.float32, copy=False)
    pred_m = (p_m >= float(threshold)).astype(np.float32, copy=False)

    mean_prob = float(np.mean(p_m))
    max_prob = float(np.max(p_m))

    tp = float((pred_m * y_m).sum())
    pos = float(y_m.sum())
    recall_micro = float(tp / pos) if pos > 0.0 else float("nan")

    pos_c = y_m.sum(axis=0)
    tp_c = (pred_m * y_m).sum(axis=0)
    valid = pos_c > 0.0
    recall_macro = float(np.mean(tp_c[valid] / pos_c[valid])) if bool(valid.any()) else float("nan")

    return {
        "mean_prob": mean_prob,
        "max_prob": max_prob,
        "recall_micro": recall_micro,
        "recall_macro": recall_macro,
    }


def build_train_perch_class_groups(
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Build 4-way class groups from train-presence x Perch-mapping.

    Group definitions:
    - A: absent in full training set, absent in Perch labels mapping
    - B: absent in full training set, present in Perch labels mapping
    - C: present in full training set, absent in Perch labels mapping
    - D: present in full training set, present in Perch labels mapping
    """
    tr = np.asarray(train_class_present).reshape(-1).astype(bool)
    pm = np.asarray(perch_class_mapped).reshape(-1).astype(bool)
    if tr.shape[0] != pm.shape[0]:
        raise ValueError(f"train_class_present and perch_class_mapped length mismatch: {tr.shape[0]} vs {pm.shape[0]}")

    return {
        "A": np.where((~tr) & (~pm))[0].astype(np.int32),
        "B": np.where((~tr) & pm)[0].astype(np.int32),
        "C": np.where(tr & (~pm))[0].astype(np.int32),
        "D": np.where(tr & pm)[0].astype(np.int32),
    }


def macro_auc_by_train_perch_groups(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
) -> dict[str, float | int]:
    """
    Compute grouped diagnostics for A/B/C/D class groups under row mask.

    train_class_present must represent presence over the full training set, not a fold.
    - A/B (no_train groups): report mean_prob only.
    - C/D (train-present groups): report macro AUC.
    """
    from model_utils import macro_fast_auc

    y_np = np.asarray(y_true)
    p_np = np.asarray(y_prob)
    m_np = np.asarray(mask).reshape(-1) > 0.5
    if y_np.ndim == 3:
        y_np = y_np.reshape(-1, y_np.shape[-1])
    if p_np.ndim == 3:
        p_np = p_np.reshape(-1, p_np.shape[-1])
    if y_np.ndim != 2 or p_np.ndim != 2 or y_np.shape != p_np.shape:
        raise ValueError(f"y_true/y_prob must have same 2D shape, got {y_np.shape} vs {p_np.shape}")
    if y_np.shape[0] != m_np.shape[0]:
        raise ValueError(f"mask length {m_np.shape[0]} does not match rows {y_np.shape[0]}")

    groups = build_train_perch_class_groups(train_class_present, perch_class_mapped)
    out: dict[str, float | int] = {}
    if not np.any(m_np):
        for g in ("A", "B"):
            out[f"{g}_mean_prob"] = float("nan")
            out[f"{g}_count"] = int(groups[g].size)
        for g in ("C", "D"):
            out[f"{g}_auc"] = float("nan")
            out[f"{g}_count"] = int(groups[g].size)
        return out

    y_m = y_np[m_np]
    p_m = p_np[m_np]
    for g in ("A", "B"):
        idx = groups[g]
        out[f"{g}_count"] = int(idx.size)
        out[f"{g}_mean_prob"] = float(np.mean(p_m[:, idx])) if idx.size > 0 else float("nan")
    for g in ("C", "D"):
        idx = groups[g]
        out[f"{g}_count"] = int(idx.size)
        out[f"{g}_auc"] = float(macro_fast_auc(y_m[:, idx], p_m[:, idx])) if idx.size > 0 else float("nan")
    return out


def _load_perch_scores_npz(npz_path: Path) -> np.ndarray:
    """Load Perch ``scores`` logits matrix from a soundscapes perch cache ``.npz``."""
    arr = np.load(npz_path, mmap_mode="r")
    if "scores" not in arr:
        raise KeyError(f"perch cache missing 'scores' array: {npz_path}")
    scores = np.asarray(arr["scores"], dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"perch cache scores must be 2D, got shape={scores.shape} ({npz_path})")
    return scores


def _perch_logits_class_stats(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class max, 99.9th percentile, and variance over window rows."""
    lg = np.asarray(scores, dtype=np.float32)
    class_max = lg.max(axis=0).astype(np.float32, copy=False)
    class_p999 = np.percentile(lg, 99.9, axis=0).astype(np.float32, copy=False)
    class_var = lg.var(axis=0).astype(np.float32, copy=False)
    return class_max, class_p999, class_var


def analyze_soundscapes_perch_logits(
    *,
    labeled_npz_path: Path,
    nolabels_npz_path: Path,
    class_names: Sequence[str],
    logits_thr_lo: float = -3.0,
    logits_thr_hi: float = -1.0,
    log_fn: Optional[Callable[..., None]] = None,
) -> dict[str, Any]:
    """
    Summarize Perch logits per competition class from labeled + nolabels soundscape caches.

    Loads ``scores`` from both ``.npz`` files, concatenates rows, and reports per-class
    max logit, 99.9th-percentile logit, and variance. Lists classes whose max or p999
    falls below ``logits_thr_lo``, or strictly between ``logits_thr_lo`` and ``logits_thr_hi``.
    """
    names = [str(x) for x in class_names]
    labeled_path = Path(labeled_npz_path)
    nolabels_path = Path(nolabels_npz_path)
    scores_labeled = _load_perch_scores_npz(labeled_path)
    scores_nolabels = _load_perch_scores_npz(nolabels_path)
    if scores_labeled.shape[1] != scores_nolabels.shape[1]:
        raise ValueError(
            "labeled vs nolabels perch cache class dimension mismatch: "
            f"{scores_labeled.shape[1]} vs {scores_nolabels.shape[1]}"
        )
    n_classes = int(scores_labeled.shape[1])
    if len(names) != n_classes:
        raise ValueError(f"class_names length {len(names)} != scores n_classes {n_classes}")

    scores_all = np.concatenate([scores_labeled, scores_nolabels], axis=0)
    class_max, class_p999, class_var = _perch_logits_class_stats(scores_all)

    thr_lo = float(logits_thr_lo)
    thr_hi = float(logits_thr_hi)
    if not (thr_lo < thr_hi):
        raise ValueError(f"logits_thr_lo must be < logits_thr_hi, got {thr_lo} vs {thr_hi}")

    low_mask = (class_max < thr_lo) | (class_p999 < thr_lo)
    mid_mask = (~low_mask) & (
        ((class_max > thr_lo) & (class_max < thr_hi))
        | ((class_p999 > thr_lo) & (class_p999 < thr_hi))
    )
    low_idx = np.where(low_mask)[0]
    mid_idx = np.where(mid_mask)[0]

    def _names_for(indices: np.ndarray) -> list[str]:
        return [names[int(i)] for i in indices]

    if log_fn is not None:
        n_rows = int(scores_all.shape[0])
        log_fn(
            "[perch logits] combined cache stats "
            f"(rows={n_rows}: labeled={scores_labeled.shape[0]}, "
            f"nolabels={scores_nolabels.shape[0]}), "
            f"n_classes={n_classes}, thr_lo={thr_lo:g}, thr_hi={thr_hi:g}"
        )
        log_fn(
            "[perch logits] per-class (name max p99.9 var) "
            f"sorted by max ascending:"
        )
        order = np.argsort(class_max, kind="stable")
        for ci in order:
            log_fn(
                f"  {names[int(ci)]:>12s}  max={float(class_max[ci]):8.4f}  "
                f"p99.9={float(class_p999[ci]):8.4f}  var={float(class_var[ci]):10.4f}"
            )
        log_fn(
            f"[perch logits] below thr_lo ({thr_lo:g}): "
            f"count={int(low_idx.size)} "
            f"names={_names_for(low_idx)}"
        )
        log_fn(
            f"[perch logits] between ({thr_lo:g}, {thr_hi:g}): "
            f"count={int(mid_idx.size)} "
            f"names={_names_for(mid_idx)}"
        )

    return {
        "n_rows_labeled": int(scores_labeled.shape[0]),
        "n_rows_nolabels": int(scores_nolabels.shape[0]),
        "n_rows_combined": int(scores_all.shape[0]),
        "n_classes": n_classes,
        "class_names": names,
        "class_max": class_max,
        "class_p999": class_p999,
        "class_var": class_var,
        "logits_thr_lo": thr_lo,
        "logits_thr_hi": thr_hi,
        "low_class_indices": low_idx.astype(np.int32, copy=False),
        "mid_class_indices": mid_idx.astype(np.int32, copy=False),
        "low_class_names": _names_for(low_idx),
        "mid_class_names": _names_for(mid_idx),
    }


def _clip_stack_fusion_mass(w: float) -> float:
    return float(np.clip(float(w), 0.0, 1.0))


def _normalize_stack_mass_cfg_dict(raw: object) -> dict[str, float]:
    """Normalize ``{token: mass}`` config entries to clipped floats in ``[0, 1]``."""

    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for key, val in raw.items():
        token = str(key).strip()
        if token:
            out[token] = _clip_stack_fusion_mass(val)
    return out


def _taxonomy_label_maps_for_stack(
    taxonomy_df: "pd.DataFrame | None",
) -> tuple[dict[str, str], dict[str, str]]:
    """``primary_label`` -> taxonomy ``class_name`` bucket and biological ``family`` string."""

    taxon_class_by_label: dict[str, str] = {}
    bio_family_by_label: dict[str, str] = {}
    if taxonomy_df is None or taxonomy_df.empty:
        return taxon_class_by_label, bio_family_by_label
    if "primary_label" in taxonomy_df.columns and "class_name" in taxonomy_df.columns:
        tdf = taxonomy_df.assign(primary_label=taxonomy_df["primary_label"].astype(str))
        taxon_class_by_label = tdf.set_index("primary_label")["class_name"].astype(str).to_dict()
    if "primary_label" in taxonomy_df.columns and "family" in taxonomy_df.columns:
        tdf2 = taxonomy_df.assign(primary_label=taxonomy_df["primary_label"].astype(str))
        bio_family_by_label = tdf2.set_index("primary_label")["family"].astype(str).to_dict()
    return taxon_class_by_label, bio_family_by_label


def _train_perch_group_name_array(
    n_classes: int,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
) -> np.ndarray | None:
    present = np.asarray(train_class_present, dtype=bool).reshape(-1)
    mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    if present.size != n_classes or mapped.size != n_classes:
        return None
    grp_code = present.astype(np.int8) * 2 + mapped.astype(np.int8)
    return np.array(["A", "B", "C", "D"], dtype=object)[grp_code]


def _family_stack_mass_for_label(
    *,
    taxon_class: str,
    bio_family: str,
    family_cfg: dict[str, float],
) -> float | None:
    """Family-tier mass: taxonomy ``class_name`` bucket first, then biological ``family``."""

    tc = str(taxon_class).strip() or "Unknown"
    bf = str(bio_family).strip() or "Unknown"
    if tc != "Unknown" and tc in family_cfg:
        return family_cfg[tc]
    if bf != "Unknown" and bf in family_cfg:
        return family_cfg[bf]
    return None


def build_stack_fusion_mass_vector(
    *,
    primary_labels: list[str],
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    legacy_scalar: float,
    group_cfg: dict[str, float] | None,
    family_cfg: dict[str, float] | None,
    class_cfg: dict[str, float] | None,
    taxonomy_df: "pd.DataFrame | None" = None,
    ridgecv_class_labels: frozenset[str] | None = None,
    ridgecv_mass_cfg: dict[str, float] | None = None,
) -> np.ndarray:
    """Per-class stack fusion mass with priority class > ridgecv > family > group (A/B/C/D)."""

    n_classes = int(len(primary_labels))
    legacy = _clip_stack_fusion_mass(legacy_scalar)
    out = np.full((n_classes,), legacy, dtype=np.float32)

    group_map = _normalize_stack_mass_cfg_dict(group_cfg)
    family_map = _normalize_stack_mass_cfg_dict(family_cfg)
    class_map = _normalize_stack_mass_cfg_dict(class_cfg)

    group_names = _train_perch_group_name_array(n_classes, train_class_present, perch_class_mapped)
    if group_names is not None and group_map:
        default_group_w = _clip_stack_fusion_mass(group_map.get("D", legacy))
        out[:] = default_group_w
        for g in ("A", "B", "C", "D"):
            if g in group_map:
                out[group_names == g] = group_map[g]

    taxon_class_by_label, bio_family_by_label = _taxonomy_label_maps_for_stack(taxonomy_df)
    if family_map:
        for i, lab in enumerate(primary_labels):
            fam_w = _family_stack_mass_for_label(
                taxon_class=str(taxon_class_by_label.get(str(lab), "Unknown")),
                bio_family=str(bio_family_by_label.get(str(lab), "Unknown")),
                family_cfg=family_map,
            )
            if fam_w is not None:
                out[i] = fam_w

    ridgecv_map = _normalize_stack_mass_cfg_dict(ridgecv_mass_cfg)
    if ridgecv_map and ridgecv_class_labels:
        for i, lab in enumerate(primary_labels):
            lab_s = str(lab).strip()
            if lab_s in ridgecv_class_labels and lab_s in ridgecv_map:
                out[i] = ridgecv_map[lab_s]

    if class_map:
        for i, lab in enumerate(primary_labels):
            lab_s = str(lab).strip()
            if lab_s in class_map:
                out[i] = class_map[lab_s]

    return np.clip(out.astype(np.float64, copy=False), 0.0, 1.0).astype(np.float32)


def _stack_mass_cfg_upper_bound(
    legacy_scalar: float,
    group_cfg: object,
    family_cfg: object,
    class_cfg: object,
) -> float:
    weights: list[float] = [_clip_stack_fusion_mass(legacy_scalar)]
    weights.extend(_normalize_stack_mass_cfg_dict(group_cfg).values())
    weights.extend(_normalize_stack_mass_cfg_dict(family_cfg).values())
    weights.extend(_normalize_stack_mass_cfg_dict(class_cfg).values())
    return float(max(weights)) if weights else 0.0


def _ridgecv_class_label_set(cfg: BaseCFG, primary_labels: list[str]) -> frozenset[str]:
    """``primary_label`` strings selected by ``cfg.stack.ridgecv_class`` for this run."""

    label_set = {str(lab).strip() for lab in primary_labels}
    return frozenset(
        str(tok).strip()
        for tok in cfg.stack.ridgecv_class
        if str(tok).strip() in label_set
    )


def stack_sed_fusion_mass_upper_bound(cfg: BaseCFG) -> float:
    """Config-level upper bound on SED fusion mass (gates ONNX session load)."""

    if not bool(cfg.stack.sed_enable):
        return 0.0
    base_ub = _stack_mass_cfg_upper_bound(
        float(cfg.stack.w_sed),
        cfg.stack.w_sed_group,
        cfg.stack.w_sed_family,
        cfg.stack.w_sed_class,
    )
    ridgecv_ub = 0.0
    if cfg.stack.ridgecv_class:
        ridgecv_ub = float(np.clip(float(cfg.stack.ridgecv_w_sed_max), 0.0, 1.0))
    return float(max(base_ub, ridgecv_ub))


def build_sed_fusion_weight_vector(
    *,
    cfg: BaseCFG,
    primary_labels: list[str],
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    taxonomy_df: "pd.DataFrame | None" = None,
    ridgecv_sed_mass: dict[str, float] | None = None,
) -> np.ndarray:
    """Build per-class SED fusion mass (``w_sed_class`` > ridgecv > family > group)."""

    if not bool(cfg.stack.sed_enable):
        return np.zeros((int(len(primary_labels)),), dtype=np.float32)

    ridgecv_labels: frozenset[str] | None = None
    ridgecv_mass: dict[str, float] | None = None
    if ridgecv_sed_mass and cfg.stack.ridgecv_class:
        ridgecv_labels = _ridgecv_class_label_set(cfg, primary_labels)
        if ridgecv_labels:
            ridgecv_mass = ridgecv_sed_mass

    return build_stack_fusion_mass_vector(
        primary_labels=primary_labels,
        train_class_present=train_class_present,
        perch_class_mapped=perch_class_mapped,
        legacy_scalar=float(cfg.stack.w_sed),
        group_cfg=cfg.stack.w_sed_group,
        family_cfg=cfg.stack.w_sed_family,
        class_cfg=cfg.stack.w_sed_class,
        taxonomy_df=taxonomy_df,
        ridgecv_class_labels=ridgecv_labels,
        ridgecv_mass_cfg=ridgecv_mass,
    )


def build_stack_cab_mass_vector(
    *,
    cfg: BaseCFG,
    primary_labels: list[str],
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    taxonomy_df: "pd.DataFrame | None" = None,
) -> np.ndarray:
    """Per-class CatBoost fusion mass (class > family > group)."""

    return build_stack_fusion_mass_vector(
        primary_labels=primary_labels,
        train_class_present=train_class_present,
        perch_class_mapped=perch_class_mapped,
        legacy_scalar=float(cfg.stack.w_cab),
        group_cfg=cfg.stack.w_cab_group,
        family_cfg=cfg.stack.w_cab_family,
        class_cfg=cfg.stack.w_cab_class,
        taxonomy_df=taxonomy_df,
    )


# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------
class _NumpyAsTfOutput:
    """
    Wrap a NumPy array with a TF-like API so ONNX and SavedModel share the same infer_fn callers.

    Call sites use outputs["embedding"].numpy() and outputs["label"].numpy().
    """

    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def numpy(self) -> np.ndarray:
        return self._arr


def _convert_to_tensor(x: np.ndarray) -> np.ndarray:
    """
    Replaces ``tf.convert_to_tensor`` / ``tf.constant`` on ndarray inputs (equivalent for this feed use).

    Perch ``infer_fn`` expects 2-D batch ``(windows, samples)`` contiguous float32 (ONNX or TF2
    ``serving_default``).
    """
    a = np.asarray(x, dtype=np.float32, order="C")
    return np.ascontiguousarray(a)


def _perch_onnx_fallback_label_dim(onnx_path: Path) -> int:
    """
    When the ONNX graph has no label output, use the row count of labels.csv (SavedModel-style
    layout next to the .onnx) as the logit width; otherwise use a safe default so mapped_bc
    indices do not go out of range.
    """
    csv_path = onnx_path.parent / "assets" / "labels.csv"
    if csv_path.is_file():
        return len(pd.read_csv(csv_path))
    return 12_000


def _resolve_perch_onnx_io_names(session: "object") -> tuple[str, str, str | None]:
    """
    Resolve ONNX session input name (often ``inputs`` in bc2026-onnxruntime.ipynb), embedding
    output name, and optional label output name.
    """
    in_meta = session.get_inputs()
    if not in_meta:
        raise RuntimeError("ONNX model has no inputs")
    input_name = in_meta[0].name
    out_metas = session.get_outputs()
    out_names = [o.name for o in out_metas]
    embedding_name = next((n for n in out_names if n == "embedding"), None)
    if embedding_name is None:
        embedding_name = next(
            (n for n in out_names if "embedding" in n.lower()),
            out_names[0],
        )
    label_name = next((n for n in out_names if n == "label"), None)
    if label_name is None:
        label_name = next((n for n in out_names if "label" in n.lower()), None)
    return input_name, embedding_name, label_name


def _load_perch_onnx(onnx_path: Path) -> tuple:
    """
    Load Perch ``*.onnx`` via onnxruntime (same flow as copyedit/bc2026-onnxruntime.ipynb).

    Returns (session, infer_fn) with the same infer_fn contract as SavedModel:
    ``infer_fn(inputs=_convert_to_tensor(x))`` with ndarray float32 (batch, 160000); inputs with
    ``.numpy()`` (e.g. TF tensors) still work.
    """
    # Same as the reference notebook: reduce protobuf C++/Python version clashes in some envs
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    import onnxruntime as ort

    # Dynamic provider detection: priority to CUDA if available and in _HAS_GPU; fallback to CPU.
    providers = ["CPUExecutionProvider"]
    if _HAS_GPU:
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name, embedding_name, label_name = _resolve_perch_onnx_io_names(session)
    fallback_label_dim = _perch_onnx_fallback_label_dim(onnx_path)

    def infer_fn(*, inputs):
        """Run ONNX Perch: accepts TF tensor or ndarray; returns embedding/label keys like TF."""
        if hasattr(inputs, "numpy"):
            x = inputs.numpy()
        else:
            x = np.asarray(inputs)
        if x.dtype != np.float32:
            x = x.astype(np.float32, copy=False)
        feed = {input_name: x}
        if label_name is not None:
            emb_arr, lbl_arr = session.run([embedding_name, label_name], feed)
        else:
            emb_arr = session.run([embedding_name], feed)[0]
            lbl_arr = np.zeros((x.shape[0], fallback_label_dim), dtype=np.float32)
        return {
            "embedding": _NumpyAsTfOutput(emb_arr.astype(np.float32, copy=False)),
            "label": _NumpyAsTfOutput(lbl_arr.astype(np.float32, copy=False)),
        }

    return session, infer_fn


def load_perch_model(model_dir: "Path | None" = None) -> tuple:
    """
    Load Perch v2 from a SavedModel directory or a ``*.onnx`` file path (onnxruntime).

    Returns (model, infer_fn). For SavedModel, infer_fn is serving_default; for ONNX it is a
    thin wrapper. Call as ``infer_fn(inputs=_convert_to_tensor(x))`` with ndarray float32 of shape
    (batch, SAMPLE_RATE_HZ * SEGMENT_SECONDS) (same role as former ``tf.constant`` / ``convert_to_tensor``).
    Output keys ``embedding`` and ``label`` match
    TF (use .numpy() for arrays). If ONNX has no label output, ``label`` is a zero matrix sized
    to the Perch class count (prefer row count of assets/labels.csv beside the .onnx).

    SavedModel: if the path contains "cpu", GPUs are hidden before load to avoid cuInit errors
    with CPU-only builds.
    """
    d = Path(model_dir or PERCH_MODEL_DIR)
    if d.suffix.lower() == ".onnx":
        if not d.is_file():
            raise FileNotFoundError(f"Perch ONNX model not found: {d}")
        session, infer_fn = _load_perch_onnx(d)
        return session, infer_fn
    if not d.exists():
        raise FileNotFoundError(f"Perch model directory not found: {d}")

    tf = _import_tensorflow()
    if "cpu" in str(d).lower():
        tf.config.set_visible_devices([], "GPU")
    model = tf.saved_model.load(str(d))
    return model, model.signatures["serving_default"]


# -----------------------------------------------------------------------------
# Perch competition label mapping
# -----------------------------------------------------------------------------
def build_perch_competition_mapping(
    perch_model_dir: Path,
    taxonomy_df: "pd.DataFrame",
    primary_labels: "list[str]",
) -> dict:
    """
    Map competition primary_label list to Perch internal BC label indices.

    Reads {perch_model_dir}/assets/labels.csv and merges on scientific_name
    with the taxonomy DataFrame.

    Returns a dict with:
    - mapped_pos: competition column indices that have a Perch counterpart.
    - mapped_bc_indices: corresponding Perch internal indices.
    - no_label_index: sentinel value used for unmapped species.
    - bc_indices: full array of Perch indices for all primary_labels.
    """
    import os
    _RUN_IN_LOCAL = "IS_IN_LOCAL" in os.environ
    if not _RUN_IN_LOCAL:
        labels_path = perch_model_dir / "assets" / "labels.csv"
    else:
        labels_path = Path("data/perch_v2_labels.csv")

    bc_labels = pd.read_csv(labels_path).reset_index().rename(columns={"index": "bc_index", "inat2024_fsd50k": "scientific_name"})
    no_label_index = len(bc_labels)

    tax = taxonomy_df[["primary_label", "scientific_name"]].copy()
    tax["scientific_name"] = tax["scientific_name"].astype(str)
    bc_lookup = bc_labels[["bc_index", "scientific_name"]].copy()
    bc_lookup["scientific_name"] = bc_lookup["scientific_name"].astype(str)

    mapping = tax.merge(bc_lookup, on="scientific_name", how="left")
    mapping["bc_index"] = mapping["bc_index"].fillna(no_label_index).astype(int)
    label_to_bc = mapping.set_index("primary_label")["bc_index"]

    bc_indices = np.array(
        [int(label_to_bc.get(c, no_label_index)) for c in primary_labels],
        dtype=np.int32,
    )
    mapped_mask = bc_indices != no_label_index
    return {
        "bc_indices": bc_indices,
        "mapped_pos": np.where(mapped_mask)[0].astype(np.int32),
        "mapped_bc_indices": bc_indices[mapped_mask].astype(np.int32),
        "no_label_index": no_label_index,
    }


# -----------------------------------------------------------------------------
# Batch feature extraction — Perch
# -----------------------------------------------------------------------------
def extract_soundscapes_perch(
    soundscape_paths: "list[Path]",
    primary_labels: "list[str]",
    perch_mapping: dict,
    *,
    infer_fn,
    batch_files: int = 16,
    verbose: bool = True,
    terminate_time: "float | None" = None,
    max_workers: int = 4,
    family_proxy_map: dict | None = None,
    family_te_mode: str = FAMILY_TE_MODE_OFF,
    return_family_te: "bool | None" = None,
    sed_onnx_sessions: Optional[Sequence[Any]] = None,
    sed_probs_file_3d_out: Optional[np.ndarray] = None,
    sed_gaussian_sigma: float = 0.65,
    sed_log_fn: Optional[Callable[..., None]] = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, "np.ndarray | None", "np.ndarray | None"]:
    """
    Run batched Perch inference on soundscape files; return per-window tensors.

    Each file is split into WINDOWS_PER_MINUTE (12) windows of SEGMENT_SECONDS (5 s).
    Perch inference is called once per batch of files for GPU efficiency.

    Parameters
    ----------
    soundscape_paths : list of Path
        .ogg file paths to process.
    primary_labels : list of str
        Ordered list of 234 competition species labels.
    perch_mapping : dict
        Output of build_perch_competition_mapping() (mapped_pos, mapped_bc_indices).
    infer_fn :
        Perch serving_default signature (from load_perch_model()).
    batch_files : int
        Number of files per Perch inference call in batch mode.
    verbose : bool
        Print per-batch progress with timing.
    terminate_time : float or None
        Unix timestamp (time.time()) after which no new batches are started.
        Remaining files are zero-filled so the output always covers all input paths.
        None means no time limit.
    max_workers : int
        max_workers <= 1 uses serial batched infer_fn.
        max_workers > 1 uses ThreadPoolExecutor per-file infer.
    family_te_mode : str
        Family-proxy teacher from full Perch logits: ``off`` (default), ``max``, ``mean``, or ``both``.
        Non-``off`` requires ``family_proxy_map`` from ``build_perch_family_proxy_map()``.
        This only selects what to compute in **this** call; offline training caches should use
        ``both`` to match merged ``*_perch_cache.npz`` (``family_max_te`` + ``family_mean_te``).
    return_family_te : bool or None
        Legacy alias: if not None, overrides ``family_te_mode`` (True → ``both``, False → ``off``).
    sed_onnx_sessions : sequence or None
        Loaded distilled SED ORT sessions; paired with ``sed_probs_file_3d_out`` to run SED on the same
        ``read_soundscape_60s`` waveform already used for Perch (omit or None to preserve Perch-only behavior).
    sed_probs_file_3d_out : ndarray or None
        Pre-filled float32 buffer ``(n_files, WINDOWS_PER_MINUTE, n_species)`` (typically 0.5);
        receives per-file SED window probabilities when ``sed_onnx_sessions`` is non-empty.
    sed_gaussian_sigma : float
        Gaussian smoothing ``sigma`` passed to ``run_distilled_sed_onnx_on_mel`` when SED-from-Perch-wave is enabled.
    sed_log_fn : callable or None
        Optional logger forwarded to ONNX helpers on SED-from-Perch-wave failures.

    Returns
    -------
    meta_df : pd.DataFrame
        N*12 rows with columns: row_id, filename, window_idx, start_sec, end_sec,
        site, hour_utc, date.
    embeddings : np.ndarray, shape (N*12, PERCH_EMBED_DIM)
        Raw Perch embeddings (1536-d float32).
    scores : np.ndarray, shape (N*12, len(primary_labels))
        Competition-mapped Perch logits (234-d float32; 0 for unmapped species).
    family_max_te : np.ndarray or None
        Per-family max over proxy Perch logits; shape (N*12, n_families), or None if not requested.
    family_mean_te : np.ndarray or None
        Per-family mean over proxy Perch logits; shape (N*12, n_families), or None if not requested.
    """
    import time

    if return_family_te is not None:
        family_te_mode = FAMILY_TE_MODE_BOTH if bool(return_family_te) else FAMILY_TE_MODE_OFF
    ftm = str(family_te_mode).strip().lower()
    if ftm not in FAMILY_TE_MODES:
        raise ValueError(f"family_te_mode={family_te_mode!r} invalid; expected one of {FAMILY_TE_MODES}")
    need_max = ftm in (FAMILY_TE_MODE_MAX, FAMILY_TE_MODE_BOTH)
    need_mean = ftm in (FAMILY_TE_MODE_MEAN, FAMILY_TE_MODE_BOTH)

    n_files = len(soundscape_paths)
    n_rows = n_files * WINDOWS_PER_MINUTE
    n_species = len(primary_labels)

    embeddings = np.zeros((n_rows, PERCH_EMBED_DIM), dtype=np.float32)
    scores = np.zeros((n_rows, n_species), dtype=np.float32)
    meta_rows: list[dict] = []
    family_max = None
    family_mean = None
    target_to_bc_indices = None
    if need_max or need_mean:
        if family_proxy_map is None or "target_to_bc_indices" not in family_proxy_map:
            raise ValueError("family_te_mode!=off requires family_proxy_map with key 'target_to_bc_indices'.")
        target_to_bc_indices = family_proxy_map["target_to_bc_indices"]
        n_targets = len(target_to_bc_indices)
        if need_max:
            family_max = np.zeros((n_rows, n_targets), dtype=np.float32)
        if need_mean:
            family_mean = np.zeros((n_rows, n_targets), dtype=np.float32)

    mapped_pos: np.ndarray = perch_mapping["mapped_pos"]
    mapped_bc: np.ndarray = perch_mapping["mapped_bc_indices"]
    t0 = time.perf_counter()

    sed_from_perch_wave = False
    if sed_probs_file_3d_out is not None:
        if sed_onnx_sessions is None or len(sed_onnx_sessions) == 0:
            raise ValueError(
                "extract_soundscapes_perch: sed_probs_file_3d_out requires non-empty sed_onnx_sessions"
            )
        _eo_shape = tuple(sed_probs_file_3d_out.shape)
        _exp_shape = (n_files, WINDOWS_PER_MINUTE, n_species)
        if _eo_shape != _exp_shape:
            raise ValueError(f"sed_probs_file_3d_out shape {_eo_shape}; expected {_exp_shape}")
        sed_from_perch_wave = True

    # -------------------------------------------------------------------------
    # Optional SED ONNX on the Perch-loaded waveform (no second disk decode).
    # -------------------------------------------------------------------------
    def _write_sed_probs_for_x_windows(file_idx: int, x_12_windows: np.ndarray) -> None:
        """Accumulate distilled SED window probs into ``sed_probs_file_3d_out[file_idx]`` from reshaped perch audio."""

        if not sed_from_perch_wave: #or sed_probs_file_3d_out is None or sed_onnx_sessions is None:
            return
        try:
            mel = build_sed_distilled_public_onnx_mel_batch_from_waveform(
                np.asarray(x_12_windows, dtype=np.float32).reshape(-1),
                n_windows=WINDOWS_PER_MINUTE,
            )
            pm_in = run_distilled_sed_onnx_on_mel(
                sed_onnx_sessions,
                mel,
                gaussian_sigma=float(sed_gaussian_sigma),
                log_fn=sed_log_fn,
            )
            sed_probs_file_3d_out[file_idx] = _sed_align_window_probs_matrix(
                pm_in,
                n_windows=int(WINDOWS_PER_MINUTE),
                n_classes_expected=int(n_species),
                log_fn=sed_log_fn,
            )
        except Exception as exc:
            if sed_log_fn is not None:
                sed_log_fn(
                    f"[sed onnx] extract_soundscapes_perch SED-from-wave failed idx={file_idx} ({exc}); "
                    "leaving neutral buffer row"
                )

    def _reduce_family_te(logits_2d: np.ndarray) -> tuple["np.ndarray | None", "np.ndarray | None"]:
        """Reduce full Perch logits to family-level max and/or mean tensors."""
        if (not need_max) and (not need_mean):
            return None, None
        if target_to_bc_indices is None:
            return None, None
        n_rows_local = int(logits_2d.shape[0])
        n_targets_local = len(target_to_bc_indices)
        out_max = (
            np.zeros((n_rows_local, n_targets_local), dtype=np.float32) if need_max else None
        )
        out_mean = (
            np.zeros((n_rows_local, n_targets_local), dtype=np.float32) if need_mean else None
        )
        for ci, bc_idx in enumerate(target_to_bc_indices):
            idx = np.asarray(bc_idx, dtype=np.int32)
            if idx.size == 0:
                continue
            sub = logits_2d[:, idx]
            if out_max is not None:
                out_max[:, ci] = sub.max(axis=1).astype(np.float32, copy=False)
            if out_mean is not None:
                out_mean[:, ci] = sub.mean(axis=1).astype(np.float32, copy=False)
        return out_max, out_mean

    def _fill_family_te_rows(dst_start: int, dst_end: int, logits_2d: np.ndarray) -> None:
        """Aggregate full Perch logits into family max/mean TE for row slice [dst_start:dst_end)."""
        if (not need_max) and (not need_mean):
            return
        red_max, red_mean = _reduce_family_te(logits_2d)
        if family_max is not None and red_max is not None:
            family_max[dst_start:dst_end] = red_max
        if family_mean is not None and red_mean is not None:
            family_mean[dst_start:dst_end] = red_mean

    def _make_meta_rows(path: Path) -> list:
        """Build 12 metadata rows for one soundscape file (no audio loading)."""
        fm = parse_soundscape_filename(path.name)
        stem = path.stem
        rows = []
        for wi, s in enumerate(range(0, 60, SEGMENT_SECONDS)):
            e = s + SEGMENT_SECONDS
            rows.append({
                "row_id": f"{stem}_{e}",
                "filename": path.name,
                "window_idx": wi,
                "start_sec": s,
                "end_sec": e,
                "site": fm["site"],
                "hour_utc": fm["hour_utc"],
                "date": fm["date"],
            })
        return rows

    if int(max_workers) > 1:
        from concurrent.futures import ThreadPoolExecutor

        def _load_one_file(args):
            """Thread worker: load/reshape one file only (no infer_fn)."""
            i, path = args
            rows = _make_meta_rows(path)
            y60 = read_soundscape_60s(path)
            x = y60.reshape(WINDOWS_PER_MINUTE, -1).astype(np.float32, copy=False)
            return i, rows, x

        done = 0
        timed_out_reported = False
        last_log_done = 0
        last_log_t = t0
        
        # To avoid OOM from loading 10,000+ audio files into memory at once, we 
        # process the file list in manageable chunks (e.g., 100 files).
        # This limits the RAM buffer to roughly 100 * 7.5MB = 750MB.
        chunk_size = 1000

        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as executor:
            for chunk_start in range(0, n_files, chunk_size):
                chunk_end = min(chunk_start + chunk_size, n_files)
                chunk_paths = soundscape_paths[chunk_start : chunk_end]
                
                # Use executor.map on the chunk (maintains order within chunk)
                for i, rows, x in executor.map(_load_one_file, enumerate(chunk_paths, start=chunk_start)):
                    meta_rows.extend(rows)
                    row0 = i * WINDOWS_PER_MINUTE
                    row1 = row0 + WINDOWS_PER_MINUTE

                    if terminate_time is not None and time.time() > terminate_time:
                        if not timed_out_reported:
                            remaining = n_files - done
                            print(
                                f"[perch] terminate_time reached at file {done}/{n_files} — "
                                f"zero-filling remaining {remaining} files"
                            )
                            timed_out_reported = True
                        done += 1
                        continue

                    try:
                        outputs = infer_fn(inputs=_convert_to_tensor(x))
                        file_emb = outputs["embedding"].numpy().astype(np.float32, copy=False)
                        file_logits = outputs["label"].numpy().astype(np.float32, copy=False)
                        file_scores = np.zeros((WINDOWS_PER_MINUTE, n_species), dtype=np.float32)
                        file_scores[:, mapped_pos] = file_logits[:, mapped_bc]
                        embeddings[row0:row1] = file_emb
                        scores[row0:row1] = file_scores
                        _fill_family_te_rows(row0, row1, file_logits)
                    except Exception as exc:
                        print(f"[warn] perch infer_fn failed file={soundscape_paths[i].name}: {exc} — zero-filling 12 rows")

                    _write_sed_probs_for_x_windows(i, x)

                    done += 1

                    if verbose and (done % max(1, int(batch_files)) == 0 or done == n_files):
                        elapsed = time.perf_counter() - t0
                        sec_per_file = elapsed / max(done, 1)
                        eta_sec = sec_per_file * max(n_files - done, 0)
                        batch_elapsed = time.perf_counter() - last_log_t
                        batch_done = done - last_log_done
                        print(
                            f"[perch] processed files {done}/{n_files} | "
                            f"batch_sec={batch_elapsed:.1f}s | "
                            f"batch_n={batch_done} | "
                            f"elapsed={elapsed:.1f}s | "
                            f"sec_per_file={sec_per_file:.2f}s | "
                            f"eta={eta_sec / 60.0:.1f}m"
                        )
                        last_log_done = done
                        last_log_t = time.perf_counter()
    else:
        def _read_batch(batch_paths):
            """Read audio files for one batch into a float32 array plus metadata rows."""
            bn = len(batch_paths)
            bw = bn * WINDOWS_PER_MINUTE
            x = np.empty((bw, SAMPLE_RATE_HZ * SEGMENT_SECONDS), dtype=np.float32)
            rows = []
            x_pos = 0
            for path in batch_paths:
                y60 = read_soundscape_60s(path)
                x[x_pos: x_pos + WINDOWS_PER_MINUTE] = y60.reshape(WINDOWS_PER_MINUTE, -1)
                rows.extend(_make_meta_rows(path))
                x_pos += WINDOWS_PER_MINUTE
            return x, rows

        write_row = 0
        timed_out = False
        for start in range(0, n_files, batch_files):
            batch_paths = soundscape_paths[start: start + batch_files]

            if terminate_time is not None and time.time() > terminate_time:
                if not timed_out:
                    remaining = n_files - start
                    print(f"[perch] terminate_time reached at file {start}/{n_files} — zero-filling remaining {remaining} files")
                    timed_out = True
                for path in batch_paths:
                    meta_rows.extend(_make_meta_rows(path))
                write_row += len(batch_paths) * WINDOWS_PER_MINUTE
                continue

            x, rows = _read_batch(batch_paths)
            meta_rows.extend(rows)
            batch_windows = len(rows)

            try:
                outputs = infer_fn(inputs=_convert_to_tensor(x))
                batch_emb = outputs["embedding"].numpy().astype(np.float32, copy=False)
                batch_logits = outputs["label"].numpy().astype(np.float32, copy=False)
                embeddings[write_row: write_row + batch_windows] = batch_emb
                scores[write_row: write_row + batch_windows, mapped_pos] = (
                    batch_logits[:, mapped_bc]
                )
                _fill_family_te_rows(write_row, write_row + batch_windows, batch_logits)
            except Exception as exc:
                print(f"[warn] perch infer_fn failed at batch start={start}: {exc} — zero-filling {batch_windows} rows")
            for bi in range(len(batch_paths)):
                fidx = start + bi
                sl0 = bi * WINDOWS_PER_MINUTE
                sl1 = sl0 + WINDOWS_PER_MINUTE
                _write_sed_probs_for_x_windows(fidx, x[sl0:sl1])

            write_row += batch_windows

            if verbose:
                done = min(start + batch_files, n_files)
                elapsed = time.perf_counter() - t0
                sec_per_file = elapsed / max(done, 1)
                eta_sec = sec_per_file * max(n_files - done, 0)
                print(
                    f"[perch] processed files {done}/{n_files} | "
                    f"elapsed={elapsed:.1f}s | "
                    f"sec_per_file={sec_per_file:.2f}s | "
                    f"eta={eta_sec / 60.0:.1f}m"
                )

            del x

    return pd.DataFrame(meta_rows), embeddings, scores, family_max, family_mean


# -----------------------------------------------------------------------------
# Focus train_audio Perch extraction
# -----------------------------------------------------------------------------
def extract_focus_perch_embeddings(
    train_audio_paths: "list[Path]",
    *,
    infer_fn,
    perch_mapping: dict | None = None,
    n_species: int = 234,
    batch_files: int = 32,
    focus_meta_df: "pd.DataFrame | None" = None,
    species_list: "list[str] | None" = None,
    verbose: bool = True,
    max_workers: int = 4,
    family_proxy_map: dict | None = None,
    family_te_mode: str = FAMILY_TE_MODE_OFF,
    return_family_te: "bool | None" = None,
) -> Union[
    np.ndarray,
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]],
]:
    """
    Extract Perch embeddings for train_audio files using parallel loading.
    
    If perch_mapping is provided, extracts logits. Supports chunked pre-fetching 
    to handle 35,000+ files without OOM.

    When ``perch_mapping`` is set, returns a 4-tuple
    ``(emb, scores, family_max_te, family_mean_te)`` where unused family TE slots are ``None``
    (controlled by ``family_te_mode``). Without ``perch_mapping``, returns embeddings only.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    if return_family_te is not None:
        family_te_mode = FAMILY_TE_MODE_BOTH if bool(return_family_te) else FAMILY_TE_MODE_OFF
    ftm = str(family_te_mode).strip().lower()
    if ftm not in FAMILY_TE_MODES:
        raise ValueError(f"family_te_mode={family_te_mode!r} invalid; expected one of {FAMILY_TE_MODES}")
    need_max = ftm in (FAMILY_TE_MODE_MAX, FAMILY_TE_MODE_BOTH)
    need_mean = ftm in (FAMILY_TE_MODE_MEAN, FAMILY_TE_MODE_BOTH)

    n_files = len(train_audio_paths)
    emb = np.zeros((n_files, PERCH_EMBED_DIM), dtype=np.float32)
    scores = np.zeros((n_files, n_species), dtype=np.float32) if perch_mapping else None
    family_max = None
    family_mean = None
    target_to_bc_indices = None
    if perch_mapping and (need_max or need_mean):
        if family_proxy_map is None or "target_to_bc_indices" not in family_proxy_map:
            raise ValueError("family_te_mode!=off requires family_proxy_map with key 'target_to_bc_indices'.")
        target_to_bc_indices = family_proxy_map["target_to_bc_indices"]
        n_targets = len(target_to_bc_indices)
        if need_max:
            family_max = np.zeros((n_files, n_targets), dtype=np.float32)
        if need_mean:
            family_mean = np.zeros((n_files, n_targets), dtype=np.float32)
    
    def _load_one_focus(args):
        i, path = args
        return i, read_train_audio_focus_5s(path)

    t0 = time.perf_counter()
    done = 0
    chunk_size = 500  # files per pre-fetch chunk
    
    if perch_mapping:
        mapped_pos = perch_mapping["mapped_pos"]
        mapped_bc = perch_mapping["mapped_bc_indices"]

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as executor:
        for chunk_start in range(0, n_files, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_files)
            chunk_paths = train_audio_paths[chunk_start : chunk_end]
            
            # Map returns 5s waveforms
            batch_x_buffer = []
            batch_indices = []
            
            for i, x5 in executor.map(_load_one_focus, enumerate(chunk_paths, start=chunk_start)):
                batch_x_buffer.append(x5)
                batch_indices.append(i)
                
                # Internal batching for infer_fn
                if len(batch_x_buffer) >= batch_files or i == chunk_end - 1:
                    x_stack = np.stack(batch_x_buffer, axis=0)
                    out = infer_fn(inputs=_convert_to_tensor(x_stack))
                    b_emb = out["embedding"].numpy().astype(np.float32, copy=False)
                    b_label = out["label"].numpy().astype(np.float32, copy=False)
                    
                    batch_family_red = None
                    if (need_max or need_mean) and target_to_bc_indices is not None:
                        # Feature module: aggregate full Perch logits into family max/mean in batch.
                        n_targets_local = len(target_to_bc_indices)
                        batch_fmax = (
                            np.zeros((b_label.shape[0], n_targets_local), dtype=np.float32)
                            if need_max
                            else None
                        )
                        batch_fmean = (
                            np.zeros((b_label.shape[0], n_targets_local), dtype=np.float32)
                            if need_mean
                            else None
                        )
                        for ci, bc_idx in enumerate(target_to_bc_indices):
                            idx = np.asarray(bc_idx, dtype=np.int32)
                            if idx.size == 0:
                                continue
                            sub = b_label[:, idx]
                            if batch_fmax is not None:
                                batch_fmax[:, ci] = sub.max(axis=1).astype(np.float32, copy=False)
                            if batch_fmean is not None:
                                batch_fmean[:, ci] = sub.mean(axis=1).astype(np.float32, copy=False)
                        batch_family_red = (batch_fmax, batch_fmean)

                    for bi, abs_idx in enumerate(batch_indices):
                        emb[abs_idx] = b_emb[bi]
                        if scores is not None:
                            scores[abs_idx, mapped_pos] = b_label[bi, mapped_bc]
                        if batch_family_red is not None:
                            bfmax, bfmean = batch_family_red
                            if family_max is not None and bfmax is not None:
                                family_max[abs_idx] = bfmax[bi]
                            if family_mean is not None and bfmean is not None:
                                family_mean[abs_idx] = bfmean[bi]

                    done += len(batch_x_buffer)
                    if verbose:
                        elapsed = time.perf_counter() - t0
                        print(f"[focus perch] processed {done}/{n_files} | elapsed={elapsed:.1f}s")
                    
                    batch_x_buffer = []
                    batch_indices = []

    # Optional synthetic logit injection for gap species unlearned by Perch
    if scores is not None and focus_meta_df is not None and species_list is not None:
        for i in range(min(n_files, len(focus_meta_df))):
            r = focus_meta_df.iloc[i]
            pl = str(r.get("primary_label", ""))
            if pl in species_list:
                pl_idx = species_list.index(pl)
                cls = str(r.get("class_name", ""))
                rating = float(r.get("rating", 0.0)) if pd.notna(r.get("rating")) else 0.0
                
                if "Aves" in cls:
                    if rating >= 4.5:
                        art_score = 15.0
                    elif rating >= 3.5:
                        art_score = 12.0
                    else:
                        art_score = 7.5 + (rating * 1.5)
                else:
                    # Non-Aves with usually 0 rating (iNat datasets)
                    art_score = 12.75
                    
                scores[i, pl_idx] = art_score

    if scores is not None:
        return emb, scores, family_max, family_mean
    return emb


# -----------------------------------------------------------------------------
# Family proxy TE (taxonomy + Perch-label-space aggregation)
# -----------------------------------------------------------------------------
def _taxonomy_group_series(taxonomy_df: "pd.DataFrame") -> "pd.Series":
    """Pick taxonomy grouping column with fallback: family -> order -> class_name -> Unknown."""
    for col in ("family", "order", "class_name"):
        if col in taxonomy_df.columns:
            s = taxonomy_df[col].astype(str).fillna("Unknown")
            return s.mask(s.str.strip() == "", "Unknown")
    return pd.Series(["Unknown"] * len(taxonomy_df), index=taxonomy_df.index, dtype=object)


def _scientific_to_genus(name: object) -> str:
    """Extract genus token from scientific name text."""
    s = str(name or "").strip()
    if not s:
        return ""
    return s.split()[0]


def build_perch_family_proxy_map(
    perch_model_dir: Path,
    taxonomy_df: "pd.DataFrame",
    primary_labels: "list[str]",
) -> dict[str, Any]:
    """
    Build family-level proxy mapping in Perch label space.

    Core idea (aligned with notebook proxy style):
    - Taxonomy provides group (family/order/class_name fallback) per competition class.
    - Taxonomy scientific_name provides genus -> group relation.
    - Perch labels.csv provides scientific_name for all Perch classes.
    - Any Perch class whose genus maps to the same group is considered a proxy member.

    Returns a dict with:
    - target_to_bc_indices: list[np.ndarray], length=n_families
    - family_names: list[str], ordered family/group names
    - group_to_bc_indices: dict[str, np.ndarray], debug/inspection use
    - n_families: int
    """
    import os

    # Resolve Perch labels.csv path consistently with existing mapping utility.
    _RUN_IN_LOCAL = "IS_IN_LOCAL" in os.environ
    labels_path = (perch_model_dir / "assets" / "labels.csv") if not _RUN_IN_LOCAL else Path("data/perch_v2_labels.csv")
    bc_labels = (
        pd.read_csv(labels_path)
        .reset_index()
        .rename(columns={"index": "bc_index", "inat2024_fsd50k": "scientific_name"})
    )
    if "scientific_name" not in bc_labels.columns:
        raise KeyError(f"Perch labels missing scientific_name column: {labels_path}")

    req_cols = {"primary_label", "scientific_name"}
    missing = req_cols - set(taxonomy_df.columns)
    if missing:
        raise KeyError(f"taxonomy_df missing required columns: {sorted(missing)}")

    tax = taxonomy_df.copy()
    tax["_group"] = _taxonomy_group_series(tax)
    tax["_genus"] = tax["scientific_name"].map(_scientific_to_genus)

    # Genus -> group dictionary from taxonomy (first non-empty mapping wins).
    genus_to_group: dict[str, str] = {}
    for _, r in tax.iterrows():
        g = str(r["_genus"] or "").strip()
        grp = str(r["_group"] or "Unknown")
        if g and g not in genus_to_group:
            genus_to_group[g] = grp

    # Perch all-label membership by taxonomy group (through genus bridge).
    group_to_bc: dict[str, list[int]] = {}
    for _, r in bc_labels.iterrows():
        bc_idx = int(r["bc_index"])
        genus = _scientific_to_genus(r.get("scientific_name", ""))
        grp = genus_to_group.get(genus, None)
        if grp is None:
            continue
        group_to_bc.setdefault(grp, []).append(bc_idx)

    group_to_bc_indices: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.int32) for k, v in group_to_bc.items()
    }

    # Keep family order stable and aligned with training taxonomy grouping logic.
    label_to_group = tax.set_index("primary_label")["_group"].to_dict()
    family_names = sorted({str(label_to_group.get(lb, "Unknown")) for lb in primary_labels})
    target_to_bc_indices: list[np.ndarray] = [
        group_to_bc_indices.get(fam, np.zeros((0,), dtype=np.int32))
        for fam in family_names
    ]

    return {
        "target_to_bc_indices": target_to_bc_indices,
        "family_names": family_names,
        "group_to_bc_indices": group_to_bc_indices,
        "n_families": int(len(family_names)),
    }


def compute_family_te_from_perch_logits(
    perch_logits_all: np.ndarray,
    family_proxy_map: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute family TE features from full Perch logits.

    Inputs:
    - perch_logits_all: (N, C_perch) full-label logits.
    - family_proxy_map: output of build_perch_family_proxy_map().

    Outputs:
    - family_max:  (N, F)
    - family_mean: (N, F)  # mean includes all proxy members
    - family_te:   (N, 2F) = concat([family_max, family_mean], axis=1)
    """
    lg = np.asarray(perch_logits_all, dtype=np.float32)
    if lg.ndim != 2:
        raise ValueError(f"perch_logits_all must be 2D, got shape={lg.shape}")
    target_to_bc_indices = family_proxy_map.get("target_to_bc_indices", None)
    if target_to_bc_indices is None:
        raise KeyError("family_proxy_map missing key: target_to_bc_indices")

    n = lg.shape[0]
    n_targets = len(target_to_bc_indices)
    family_max = np.zeros((n, n_targets), dtype=np.float32)
    family_mean = np.zeros((n, n_targets), dtype=np.float32)

    # Feature module: per family, aggregate Perch label logits of its proxy set.
    for ci, bc_idx in enumerate(target_to_bc_indices):
        idx = np.asarray(bc_idx, dtype=np.int32)
        if idx.size == 0:
            continue
        sub = lg[:, idx]
        family_max[:, ci] = sub.max(axis=1).astype(np.float32, copy=False)
        family_mean[:, ci] = sub.mean(axis=1).astype(np.float32, copy=False)

    family_te = np.concatenate([family_max, family_mean], axis=1).astype(np.float32, copy=False)
    return family_max, family_mean, family_te


# =============================================================================
# Distilled public SED ONNX (BirdCLEF 2026)
# =============================================================================
# Mel input construction and ONNXRuntime multi-fold stacking for Tucker Arrants
# distilled public SED ONNX (notebook-aligned recipe).

SED_DISTILLED_PUBLIC_SR_HZ = 32000
SED_DISTILLED_PUBLIC_CHUNK_SEC = 5
SED_DISTILLED_PUBLIC_FILE_SEC = 60
_SED_CHUNK_SAMPLES = int(SED_DISTILLED_PUBLIC_SR_HZ * SED_DISTILLED_PUBLIC_CHUNK_SEC)
_SED_FILE_SAMPLES = int(SED_DISTILLED_PUBLIC_SR_HZ * SED_DISTILLED_PUBLIC_FILE_SEC)

_SED_N_MELS = 256
_SED_N_FFT = 2048
_SED_HOP_LENGTH = 512
_SED_FMIN = 20
_SED_FMAX = 16000
_SED_TOP_DB = 80


def _sed_distilled_load_mono_32k(path: Union[str, Path]) -> np.ndarray:
    """Load soundscape clip as float32 mono at SED_DISTILLED_PUBLIC_SR_HZ."""

    path = Path(path)
    try:
        import soundfile as sf

        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1).astype(np.float32, copy=False)
        wav = wav.astype(np.float32, copy=False)
        sr_int = int(sr)
        if sr_int != SED_DISTILLED_PUBLIC_SR_HZ:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr_int, target_sr=SED_DISTILLED_PUBLIC_SR_HZ).astype(np.float32, copy=False)
        return wav
    except Exception:
        import librosa

        wav_arr, _ = librosa.load(str(path), sr=SED_DISTILLED_PUBLIC_SR_HZ, mono=True)
        return np.asarray(wav_arr, dtype=np.float32)


def _sed_distilled_fixed_waveform_chunks(
    wav: np.ndarray,
    *,
    n_windows: int,
) -> np.ndarray:
    """Crop/pad central 60s then split into n_windows contiguous 5s chunks (float32)."""

    wav_u = np.asarray(wav, dtype=np.float32).reshape(-1)
    target_n = _SED_FILE_SAMPLES
    if wav_u.shape[0] < target_n:
        wav_u = np.pad(wav_u, (0, target_n - wav_u.shape[0])).astype(np.float32, copy=False)
    else:
        wav_u = wav_u[:target_n].astype(np.float32, copy=False)

    nw_segments = int(SED_DISTILLED_PUBLIC_FILE_SEC // SED_DISTILLED_PUBLIC_CHUNK_SEC)
    chunks = wav_u.reshape(nw_segments, _SED_CHUNK_SAMPLES)
    need = int(n_windows)
    if chunks.shape[0] > need:
        chunks = chunks[:need]
    elif chunks.shape[0] < need:
        pad = np.zeros((need - chunks.shape[0], _SED_CHUNK_SAMPLES), dtype=np.float32)
        chunks = np.concatenate([chunks, pad], axis=0)
    return chunks.astype(np.float32, copy=False)


def _sed_distilled_chunks_to_mel_batch(chunks: np.ndarray) -> np.ndarray:
    """Per-notebook mel+log scaling + chunk-wise normalization; shape (n, 1, n_mels, time)."""

    import librosa

    mels: list[np.ndarray] = []
    for x in chunks:
        s = librosa.feature.melspectrogram(
            y=np.asarray(x, dtype=np.float32),
            sr=SED_DISTILLED_PUBLIC_SR_HZ,
            n_fft=_SED_N_FFT,
            hop_length=_SED_HOP_LENGTH,
            n_mels=_SED_N_MELS,
            fmin=_SED_FMIN,
            fmax=_SED_FMAX,
            power=2.0,
        )
        s = librosa.power_to_db(s, top_db=_SED_TOP_DB).astype(np.float64, copy=False)
        mu = float(s.mean())
        sd = float(s.std())
        if sd < 1e-6:
            sd = 1e-6
        s = (s - mu) / sd
        mels.append(s.astype(np.float32, copy=False))
    stacked = np.stack(mels).astype(np.float32, copy=False)
    return stacked[:, None, :, :]


def build_sed_distilled_public_onnx_mel_batch_from_waveform(
    wav_mono_float32_sixty_s: np.ndarray,
    *,
    n_windows: int = 12,
) -> np.ndarray:
    """
    Build float32 SED ONNX mel batch from mono waveform at ``SED_DISTILLED_PUBLIC_SR_HZ``.

    Input must match the competition soundscape convention used by ``read_soundscape_60s``
    (one minute padded/trimmed to ``SED_DISTILLED_PUBLIC_SR_HZ * SED_DISTILLED_PUBLIC_FILE_SEC``
    samples): same array can be reshaped into Perch windows and fed here without disk I/O.

    Returns:
        ndarray of shape ``(n_windows, 1, n_mels, n_time_frames)``.
    """

    wav = np.asarray(wav_mono_float32_sixty_s, dtype=np.float32).reshape(-1)
    chunks = _sed_distilled_fixed_waveform_chunks(wav, n_windows=n_windows)
    return _sed_distilled_chunks_to_mel_batch(chunks).astype(np.float32, copy=False)


def build_sed_distilled_public_onnx_mel_batch(
    soundscape_audio_path: Union[str, Path],
    *,
    n_windows: int = 12,
) -> np.ndarray:
    """
    Build float32 ONNX input tensor from a BirdCLEF soundscape (.ogg/.wav/etc.) path.

    Returns:
        ndarray of shape (n_windows, 1, n_mels, n_time_frames).
    """

    wav = _sed_distilled_load_mono_32k(soundscape_audio_path)
    return build_sed_distilled_public_onnx_mel_batch_from_waveform(wav, n_windows=n_windows)


def _sed_align_window_probs_matrix(
    pm: np.ndarray,
    *,
    n_windows: int,
    n_classes_expected: int,
    log_fn: Optional[Callable[..., None]] = None,
) -> np.ndarray:
    """Normalize one file's ONNX SED probs to shape (n_windows, n_classes_expected); pad/truncate cols like branch helper."""

    nw = int(n_windows)
    nexp = int(n_classes_expected)
    neutral = np.full((nw, nexp), 0.5, dtype=np.float32)
    pm_np = np.asarray(pm, dtype=np.float32)
    if pm_np.ndim != 2 or pm_np.shape[0] != nw:
        if log_fn is not None:
            log_fn(f"[sed onnx] bad window axis shape={np.shape(pm)} vs n_windows={nw}; neutral fallback")
        return neutral
    nc_raw = int(pm_np.shape[-1])
    if nc_raw != nexp:
        if log_fn is not None:
            log_fn(f"[sed onnx] ONNX n_classes={nc_raw} vs competition={nexp}; pad/truncate columns")
        fixed = np.full((nw, nexp), 0.5, dtype=np.float32)
        take = min(nc_raw, nexp)
        fixed[:, :take] = pm_np[:, :take]
        return fixed
    return pm_np.astype(np.float32, copy=False)


def list_sed_fold_onnx_paths(sed_onnx_dir: Union[str, Path]) -> list[Path]:
    """Return fold ONNX checkpoints under sed_onnx_dir, sorted by sed_fold(\\d+)."""

    sed_onnx_dir = Path(sed_onnx_dir)

    def _sort_key(p: Path) -> int:
        m = re.search(r"sed_fold(\d+)", p.name, re.I)
        return int(m.group(1)) if m else -1

    paths = sorted(sed_onnx_dir.glob("sed_fold*.onnx"), key=_sort_key)
    return [p for p in paths if p.is_file()]


def load_sed_onnx_inference_sessions(onnx_paths: Sequence[Path]) -> list:
    """Load onnxruntime InferenceSession per path (CUDA if available, else CPU)."""

    import onnxruntime as ort

    sessions: list = []
    for p in onnx_paths:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        avail = ort.get_available_providers()
        providers = [x for x in ("CUDAExecutionProvider", "CPUExecutionProvider") if x in avail]
        sessions.append(
            ort.InferenceSession(str(Path(p).resolve()), sess_options=so, providers=providers),
        )
    return sessions


def _sed_stack_sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic for ONNX logits before temporal blend."""

    z = np.asarray(x, dtype=np.float64)
    z = np.clip(z, -50.0, 50.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _sed_onnx_clip_frame_blend_probs(
    clip_logits: np.ndarray,
    frame_logits: np.ndarray,
    *,
    log_fn: Optional[Callable[..., None]] = None,
) -> np.ndarray | None:
    """Raw distilled-SED blend: 0.5*sigmoid(clip) + 0.5*sigmoid(frame_max) per window."""

    clip_logits = np.clip(np.asarray(clip_logits, dtype=np.float64), -50.0, 50.0)
    frame_max = np.asarray(frame_logits, dtype=np.float64)
    while frame_max.ndim > 3:
        frame_max = frame_max.max(axis=1)
    if frame_max.ndim == 3:
        frame_max = frame_max.max(axis=1)

    nc = int(clip_logits.shape[-1])
    if frame_max.ndim != 2 or frame_max.shape[0] != clip_logits.shape[0]:
        if log_fn is not None:
            log_fn(
                f"[sed onnx] frame tensor shape mismatch clip={clip_logits.shape} "
                f"frame_raw={np.shape(frame_logits)}; attempting reshape",
            )
        fx = np.asarray(frame_logits, dtype=np.float64)
        fx = fx.reshape(fx.shape[0], fx.shape[1], -1).max(axis=1)
        if int(fx.shape[-1]) != nc:
            if log_fn is not None:
                log_fn(
                    "[sed onnx] clip vs frame class dim mismatch "
                    f"clip_nc={nc} frame_nc={fx.shape[-1]}; skip fold",
                )
            return None
        frame_max = fx
    elif int(frame_max.shape[-1]) != nc:
        if log_fn is not None:
            log_fn(
                "[sed onnx] clip vs frame tail mismatch "
                f"clip_nc={nc} frame_nc={frame_max.shape[-1]}; skip fold",
            )
        return None

    p_fold = 0.5 * _sed_stack_sigmoid(clip_logits) + 0.5 * _sed_stack_sigmoid(frame_max)
    return np.asarray(p_fold, dtype=np.float32)


def run_distilled_sed_onnx_single_session_on_mel(
    session: Any,
    mel: np.ndarray,
    *,
    gaussian_sigma: float = 0.0,
    log_fn: Optional[Callable[..., None]] = None,
    tax_smooth_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """
    Single-fold ONNX forward on mel batch (diagnostic OOF path).

    Returns probabilities with shape (n_windows, n_classes). No cross-fold averaging.
    ``gaussian_sigma`` defaults to 0 (raw per-window blend); inference may use >0.
    """

    inp = session.get_inputs()[0]
    feed = session.run(None, {inp.name: mel})
    if len(feed) < 2:
        raise RuntimeError("run_distilled_sed_onnx_single_session_on_mel: session returned <2 outputs")
    p_fold = _sed_onnx_clip_frame_blend_probs(feed[0], feed[1], log_fn=log_fn)
    if p_fold is None:
        raise RuntimeError("run_distilled_sed_onnx_single_session_on_mel: could not build clip/frame blend")
    
    if tax_smooth_fn is not None:
        p_fold = tax_smooth_fn(p_fold)
        
    sig = float(gaussian_sigma)
    if sig > 0.0 and int(p_fold.shape[0]) > 1:
        from scipy.ndimage import gaussian_filter1d

        p_fold = gaussian_filter1d(p_fold, sigma=sig, axis=0, mode="nearest").astype(np.float32, copy=False)
    return np.clip(p_fold.astype(np.float32, copy=False), 0.0, 1.0)


def run_distilled_sed_onnx_on_mel(
    sessions: Sequence,
    mel: np.ndarray,
    *,
    gaussian_sigma: float,
    log_fn: Optional[Callable[..., None]] = None,
    tax_smooth_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """
    Multi-fold ONNX forward + temporal Gaussian smoothing on window axis (axis=0).

    Returns probabilities with shape (n_windows, n_classes).
    """

    if not sessions:
        raise ValueError("run_distilled_sed_onnx_on_mel: empty sessions")

    p_sum: Optional[np.ndarray] = None
    n_classes_seen: Optional[int] = None
    n_folds_used = 0

    for sess in sessions:
        inp = sess.get_inputs()[0]
        in_name = inp.name
        feed = sess.run(None, {in_name: mel})
        if len(feed) < 2:
            if log_fn is not None:
                log_fn("[sed onnx] unexpected session outputs (<2); skipping fold")
            continue
        p_fold = _sed_onnx_clip_frame_blend_probs(feed[0], feed[1], log_fn=log_fn)
        if p_fold is None:
            continue
        if p_sum is None:
            n_classes_seen = int(p_fold.shape[-1])
            p_sum = np.zeros_like(p_fold, dtype=np.float32)
        elif int(p_fold.shape[-1]) != int(n_classes_seen):
            if log_fn is not None:
                log_fn("[sed onnx] inconsistent n_classes across folds; skip fold output")
            continue
        p_sum += p_fold
        n_folds_used += 1

    if p_sum is None or n_folds_used <= 0:
        raise RuntimeError("run_distilled_sed_onnx_on_mel: no valid fold computed")

    p_mean = (p_sum / float(n_folds_used)).astype(np.float32, copy=False)
    
    if tax_smooth_fn is not None:
        p_mean = tax_smooth_fn(p_mean)
        
    sig = float(gaussian_sigma)
    if sig > 0.0 and int(p_mean.shape[0]) > 1:
        from scipy.ndimage import gaussian_filter1d

        p_mean = gaussian_filter1d(p_mean, sigma=sig, axis=0, mode="nearest").astype(np.float32, copy=False)

    return np.clip(p_mean.astype(np.float32, copy=False), 0.0, 1.0)


def sed_onnx_branch_probs_from_ogg_paths(
    ogg_paths: Sequence[Union[str, Path]],
    sessions: Sequence,
    *,
    n_classes_expected: int,
    n_windows: int,
    gaussian_sigma: float,
    log_fn: Optional[Callable[..., None]] = None,
    prefetch_wavs_mono_sixty_s: Sequence[Union[np.ndarray, None]] | None = None,
    tax_smooth_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> tuple[np.ndarray, list[Path]]:
    """
    Concatenate distilled SED window probs across paths using mel extraction + ONNX stack.

    On missing/unreadable audio paths: emits n_windows neutral 0.5 rows per path.

    When ``prefetch_wavs_mono_sixty_s`` is set, it must be the same length as ``ogg_paths``;
    entries that are not ``None`` must be mono float32 waveforms aligned with ``read_soundscape_60s``
    (no extra disk read for mel for those indices).
    """

    paths = [Path(x) for x in ogg_paths]
    nw = int(n_windows)
    nexp = int(n_classes_expected)

    prefetch = prefetch_wavs_mono_sixty_s
    if prefetch is not None and len(prefetch) != len(paths):
        raise ValueError(
            f"prefetch_wavs_mono_sixty_s length {len(prefetch)} must match ogg_paths length {len(paths)}"
        )

    chunks_out: list[np.ndarray] = []

    for fi, pth in enumerate(paths):
        neutral_row = np.full((nw, nexp), 0.5, dtype=np.float32)
        pre_wav = None if prefetch is None else prefetch[fi]

        if pre_wav is not None:
            try:
                mel = build_sed_distilled_public_onnx_mel_batch_from_waveform(
                    np.asarray(pre_wav, dtype=np.float32),
                    n_windows=nw,
                )
                pm = run_distilled_sed_onnx_on_mel(
                    sessions,
                    mel,
                    gaussian_sigma=gaussian_sigma,
                    log_fn=log_fn,
                    tax_smooth_fn=tax_smooth_fn,
                )
                chunks_out.append(_sed_align_window_probs_matrix(pm, n_windows=nw, n_classes_expected=nexp, log_fn=log_fn))
            except Exception as exc:
                if log_fn is not None:
                    log_fn(f"[sed onnx] failed prefetch-wav idx={fi} path={pth} ({exc}); using neutral probs")
                chunks_out.append(neutral_row)
            continue

        if not pth.is_file():
            if log_fn is not None:
                log_fn(f"[sed onnx] missing ogg ({pth}); using neutral probs")
            chunks_out.append(neutral_row)
            continue
        try:
            mel = build_sed_distilled_public_onnx_mel_batch(pth, n_windows=nw)
            pm = run_distilled_sed_onnx_on_mel(
                sessions,
                mel,
                gaussian_sigma=gaussian_sigma,
                log_fn=log_fn,
                tax_smooth_fn=tax_smooth_fn,
            )
        except Exception as exc:
            if log_fn is not None:
                log_fn(f"[sed onnx] failed file={pth} ({exc}); using neutral probs")
            chunks_out.append(neutral_row)
            continue

        chunks_out.append(_sed_align_window_probs_matrix(pm, n_windows=nw, n_classes_expected=nexp, log_fn=log_fn))

    if not chunks_out:
        return np.zeros((0, nexp), dtype=np.float32), paths

    return np.concatenate(chunks_out, axis=0).astype(np.float32, copy=False), paths


# -----------------------------------------------------------------------------
# Train soundscapes meta parquet (BirdCLEF data-process cache row / window layout)
# -----------------------------------------------------------------------------
def unique_filenames_soundscapes_meta_parquet(meta_parquet_path: Union[str, Path]) -> list[str]:
    """
    Unique audio basenames derived from ``soundscapes_meta.parquet`` in table row order.

    The parquet stores one row per 5 s window (with ``window_idx``, ``start_sec``, ``end_sec``);
    this collapses ``filename`` to the first-seen order, which matches ProtoSSM cache / pack construction.
    Callers resolve ``BASE/train_soundscapes/<basename>`` for whole-file mel + SED ONNX (12 windows).
    """

    p = Path(meta_parquet_path)
    df = pd.read_parquet(p, columns=["filename"])
    if "filename" not in df.columns:
        raise ValueError(f"soundscapes_meta parquet missing 'filename' column: {p}")
    series = df["filename"].astype(str).map(lambda x: str(Path(x).name))
    return [str(u) for u in pd.unique(series)]


def pack_soundscape_filenames_to_ogg_paths(
    filenames: Sequence[Union[str, Path]],
    soundscape_parent: Optional[Union[str, Path]],
) -> Optional[list[Path]]:
    """
    Map iterable of filename strings to absolute paths under train/test soundscape roots.

    If soundscape_parent is None, returns None.
    Entries that already exist as files are kept as-is.
    """

    if soundscape_parent is None:
        return None
    parent = Path(soundscape_parent)
    out: list[Path] = []
    for fn in filenames:
        p = Path(str(fn))
        out.append(p if p.is_file() else (parent / p.name))
    return out
