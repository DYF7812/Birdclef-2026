"""
Shared metric/tensor helpers extracted from the train/infer notebook script.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from bc2026_utils import macro_auc_by_train_perch_groups
from model_utils import fast_auc, macro_fast_auc


# ============================================================
# Masked macro-AUC and diagnostics
# ============================================================
def macro_mask_fast_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Macro ROC-AUC on rows where mask > 0.5. Skips classes with no positives or negatives."""
    m = np.asarray(mask, dtype=np.float32).reshape(-1) > 0.5
    if not np.any(m):
        return float("nan")

    y = np.asarray(y_true, dtype=np.float32).reshape(-1, y_true.shape[-1])
    p = np.asarray(y_prob, dtype=np.float32).reshape(-1, y_prob.shape[-1])
    return macro_fast_auc(y[m], p[m])


def macro_auc_masked_packed(
    probs_3d: np.ndarray,
    labels_3d: np.ndarray,
    masks_3d: np.ndarray,
) -> float:
    """Macro ROC-AUC on rows where mask==1 (convenience wrapper for 3D PackedSet data)."""
    return macro_mask_fast_auc(labels_3d, probs_3d, masks_3d)


def format_masked_diag_metrics(
    labels_3d: np.ndarray,
    probs_3d: np.ndarray,
    masks_3d: np.ndarray,
    threshold: float = 0.5,
) -> str:
    """Build a compact diagnostics string for masked predictions."""
    _ = labels_3d, threshold
    p = np.asarray(probs_3d, dtype=np.float32).reshape(-1, probs_3d.shape[-1])
    m = np.asarray(masks_3d, dtype=np.float32).reshape(-1) > 0.5
    if not np.any(m):
        return "mean_prob=nan max_prob=nan"
    p_m = p[m]
    mean_prob = float(np.mean(p_m))
    max_prob = float(np.max(p_m))
    return f"mean_prob={mean_prob:.4f} max_prob={max_prob:.4f}"


def format_grouped_macro_auc_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
) -> str:
    """Format grouped diagnostics in one compact string (A/B mean_prob, C/D macro_auc)."""
    g = macro_auc_by_train_perch_groups(
        y_true,
        y_prob,
        mask,
        train_class_present=train_class_present,
        perch_class_mapped=perch_class_mapped,
    )
    return (
        "group_diag "
        f"A(no_train,no_perch)_mean_prob={float(g['A_mean_prob']):.4f}[n={int(g['A_count'])}] "
        f"B(no_train,perch)_mean_prob={float(g['B_mean_prob']):.4f}[n={int(g['B_count'])}] "
        f"C(train,no_perch)={float(g['C_auc']):.4f}[n={int(g['C_count'])}] "
        f"D(train,perch)={float(g['D_auc']):.4f}[n={int(g['D_count'])}]"
    )


def compute_full_train_class_present(labels: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Compute class-present mask on the full training set (not fold-level)."""
    y = np.asarray(labels, dtype=np.float32)
    m = np.asarray(masks, dtype=np.float32)
    if y.ndim != 3 or m.ndim != 3:
        raise ValueError(f"labels/masks must be 3D, got {y.shape} and {m.shape}")
    return ((y * m).sum(axis=(0, 1)) > 0.0).astype(bool)


def compute_class_auc_vector(
    *,
    y_true_3d: np.ndarray,
    y_prob_3d: np.ndarray,
    masks_3d: np.ndarray,
) -> np.ndarray:
    """Compute per-class ROC-AUC on mask>0 rows; invalid classes remain NaN."""
    y = np.asarray(y_true_3d, dtype=np.float32).reshape(-1, y_true_3d.shape[-1])
    p = np.asarray(y_prob_3d, dtype=np.float32).reshape(-1, y_prob_3d.shape[-1])
    m = np.asarray(masks_3d, dtype=np.float32).reshape(-1) > 0.5
    if not np.any(m):
        return np.full((y.shape[1],), np.nan, dtype=np.float32)

    y_m = y[m]
    p_m = p[m]
    auc_vec = np.full((y.shape[1],), np.nan, dtype=np.float32)
    for c in range(y.shape[1]):
        yc = y_m[:, c]
        if (yc > 0.5).any() and (yc <= 0.5).any():
            auc_vec[c] = float(fast_auc(yc.astype(np.float32), p_m[:, c].astype(np.float32)))
    return auc_vec


def format_oofcv5_auc_scalar_for_csv(x: float | np.floating | None) -> str:
    """Format one AUC scalar for CSV: max 6 decimals, strip trailing zeros; blank if invalid."""
    if x is None:
        return ""
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(xf):
        return ""
    s = f"{xf:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def macro_group_macro_strings_for_csv(
    y_3d: np.ndarray,
    p_3d: np.ndarray,
    masks_3d: np.ndarray,
    *,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
) -> tuple[str, str, str]:
    """Grouped + global macro AUC strings for trailing CSV columns (C / D / all)."""
    g = macro_auc_by_train_perch_groups(
        y_3d,
        p_3d,
        masks_3d,
        train_class_present=train_class_present,
        perch_class_mapped=perch_class_mapped,
    )
    macro_c = format_oofcv5_auc_scalar_for_csv(g.get("C_auc"))
    macro_d = format_oofcv5_auc_scalar_for_csv(g.get("D_auc"))
    macro_all = format_oofcv5_auc_scalar_for_csv(
        macro_mask_fast_auc(
            np.asarray(y_3d, dtype=np.float32),
            np.asarray(p_3d, dtype=np.float32),
            np.asarray(masks_3d, dtype=np.float32),
        )
    )
    return macro_c, macro_d, macro_all


def class_auc_vector_optional_column_blank(
    *,
    y_true_3d: np.ndarray,
    y_prob_3d: np.ndarray,
    masks_3d: np.ndarray,
    blank_columns: np.ndarray | None,
) -> np.ndarray:
    """Per-class masked AUC vector; columns marked False in blank_columns are forced to NaN (CSV blank)."""
    v = compute_class_auc_vector(y_true_3d=y_true_3d, y_prob_3d=y_prob_3d, masks_3d=masks_3d)
    if blank_columns is None:
        return v
    bc = np.asarray(blank_columns, dtype=bool).reshape(-1)
    out = np.asarray(v, dtype=np.float32).copy()
    out[~bc] = np.nan
    return out


# ============================================================
# OOF CV5 output helpers
# ============================================================
def oofcv5_taxonomy_family_cells(primary_labels: list[str], taxonomy_df: pd.DataFrame | None) -> list[str]:
    """
    One display string per class for the ``family`` CSV row: prefer ``taxonomy.csv`` column
    ``family``, else ``order``, else ``class_name`` (same preference as ``build_taxonomy_groups``).
    """
    n = len(primary_labels)
    if taxonomy_df is None or taxonomy_df.empty or "primary_label" not in taxonomy_df.columns:
        return [""] * n
    ddf = taxonomy_df.drop_duplicates(subset=["primary_label"], keep="last")
    for col in ("family", "order", "class_name"):
        if col not in ddf.columns:
            continue
        m: dict[str, str] = {}
        for _, row in ddf.iterrows():
            pk = str(row["primary_label"]).strip()
            v = row[col]
            if pd.isna(v):
                continue
            m[pk] = str(v).strip()
        return [m.get(str(lab).strip(), "") for lab in primary_labels]
    return [""] * n


def oofcv5_train_short_audio_file_counts(primary_labels: list[str], base_dir: Path) -> list[int]:
    """
    Per-class count of distinct ``filename`` values in ``train.csv``.
    """
    n = len(primary_labels)
    train_csv = base_dir / "train.csv"
    per: dict[str, set[str]] = {str(lab): set() for lab in primary_labels}
    lbl_set = set(per.keys())
    if not train_csv.is_file():
        return [0] * n
    tr = pd.read_csv(
        train_csv,
        usecols=["primary_label", "filename"],
        dtype={"primary_label": "string", "filename": "string"},
    )
    if "primary_label" not in tr.columns or "filename" not in tr.columns:
        return [0] * n
    for _, row in tr.iterrows():
        pl = str(row["primary_label"]).strip()
        if pl not in lbl_set:
            continue
        fn = str(row["filename"]).strip()
        if not fn:
            continue
        per[pl].add(fn)
    return [len(per[str(lab)]) for lab in primary_labels]


def write_oofcv5_oof_labels_auc_wide_csv(
    out_path: Path,
    *,
    primary_labels: list[str],
    labels_3d: np.ndarray,
    masks_3d: np.ndarray,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    group_letters: list[str] | None = None,
    effective_pos: np.ndarray | None = None,
    auc_prob_rows: list[tuple[str, np.ndarray | None, str]],
    taxonomy_df: pd.DataFrame | None = None,
    short_audio_base_dir: Path | None = None,
    class_meta_catalog: object | None = None,
) -> None:
    """
    Write wide OOF per-class AUC summary (mirrors offline labels_auc intent, without stacking diag columns).

    Leading rows: ``group``, ``family`` (taxonomy), ``effective_pos``, ``train_files`` (short-audio presence),
    then one row per ``auc_prob_rows`` entry.

    When ``class_meta_catalog`` is set (``train_data_prep.ClassMetaCatalog``), rows 2-5 are filled from
    frozen 66-ss metadata instead of recomputing taxonomy / train.csv / window counts.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_classes = int(len(primary_labels))
    header = [""] + list(primary_labels) + ["macro_auc_c", "macro_auc_d", "macro_auc"]
    lines: list[list[str]] = [header]

    if class_meta_catalog is not None:
        lines.append(["group"] + class_meta_catalog.oofcv5_group_cells() + ["", "", ""])
        lines.append(["family"] + class_meta_catalog.oofcv5_family_cells() + ["", "", ""])
        lines.append(["effective_pos"] + class_meta_catalog.oofcv5_effective_pos_cells() + ["", "", ""])
        lines.append(["train_files"] + class_meta_catalog.oofcv5_train_files_cells() + ["", "", ""])
    else:
        grp_cells = list(group_letters) if group_letters is not None else [""] * n_classes
        lines.append(["group"] + grp_cells + ["", "", ""])
        lines.append(["family"] + oofcv5_taxonomy_family_cells(primary_labels, taxonomy_df) + ["", "", ""])
        if effective_pos is not None:
            eff = np.asarray(effective_pos).reshape(-1)
            eff_cells = [str(int(eff[j])) if j < eff.size else "" for j in range(n_classes)]
        else:
            eff_cells = [""] * n_classes
        lines.append(["effective_pos"] + eff_cells + ["", "", ""])
        train_counts = (
            oofcv5_train_short_audio_file_counts(primary_labels, short_audio_base_dir)
            if short_audio_base_dir is not None
            else [0] * n_classes
        )
        lines.append(["train_files"] + [str(int(x)) for x in train_counts] + ["", "", ""])

    y3 = np.asarray(labels_3d, dtype=np.float32)
    m3 = np.asarray(masks_3d, dtype=np.float32)
    for row_name, p3_maybe, mode in auc_prob_rows:
        if mode == "blank" or p3_maybe is None:
            lines.append([row_name] + [""] * n_classes + ["", "", ""])
            continue
        p3 = np.asarray(p3_maybe, dtype=np.float32)
        auc_vec = class_auc_vector_optional_column_blank(
            y_true_3d=y3,
            y_prob_3d=p3,
            masks_3d=m3,
            blank_columns=None,
        )
        cells = [format_oofcv5_auc_scalar_for_csv(float(auc_vec[j])) for j in range(n_classes)]
        macro_c, macro_d, macro_all = macro_group_macro_strings_for_csv(
            y3,
            p3,
            m3,
            train_class_present=train_class_present,
            perch_class_mapped=perch_class_mapped,
        )
        lines.append([row_name] + cells + [macro_c, macro_d, macro_all])

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerows(lines)
