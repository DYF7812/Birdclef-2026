from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from base_config import BaseCFG


def _flat_probe_folds_combined_multilabel_stratified(
    y_multi: np.ndarray,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    """
    Fold ids 0..n_splits-1 for flat probe rows using scikit-multilearn iterative stratification
    (combined_kfold path: balances label marginals across folds for multi-label y).
    """
    try:
        from skmultilearn.model_selection import IterativeStratification
    except ImportError as exc:
        raise ImportError(
            "oof_fold_mode='combined_kfold' requires scikit-multilearn "
            "(pip install scikit-multilearn)."
        ) from exc

    y_multi = np.asarray(y_multi)
    if y_multi.ndim != 2:
        raise ValueError(f"multilabel y must be 2D (n_samples, n_labels); got {y_multi.shape}")
    n_rows = int(y_multi.shape[0])
    n_splits = int(n_splits)
    # IterativeStratification expects a binary indicator matrix.
    y_bin = (y_multi > 0.5).astype(np.int8)
    folds = np.zeros(n_rows, dtype=int)
    X_dummy = np.zeros((n_rows, 1), dtype=np.float32)
    # Current scikit-multilearn IterativeStratification does not support random_state when shuffle=False.
    isf = IterativeStratification(n_splits=n_splits, order=1)
    for fold_i, (_, val_idx) in enumerate(isf.split(X_dummy, y_bin)):
        folds[val_idx] = fold_i
    return folds


# Pantanal recorder deployment bounding box from data/recording_location.txt.
_PANTANAL_LAT_MIN = -21.6
_PANTANAL_LAT_MAX = -16.5
_PANTANAL_LON_MIN = -57.6
_PANTANAL_LON_MAX = -55.9


def _parse_secondary_labels_has_values(raw: object) -> bool:
    """Return True when secondary_labels contains at least one non-empty token."""
    if raw is None:
        return False
    s = str(raw).strip()
    if s == "" or s.lower() == "nan" or s == "[]":
        return False
    t = s
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1].strip()
    if t == "":
        return False
    t = t.replace('"', "").replace("'", "")
    items = [x.strip() for x in t.split(",")]
    return any(x != "" for x in items)


def _distance_to_pantanal_bbox(lat: float, lon: float) -> float:
    """Euclidean distance in degree space to the Pantanal bbox (0 if inside)."""
    if np.isnan(lat) or np.isnan(lon):
        return float("inf")
    d_lat = 0.0
    if lat < _PANTANAL_LAT_MIN:
        d_lat = _PANTANAL_LAT_MIN - lat
    elif lat > _PANTANAL_LAT_MAX:
        d_lat = lat - _PANTANAL_LAT_MAX
    d_lon = 0.0
    if lon < _PANTANAL_LON_MIN:
        d_lon = _PANTANAL_LON_MIN - lon
    elif lon > _PANTANAL_LON_MAX:
        d_lon = lon - _PANTANAL_LON_MAX
    return float(np.hypot(d_lat, d_lon))


def _geo_distances_for_focus_rows(meta: pd.DataFrame, row_indices: list[int] | np.ndarray) -> np.ndarray:
    """Per-row Pantanal bbox distance for focus audio rows indexed into train.csv metadata."""
    n_rows = len(row_indices)
    out = np.zeros((n_rows, 1), dtype=np.float32)
    for j, ridx in enumerate(row_indices):
        row = meta.iloc[int(ridx)]
        lat_v = pd.to_numeric(row["latitude"], errors="coerce")
        lon_v = pd.to_numeric(row["longitude"], errors="coerce")
        out[j, 0] = np.float32(_distance_to_pantanal_bbox(float(lat_v), float(lon_v)))
    return out


def flat_probe_non_emb_dims(
    cfg: BaseCFG,
    n_classes: int,
    use_perch_logits: bool,
    perch_class_mapped: np.ndarray | None,
    n_families: int,
    *,
    n_fam_cols: int | None = None,
) -> int:
    """Trailing flat-probe columns after embeddings: Perch + family_te + meta (+ optional geo)."""
    n_pl = cab_joint_n_perch_columns(int(n_classes), bool(use_perch_logits), perch_class_mapped, cfg=cfg)
    if n_fam_cols is not None:
        n_fam = int(n_fam_cols)
    else:
        n_fam = int(n_families) if bool(cfg.cab.use_perch_family_te) else 0
    n_meta = 5
    n_geo = 1 if cfg.cab.use_geo_distance_feature else 0
    return int(n_pl + n_fam + n_meta + n_geo)


def _focus_keep_indices_by_class_cap(
    *,
    cfg: BaseCFG,
    fc_meta: pd.DataFrame,
    fc_valid_idx: list[int],
    fc_y_list: list[int],
    ss_y: np.ndarray,
    is_trainable_ss: np.ndarray,
    n_classes: int,
    log_fn: Callable[..., None] | None = None,
) -> np.ndarray:
    """Pick focus rows under per-class cap with priority: no secondary_labels, then geo distance."""
    cap = int(cfg.cab.max_samples_per_class)
    n_focus = len(fc_valid_idx)
    if cap <= 0 or n_focus == 0:
        return np.arange(n_focus, dtype=np.int64)

    ss_pos = np.asarray(ss_y, dtype=np.float32) > 0.0
    ss_mask = np.asarray(is_trainable_ss, dtype=bool).reshape(-1)
    if ss_pos.shape[0] != ss_mask.shape[0]:
        ss_counts = np.zeros(n_classes, dtype=np.int64)
    else:
        ss_counts = ss_pos[ss_mask].sum(axis=0).astype(np.int64, copy=False)
        if int(ss_counts.shape[0]) != int(n_classes):
            ss_counts = np.zeros(n_classes, dtype=np.int64)

    sec_col = "secondary_labels" if "secondary_labels" in fc_meta.columns else None

    sec_empty = np.zeros(n_focus, dtype=bool)
    dist = np.full(n_focus, float("inf"), dtype=np.float32)
    for j, ridx in enumerate(fc_valid_idx):
        row = fc_meta.iloc[ridx]
        if sec_col is not None:
            sec_empty[j] = not _parse_secondary_labels_has_values(row[sec_col])
        else:
            sec_empty[j] = True
        lat_v = pd.to_numeric(row["latitude"], errors="coerce")
        lon_v = pd.to_numeric(row["longitude"], errors="coerce")
        dist[j] = _distance_to_pantanal_bbox(float(lat_v), float(lon_v))

    keep = np.zeros(n_focus, dtype=bool)
    class_to_focus_rows: list[list[int]] = [[] for _ in range(n_classes)]
    for j, cls_idx in enumerate(fc_y_list):
        if 0 <= int(cls_idx) < n_classes:
            class_to_focus_rows[int(cls_idx)].append(j)

    dropped_total = 0
    for c in range(n_classes):
        rows = class_to_focus_rows[c]
        if not rows:
            continue
        room = cap - int(ss_counts[c])
        if room <= 0:
            dropped_total += len(rows)
            continue
        if room >= len(rows):
            keep[np.asarray(rows, dtype=np.int64)] = True
            continue
        # Priority 1: no secondary_labels; Priority 2: closer to Pantanal bbox; Priority 3: stable row index.
        rows_sorted = sorted(rows, key=lambda idx: (not bool(sec_empty[idx]), float(dist[idx]), int(idx)))
        keep[np.asarray(rows_sorted[:room], dtype=np.int64)] = True
        dropped_total += len(rows) - room

    keep_idx = np.where(keep)[0]
    if log_fn is not None:
        log_fn(
            f"[probe focus cap] cap_per_class={cap}, selected={len(keep_idx)}/{n_focus}, "
            f"dropped={dropped_total}, bbox=lat[{_PANTANAL_LAT_MIN},{_PANTANAL_LAT_MAX}] "
            f"lon[{_PANTANAL_LON_MIN},{_PANTANAL_LON_MAX}]"
        )
    return keep_idx.astype(np.int64, copy=False)


def _source_file_id_from_filename(fn: str) -> str | None:
    """Extract source_file_id like 'Train_0006' from BC2026 filename."""
    m = re.match(r"^BC2026_(Train|Aug|Test)_(\d{4})_", str(fn))
    if not m:
        return None
    return f"{m.group(1)}_{m.group(2)}"


def id_site_from_soundscape_filename(fn: str) -> str:
    """
    Extract recorder_site id from a BC2026 soundscape ogg name.

    Example: ``BC2026_Train_0039_S22_20211231_201500.ogg`` -> ``0039_S22``.
    """
    m = re.match(r"^BC2026_(?:Train|Aug|Test)_(\d{4})_([^_]+)_\d{8}_\d{6}", str(fn).strip())
    if not m:
        return ""
    return f"{m.group(1)}_{m.group(2)}"


def apply_manual_slice_overrides(
    meta_df: pd.DataFrame,
    labels: np.ndarray,
    masks: np.ndarray,
    primary_labels: list[str],
    overrides: dict[str, dict[int, str]],
    update_y: bool,
    *,
    diagnostic: bool = False,
    max_examples: int = 30,
    log_fn: Callable[..., None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply in-memory label/mask overrides by source_file_id + window_idx."""
    if not overrides:
        if log_fn is not None:
            log_fn("[slice_override] overrides empty; keep cache Y/M unchanged.")
        return labels, masks

    y = labels.astype(np.float32, copy=True)
    m = masks.astype(np.float32, copy=True)
    label_to_idx = {str(lb): i for i, lb in enumerate(primary_labels)}
    applied = 0
    skipped_strong = 0
    positive_rows = 0
    examples: list[str] = []

    for i, row in enumerate(meta_df.itertuples(index=False)):
        source_file_id = _source_file_id_from_filename(str(getattr(row, "filename", "")))
        if source_file_id is None:
            continue
        per_file = overrides.get(source_file_id)
        if not per_file:
            continue
        wi = int(getattr(row, "window_idx", int(getattr(row, "start_sec", 0)) // 5))
        new_label = per_file.get(wi)
        if new_label is None:
            continue
        if float(m[i, 0]) > 0.5:
            skipped_strong += 1
            continue

        token_raw = str(new_label).strip()
        token_l = token_raw.lower()
        if update_y:
            y[i, :] = 0.0
        if token_l == "unknown":
            m[i, 0] = 0.0
        else:
            m[i, 0] = 1.0
            if update_y and token_l not in {"nocall", "noise"}:
                has_pos = False
                for tok in token_raw.split(";"):
                    t = tok.strip()
                    if not t:
                        continue
                    j = label_to_idx.get(t)
                    if j is not None:
                        y[i, j] = 1.0
                        has_pos = True
                if has_pos:
                    positive_rows += 1
        applied += 1
        if diagnostic and len(examples) < int(max_examples):
            examples.append(
                f"[slice_override][diagnostic] source_file_id={source_file_id}, "
                f"window_idx={wi}, label={token_raw}"
            )

    if log_fn is not None:
        log_fn(
            f"[slice_override] applied_rows={applied}, skipped_strong_rows={skipped_strong}, "
            f"positive_rows={positive_rows}, update_y={bool(update_y)}, "
            f"active_files={sorted(overrides.keys())}, "
            f"mask_positive={(m.reshape(-1) > 0.5).sum()}"
        )
        if diagnostic:
            for line in examples:
                log_fn(line)
            if applied > len(examples):
                log_fn(f"[slice_override][diagnostic] ... {applied - len(examples)} more rows not shown.")
    return y, m


ABCD_CLASS_GROUPS: tuple[str, ...] = ("A", "B", "C", "D")


def _class_has_positive_in_ss_base(labels: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """True per class if any 66-file train_soundscapes window has a masked positive label."""
    y = np.asarray(labels, dtype=np.float32)
    m = np.asarray(masks, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError(f"labels must be 2D flat, got {y.shape}")
    if m.ndim == 1:
        m = m.reshape(-1, 1)
    elif m.ndim != 2:
        raise ValueError(f"masks must be 1D or 2D flat, got {m.shape}")
    if m.shape[0] != y.shape[0]:
        raise ValueError(f"labels/masks row mismatch: {y.shape[0]} vs {m.shape[0]}")
    # Soundscape cache uses one annotation-active flag per window (n_rows, 1).
    if m.shape[1] == 1 and y.shape[1] > 1:
        m = np.broadcast_to(m, y.shape)
    elif m.shape != y.shape:
        raise ValueError(f"labels/masks shape mismatch: {y.shape} vs {m.shape}")
    return ((y * m).sum(axis=0) > 0.0).astype(bool)


def freeze_class_group_from_ss_base(
    labels: np.ndarray,
    masks: np.ndarray,
    perch_class_mapped: np.ndarray,
) -> np.ndarray:
    """
    Assign each competition class to A/B/C/D from 66 train_soundscapes + Perch mapping.

    A: no ss label, not Perch-mapped | B: no ss label, Perch-mapped
    C: has ss label, not Perch-mapped | D: has ss label, Perch-mapped

    Freeze once after base cache load; later AUG / pseudo / focus must not change this.
    Returns shape (n_classes,) with values in {"A", "B", "C", "D"}.
    """
    in_ss_train = _class_has_positive_in_ss_base(labels, masks)
    mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    if in_ss_train.shape[0] != mapped.shape[0]:
        raise ValueError(
            f"class count mismatch: ss_train={in_ss_train.shape[0]} vs perch_mapped={mapped.shape[0]}"
        )
    group_code = in_ss_train.astype(np.int8) * 2 + mapped.astype(np.int8)
    return np.asarray(ABCD_CLASS_GROUPS, dtype=object)[group_code]


def class_group_has_ss_train_label(class_group: np.ndarray) -> np.ndarray:
    """True for groups C/D (class has a positive label in 66 ss train windows)."""
    return np.isin(np.asarray(class_group).reshape(-1), ("C", "D"))


def _ss_positive_window_and_file_counts(
    meta_df: pd.DataFrame,
    labels: np.ndarray,
    masks: np.ndarray,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-class positive window count, distinct ss filename count, and single-file id_site.

    A positive window is mask-active with label > 0.5 for that class (same basis as
    ``effective_pos`` in ``oofcv5_labels_auc.csv`` on the canonical train_soundscapes pack).

    When a class has exactly one ss file with positives, ``id_site`` is
    ``{recorder}_{site}`` parsed from that ogg name (else empty string).
    """
    if "filename" not in meta_df.columns:
        raise ValueError("meta_df must contain filename for ss file counts")
    y = np.asarray(labels, dtype=np.float32)
    m = np.asarray(masks, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError(f"labels must be 2D, got {y.shape}")
    if m.ndim == 1:
        m = m.reshape(-1, 1)
    if m.shape[0] != y.shape[0]:
        raise ValueError(f"labels/masks row mismatch: {y.shape[0]} vs {m.shape[0]}")
    if m.shape[1] == 1 and y.shape[1] > 1:
        m = np.broadcast_to(m, y.shape)
    elif m.shape != y.shape:
        raise ValueError(f"labels/masks shape mismatch: {y.shape} vs {m.shape}")
    n_rows = int(y.shape[0])
    if int(meta_df.shape[0]) != n_rows:
        raise ValueError(f"meta rows {meta_df.shape[0]} != label rows {n_rows}")

    window_counts = np.zeros((n_classes,), dtype=np.int64)
    file_sets: list[set[str]] = [set() for _ in range(n_classes)]
    id_site_single = np.array([""] * n_classes, dtype=object)
    filenames = meta_df["filename"].astype(str).to_numpy()
    row_mask_on = (m.reshape(n_rows, -1)[:, 0] > 0.5) if m.shape[1] == 1 else (m > 0.5).any(axis=1)
    for i in range(n_rows):
        if not bool(row_mask_on[i]):
            continue
        fn = filenames[i]
        yi = y[i]
        for c in range(n_classes):
            if yi[c] <= 0.5:
                continue
            window_counts[c] += 1
            if fn:
                file_sets[c].add(fn)
    file_counts = np.array([len(file_sets[c]) for c in range(n_classes)], dtype=np.int64)
    for c in range(n_classes):
        if int(file_counts[c]) != 1:
            continue
        only_fn = next(iter(file_sets[c]))
        id_site_single[c] = id_site_from_soundscape_filename(only_fn)
    return window_counts, file_counts, id_site_single


@dataclass
class ClassMetaCatalog:
    """
    Frozen per-class metadata (234 classes) for diagnostics and stack config review.

    Aligns with ``oofcv5_labels_auc.csv`` meta rows: group, family, effective_pos, train_files.
    ``ss_positive_windows`` is exported as CSV row ``effective_pos``.
    """

    primary_labels: tuple[str, ...]
    class_group: np.ndarray
    family: np.ndarray
    ss_positive_windows: np.ndarray
    ss_positive_files: np.ndarray
    id_site: np.ndarray
    train_files: np.ndarray

    @property
    def n_classes(self) -> int:
        return int(len(self.primary_labels))

    def oofcv5_group_cells(self) -> list[str]:
        return [str(self.class_group[j]) for j in range(self.n_classes)]

    def oofcv5_family_cells(self) -> list[str]:
        return [str(self.family[j]) for j in range(self.n_classes)]

    def oofcv5_effective_pos_cells(self) -> list[str]:
        return [str(int(self.ss_positive_windows[j])) for j in range(self.n_classes)]

    def oofcv5_train_files_cells(self) -> list[str]:
        return [str(int(self.train_files[j])) for j in range(self.n_classes)]

    def to_long_dataframe(self) -> pd.DataFrame:
        """One row per class (offline review / future w_sed_class automation)."""
        return pd.DataFrame(
            {
                "class_idx": np.arange(self.n_classes, dtype=np.int32),
                "primary_label": list(self.primary_labels),
                "group": self.oofcv5_group_cells(),
                "family": self.oofcv5_family_cells(),
                "ss_positive_windows": self.ss_positive_windows.astype(np.int64),
                "ss_positive_files": self.ss_positive_files.astype(np.int64),
                "id_site": [str(self.id_site[j]) for j in range(self.n_classes)],
                "train_files": self.train_files.astype(np.int64),
            }
        )

    def write_csv(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.to_long_dataframe().to_csv(out_path, index=False)

    def select_primary_labels(
        self,
        *,
        group: str | tuple[str, ...] | None = None,
        families: tuple[str, ...] | None = None,
        train_files_lt: int | None = None,
        train_files_le: int | None = None,
        train_files_gt: int | None = None,
        ss_positive_windows_lt: int | None = None,
        ss_positive_files_lt: int | None = None,
        ss_positive_files_gt: int | None = None,
        ss_fc_samples_gt: int | None = None,
    ) -> list[str]:
        """Select labels by AND-combining filters on this frozen catalog.

        ``ss_fc_samples_gt``: keep classes with
        ``ss_positive_windows + train_files > ss_fc_samples_gt`` (ss + focus-clip counts).
        """
        out: list[str] = []
        if group is None:
            group_set: set[str] | None = None
        elif isinstance(group, str):
            group_set = {str(group).strip()}
        else:
            group_set = {str(g).strip() for g in group if str(g).strip()}
        fam_set = {str(x) for x in families} if families is not None else None
        for i, lab in enumerate(self.primary_labels):
            if group_set is not None and str(self.class_group[i]) not in group_set:
                continue
            if fam_set is not None and str(self.family[i]) not in fam_set:
                continue
            tf = int(self.train_files[i])
            if train_files_lt is not None and tf >= int(train_files_lt):
                continue
            if train_files_le is not None and tf > int(train_files_le):
                continue
            if train_files_gt is not None and tf <= int(train_files_gt):
                continue
            sw = int(self.ss_positive_windows[i])
            if ss_positive_windows_lt is not None and sw >= int(ss_positive_windows_lt):
                continue
            sf = int(self.ss_positive_files[i])
            if ss_positive_files_lt is not None and sf >= int(ss_positive_files_lt):
                continue
            if ss_positive_files_gt is not None and sf <= int(ss_positive_files_gt):
                continue
            if ss_fc_samples_gt is not None and (sw + tf) <= int(ss_fc_samples_gt):
                continue
            out.append(str(lab))
        return out


def perch_class_mapped_from_mapping(perch_mapping: dict) -> np.ndarray:
    """True per class where competition label maps to Perch labels.csv."""
    no_label_index = int(perch_mapping["no_label_index"])
    bc_indices = np.asarray(perch_mapping["bc_indices"], dtype=np.int32)
    return (bc_indices != no_label_index).astype(bool)


def init_class_meta_catalog_at_startup(
    *,
    base_dir: Path,
    data_cache_dir: Path,
    sample_submission_csv: Path,
    taxonomy_csv: Path,
    perch_model_dir: Path,
    revised_slice_overrides: dict[str, dict[int, str]],
    revised_slice_update_y: bool,
    log_fn: Callable[..., None] | None = None,
) -> tuple[ClassMetaCatalog, np.ndarray]:
    """
    Load 66 train_soundscapes cache and freeze ``ClassMetaCatalog`` once at import.

    Intended to run before ``class CFG`` so stack config can reference the catalog.
    """
    from bc2026_utils import build_perch_competition_mapping
    from fold_data_prep import load_perch_cache, resolve_cache_file

    sample_sub = pd.read_csv(sample_submission_csv)
    primary_labels = sample_sub.columns[1:].tolist()
    taxonomy_df = pd.read_csv(taxonomy_csv)
    perch_mapping = build_perch_competition_mapping(perch_model_dir, taxonomy_df, primary_labels)
    perch_class_mapped = perch_class_mapped_from_mapping(perch_mapping)

    tr_meta_path = resolve_cache_file([data_cache_dir / "soundscapes_meta.parquet"], "train meta parquet")
    tr_npz_path = resolve_cache_file([data_cache_dir / "soundscapes_perch_cache.npz"], "train perch cache npz")
    tr_meta, _tr_emb, _tr_logits, tr_labels, tr_masks = load_perch_cache(tr_meta_path, tr_npz_path)
    tr_labels, tr_masks = apply_manual_slice_overrides(
        tr_meta,
        tr_labels,
        tr_masks,
        primary_labels,
        revised_slice_overrides,
        update_y=bool(revised_slice_update_y),
        diagnostic=False,
        log_fn=log_fn,
    )
    class_group = freeze_class_group_from_ss_base(tr_labels, tr_masks, perch_class_mapped)
    catalog = build_class_meta_catalog(
        primary_labels=primary_labels,
        tr_meta=tr_meta,
        tr_labels=tr_labels,
        tr_masks=tr_masks,
        class_group=class_group,
        taxonomy_df=taxonomy_df,
        train_csv_path=base_dir / "train.csv",
    )
    if log_fn is not None:
        log_fn(
            "[ss_base] frozen CLASS_META_CATALOG at import (66 train_soundscapes): "
            + ", ".join(
                f"{g}={int((catalog.class_group == g).sum())}"
                for g in ("A", "B", "C", "D")
            )
        )
    return catalog, perch_class_mapped


def build_class_meta_catalog(
    *,
    primary_labels: list[str],
    tr_meta: pd.DataFrame,
    tr_labels: np.ndarray,
    tr_masks: np.ndarray,
    class_group: np.ndarray,
    taxonomy_df: pd.DataFrame | None,
    train_csv_path: Path,
) -> ClassMetaCatalog:
    """
    Build frozen class metadata from 66 train_soundscapes cache + taxonomy + train.csv.

    Call once after ``freeze_class_group_from_ss_base``; reuse for OOF CSV meta rows.
    """
    from metrics_utils import oofcv5_taxonomy_family_cells, oofcv5_train_short_audio_file_counts

    n_classes = int(len(primary_labels))
    group_g = np.asarray(class_group).reshape(-1)
    if int(group_g.shape[0]) != n_classes:
        raise ValueError(f"class_group length {group_g.shape[0]} != n_classes {n_classes}")

    ss_windows, ss_files, ss_id_site = _ss_positive_window_and_file_counts(
        tr_meta, tr_labels, tr_masks, n_classes
    )
    family_cells = oofcv5_taxonomy_family_cells(primary_labels, taxonomy_df)
    base_dir = train_csv_path.parent if train_csv_path.name == "train.csv" else train_csv_path
    train_file_counts = oofcv5_train_short_audio_file_counts(primary_labels, base_dir)

    return ClassMetaCatalog(
        primary_labels=tuple(str(lab) for lab in primary_labels),
        class_group=group_g.astype(object),
        family=np.asarray(family_cells, dtype=object),
        ss_positive_windows=ss_windows.astype(np.int64),
        ss_positive_files=ss_files.astype(np.int64),
        id_site=np.asarray(ss_id_site, dtype=object),
        train_files=np.asarray(train_file_counts, dtype=np.int64),
    )


def _hms_to_seconds(hms: object) -> int:
    """Convert HH:MM:SS string (or numeric-like) to integer seconds."""
    s = str(hms)
    try:
        parts = s.split(":")
        if len(parts) == 3:
            hh, mm, ss = [int(x) for x in parts]
            return hh * 3600 + mm * 60 + ss
        return int(float(s))
    except Exception:
        return 0


def build_aug_labels_masks_from_csv(
    labels_csv_path: Path,
    meta_df: pd.DataFrame,
    primary_labels: list[str],
    target_classes: set[str] | None = None,
    target_mask_scale: float = 1.0,
    non_target_mask_scale: float = 1.0,
    all_mask_scale: float = 1.0,
    *,
    log_fn: Callable[..., None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build augmented one-hot labels and masks aligned to meta row order."""
    labels_csv = pd.read_csv(labels_csv_path)
    label_to_idx = {str(lb): i for i, lb in enumerate(primary_labels)}
    n_rows = len(meta_df)
    n_classes = len(primary_labels)
    out_y = np.zeros((n_rows, n_classes), dtype=np.float32)
    out_m = np.zeros((n_rows, 1), dtype=np.float32)

    csv_map: dict[str, tuple[list[int], float, bool]] = {}
    target_classes = target_classes or set()
    for _, row in labels_csv.iterrows():
        filename = str(row.get("filename", ""))
        stem = Path(filename).stem
        end_sec = _hms_to_seconds(row.get("end", 0))
        row_id = f"{stem}_{end_sec}"
        primary_str = str(row.get("primary_label", ""))
        cls_idx: list[int] = []
        has_target = False
        if primary_str and primary_str.lower() != "nocall":
            for tok in primary_str.split(";"):
                t = tok.strip()
                if not t:
                    continue
                if t in target_classes:
                    has_target = True
                ci = label_to_idx.get(t, None)
                if ci is not None:
                    cls_idx.append(int(ci))
        m = float(row.get("aug_mask", 1.0))
        csv_map[row_id] = (cls_idx, m, has_target)

    fallback_rows = 0
    scaled_target_rows = 0
    scaled_non_target_rows = 0
    for i, rid in enumerate(meta_df["row_id"].astype(str).tolist()):
        cls_idx, m, has_target = csv_map.get(rid, ([], 0.0, False))
        if rid not in csv_map:
            fallback_rows += 1
        if cls_idx:
            out_y[i, cls_idx] = 1.0
        if m > 0.0:
            if has_target:
                m *= float(target_mask_scale)
                scaled_target_rows += 1
            else:
                m *= float(non_target_mask_scale)
                scaled_non_target_rows += 1
            m *= float(all_mask_scale)
            if m < 0.0:
                m = 0.0
        out_m[i, 0] = np.float32(m)

    if log_fn is not None:
        log_fn(
            f"[aug] labels from csv aligned: rows={n_rows}, csv_rows={len(labels_csv)}, missing_row_id={fallback_rows}, "
            f"mask_positive={(out_m.reshape(-1) > 0.5).sum()}, "
            f"scaled_target_rows={scaled_target_rows}, scaled_non_target_rows={scaled_non_target_rows}, "
            f"scales(target/non_target/all)=({float(target_mask_scale):.3f}/{float(non_target_mask_scale):.3f}/{float(all_mask_scale):.3f})"
        )
    return out_y, out_m


def normalize_aug_target_classes(raw_classes: tuple[str, ...] | list[str]) -> set[str]:
    """Normalize CFG class list into a non-empty token set."""
    out: set[str] = set()
    for x in raw_classes:
        t = str(x).strip()
        if t:
            out.add(t)
    return out


def _count_base_soundscape_files_per_class(labels_csv_path: Path) -> dict[str, int]:
    """Count unique original train_soundscapes filenames for each label token."""
    labels_df = pd.read_csv(labels_csv_path)
    if "filename" not in labels_df.columns or "primary_label" not in labels_df.columns:
        raise ValueError(
            f"Invalid labels CSV columns at {labels_csv_path}; expected filename and primary_label."
        )
    out: dict[str, set[str]] = {}
    for _, row in labels_df.iterrows():
        fn = str(row.get("filename", "")).strip()
        pl = str(row.get("primary_label", "")).strip()
        if not fn or not pl or pl.lower() == "nocall":
            continue
        for tok in pl.split(";"):
            t = tok.strip()
            if not t:
                continue
            out.setdefault(t, set()).add(fn)
    return {k: len(v) for k, v in out.items()}


def filter_aug_rows_by_source_trace(
    aug_meta: pd.DataFrame,
    aug_emb: np.ndarray,
    aug_logits: np.ndarray,
    target_classes: set[str],
    source_trace_csv_path: Path,
    *,
    base_labels_csv_path: Path | None = None,
    limit_enabled: bool = False,
    max_total_files_per_class: int = 0,
    extra_row_arrays: tuple[np.ndarray, ...] | None = None,
    log_fn: Callable[..., None] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, tuple[np.ndarray, ...] | None]:
    """Filter augmented rows by source-trace rare_class and return aligned arrays."""
    trace_df = pd.read_csv(source_trace_csv_path)
    if "filename" not in trace_df.columns or "rare_class" not in trace_df.columns:
        raise ValueError(
            f"Invalid source trace CSV columns at {source_trace_csv_path}; "
            f"expected filename and rare_class."
        )

    trace_df = trace_df.copy()
    trace_df["filename"] = trace_df["filename"].astype(str)
    trace_df["rare_class"] = trace_df["rare_class"].astype(str).str.strip()
    target_trace = trace_df.loc[trace_df["rare_class"].isin(target_classes), ["filename", "rare_class"]].copy()
    keep_files: set[str] = set()
    if limit_enabled and int(max_total_files_per_class) > 0:
        if base_labels_csv_path is None:
            raise ValueError("AUG target limit requires base_labels_csv_path.")
        base_counts = _count_base_soundscape_files_per_class(base_labels_csv_path)
        class_to_aug_files = (
            target_trace.groupby("rare_class")["filename"]
            .apply(lambda s: sorted(set(s.astype(str).tolist())))
            .to_dict()
        )
        cap = int(max_total_files_per_class)
        limit_log_parts: list[str] = []
        for cls in sorted(target_classes):
            files = class_to_aug_files.get(cls, [])
            base_n = int(base_counts.get(cls, 0))
            allow = max(0, cap - base_n)
            selected = files[:allow] if allow > 0 else []
            keep_files.update(selected)
            limit_log_parts.append(
                f"{cls}:base={base_n},cand={len(files)},allow={allow},sel={len(selected)}"
            )
        if log_fn is not None:
            log_fn(f"[aug] target file cap enabled: cap={cap}, class_stats=" + "; ".join(limit_log_parts))
    else:
        keep_files = set(target_trace["filename"].astype(str).tolist())

    if not keep_files:
        raise ValueError(
            f"AUG target filter enabled but no filenames matched target classes={sorted(target_classes)} "
            f"in {source_trace_csv_path}"
        )

    keep_mask = aug_meta["filename"].astype(str).isin(keep_files).to_numpy()
    n_keep = int(keep_mask.sum())
    if n_keep <= 0:
        raise ValueError(
            f"AUG target filter removed all rows: matched_files={len(keep_files)}, aug_meta_rows={len(aug_meta)}"
        )

    aug_meta_f = aug_meta.loc[keep_mask].reset_index(drop=True)
    aug_emb_f = aug_emb[keep_mask]
    aug_logits_f = aug_logits[keep_mask]
    extras_f: tuple[np.ndarray, ...] | None = None
    if extra_row_arrays:
        extras_f = tuple(np.asarray(a)[keep_mask] for a in extra_row_arrays)
    if log_fn is not None:
        log_fn(
            f"[aug] target filter: classes={len(target_classes)}, matched_files={len(keep_files)}, "
            f"rows={n_keep}/{len(aug_meta)}"
        )
    return aug_meta_f, aug_emb_f, aug_logits_f, extras_f


def _pack_flat_numpy_like_soundscapes(meta: pd.DataFrame, flat: np.ndarray, *, n_windows: int = 12) -> np.ndarray:
    """Apply row permutation / 12-window file filter and reshape to (n_files, 12, K)."""
    flat_np = np.asarray(flat, dtype=np.float32)
    if flat_np.ndim != 2:
        raise ValueError(f"Expected flat (N, K); got shape={flat_np.shape}")
    if int(flat_np.shape[0]) != int(len(meta)):
        raise ValueError(f"flat rows {flat_np.shape[0]} != len(meta) {len(meta)}")

    df = meta.copy().reset_index(drop=True)
    if "window_idx" not in df.columns:
        if "start_sec" in df.columns:
            df["window_idx"] = (df["start_sec"].astype(int) // 5).astype(int)
        else:
            df["window_idx"] = df.groupby("filename").cumcount().astype(int)
    df["_row"] = np.arange(len(df))
    df = df.sort_values(["filename", "window_idx", "_row"], kind="mergesort").reset_index(drop=True)

    idx = df["_row"].to_numpy(dtype=np.int64)
    flat_perm = flat_np[idx]

    counts = df.groupby("filename", sort=False).size()
    valid_files = counts[counts == n_windows].index.tolist()
    if not valid_files:
        raise ValueError("No complete 12-window files found for family TE alignment.")

    keep = df["filename"].isin(valid_files).to_numpy()
    flat_keep = flat_perm[keep]

    n_files = int(len(valid_files))
    k = int(flat_keep.shape[1])
    return flat_keep.reshape(n_files, n_windows, k)


def build_packed_perch_family_te_teacher(
    meta: pd.DataFrame,
    family_max_te: np.ndarray,
    family_mean_te: np.ndarray,
    agg: str,
    *,
    n_windows: int = 12,
) -> np.ndarray:
    """Stack max/mean family-proxy teachers and reduce to a single (n_files, 12, n_families) teacher tensor."""
    mx = _pack_flat_numpy_like_soundscapes(meta, family_max_te, n_windows=n_windows)
    mn = _pack_flat_numpy_like_soundscapes(meta, family_mean_te, n_windows=n_windows)
    mode = str(agg).strip().lower()
    if mode == "max":
        return mx.astype(np.float32, copy=False)
    if mode == "mean":
        return mn.astype(np.float32, copy=False)
    if mode in {"avg", "meanmax", "both"}:
        return (0.5 * (mx + mn)).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported CFG.proto.perch_family_te_agg={agg!r}; expected max|mean|avg.")


def build_taxonomy_groups(
    taxonomy_df: pd.DataFrame, primary_labels: list[str]
) -> tuple[int, list[int], dict[object, int]]:
    """Map each competition class to a taxonomic group index (try columns family, order, class_name)."""
    group_map: dict[str, object] = {}
    for col in ("family", "order", "class_name"):
        if col in taxonomy_df.columns:
            group_map = taxonomy_df.set_index("primary_label")[col].to_dict()
            break
    else:
        group_map = {label: "Unknown" for label in primary_labels}

    def _grp_for_label(label: str) -> object:
        v = group_map.get(label, None)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "Unknown"
        return v

    groups = sorted(set(_grp_for_label(lab) for lab in primary_labels))
    grp_to_idx = {g: i for i, g in enumerate(groups)}
    class_to_family: list[int] = []
    for label in primary_labels:
        g = _grp_for_label(label)
        class_to_family.append(int(grp_to_idx.get(g, 0)))
    return len(groups), class_to_family, grp_to_idx


def build_file_family_multi_hot(
    labels_3d: np.ndarray, class_to_family: list[int], n_families: int
) -> np.ndarray:
    """Aggregate window-level species labels per file into file-level multi-hot group targets."""
    n_files = labels_3d.shape[0]
    out = np.zeros((n_files, n_families), dtype=np.float32)
    for fi in range(n_files):
        # active = np.where(labels_3d[fi].sum(axis=0) > 0)[0]
        active = np.where(labels_3d[fi].max(axis=0) > 0.5)[0]
        for ci in active:
            out[fi, class_to_family[ci]] = 1.0
    return out


def build_original_train_row_mask(
    row_ids_flat: np.ndarray,
    original_row_ids: pd.Series | np.ndarray | list[str],
) -> np.ndarray:
    """Build a flat bool mask that keeps only rows from the strong-label train meta."""
    original_id_set = {str(rid) for rid in original_row_ids}
    row_ids_arr = np.asarray(row_ids_flat, dtype=object)
    return np.isin(row_ids_arr, np.asarray(list(original_id_set), dtype=object))


def combine_probe_family_te_rows(
    family_max_te: np.ndarray,
    family_mean_te: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Feature module: one (N, n_families) slice per ``cfg.cab.perch_family_te_extract_mode``."""
    mx = np.asarray(family_max_te, dtype=np.float32)
    mn = np.asarray(family_mean_te, dtype=np.float32)
    m = str(mode).strip().lower()
    if m == "max":
        return mx
    if m == "mean":
        return mn
    if m == "both":
        return (0.5 * (mx + mn)).astype(np.float32, copy=False)
    return mn


def probe_use_perch_logits_effective(cfg: BaseCFG) -> bool:
    """Effective probe Perch-logit feature switch with teacher-mode override."""
    if bool(cfg.cab.use_perch_teacher_targets):
        return False
    return bool(cfg.cab.use_perch_logits)


def build_soundscape_probe_features(
    tr_emb: np.ndarray,
    tr_logits: np.ndarray,
    *,
    cfg: BaseCFG,
    n_windows: int,
    train_pack: Any | None = None,
    build_folds: bool = True,
    list_group_oof_splits_fn: Callable[..., list[tuple[np.ndarray, np.ndarray]]] | None = None,
    log_fn: Callable[..., None] | None = None,
    tr_family_max_te: np.ndarray | None = None,
    tr_family_mean_te: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Soundscape probe feature contract (aligned with inference):
    - use_perch_family_te: concat family_te columns in parallel with Perch logits (independent of mapping).
    - fallback configs do not mutate probe feature columns; they are baseline-only in run_flat_probes_oof/inference.
    Typical layout: [emb][perch logits?][optional family_te concat][meta].
    """
    use_ft = bool(cfg.cab.use_perch_family_te)
    f_row = None
    _need_family_row = use_ft
    if _need_family_row and tr_family_max_te is not None and tr_family_mean_te is not None:
        if int(tr_family_max_te.shape[0]) != int(tr_emb.shape[0]) or int(tr_family_mean_te.shape[0]) != int(
            tr_emb.shape[0]
        ):
            raise ValueError(
                f"family TE rows {tr_family_max_te.shape[0]} vs emb rows {tr_emb.shape[0]} (soundscape probe)"
            )
        f_row = combine_probe_family_te_rows(
            tr_family_max_te,
            tr_family_mean_te,
            str(cfg.cab.perch_family_te_extract_mode),
        )

    use_perch_logits = probe_use_perch_logits_effective(cfg)
    if use_perch_logits:
        ss_core = np.concatenate([tr_emb, tr_logits.astype(np.float32)], axis=1)
    else:
        ss_core = tr_emb

    if use_ft and f_row is not None:
        ss_core = np.concatenate([ss_core, f_row], axis=1)

    if train_pack is not None:
        n_files = train_pack.site_ids.shape[0]
        if build_folds:
            n_splits = min(cfg.oof_n_splits, len(set(train_pack.groups.tolist())))
            ss_file_folds = np.zeros(n_files, dtype=int)
            if n_splits >= 2 and list_group_oof_splits_fn is not None:
                fold_splits = list_group_oof_splits_fn(train_pack, n_splits)
                for fold_i, (_, v_idx) in enumerate(fold_splits):
                    ss_file_folds[v_idx] = fold_i
            else:
                ss_file_folds = np.random.randint(0, max(2, cfg.oof_n_splits), size=n_files)
        else:
            ss_file_folds = np.zeros(n_files, dtype=int)

        ss_folds = np.repeat(ss_file_folds, n_windows)
        site_flat = np.repeat(train_pack.site_ids, n_windows).astype(np.float32)
        hour_flat = np.repeat(train_pack.hour_ids, n_windows).astype(np.float32)
        year_flat = np.repeat(train_pack.year_ids, n_windows).astype(np.float32)
        year_flat = np.where(year_flat == 0, np.nan, year_flat)
        doys_flat = np.repeat(train_pack.doy_sin, n_windows).astype(np.float32)
        doyc_flat = np.repeat(train_pack.doy_cos, n_windows).astype(np.float32)
        ss_meta = np.stack([site_flat, hour_flat, year_flat, doys_flat, doyc_flat], axis=1)
        if cfg.cab.use_geo_distance_feature:
            ss_geo = np.zeros((ss_core.shape[0], 1), dtype=np.float32)
            ss_X = np.concatenate([ss_core, ss_meta, ss_geo], axis=1)
        else:
            ss_X = np.concatenate([ss_core, ss_meta], axis=1)
    else:
        ss_X = ss_core
        ss_folds = np.random.randint(0, cfg.oof_n_splits, size=len(ss_X))

    ss_perch = tr_logits.astype(np.float32)
    if log_fn is not None and ss_X.shape[0] == 0:
        log_fn("[probe] empty soundscape features built.")
    return ss_X, ss_folds, ss_perch


def prepare_flat_data_soundscape(
    tr_emb: np.ndarray,
    tr_labels: np.ndarray,
    tr_masks: np.ndarray,
    tr_logits: np.ndarray,
    *,
    cfg: BaseCFG,
    n_windows: int,
    list_group_oof_splits_fn: Callable[..., list[tuple[np.ndarray, np.ndarray]]] | None = None,
    train_pack: Any | None = None,
    build_folds: bool = True,
    log_fn: Callable[..., None] | None = None,
    tr_family_max_te: np.ndarray | None = None,
    tr_family_mean_te: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray | None]:
    """Prepare flat features from soundscape ogg files shared by training and inference probe paths."""
    n_ss_rows = tr_emb.shape[0]
    ss_y = tr_labels.astype(np.float32)

    flat_masks = tr_masks.squeeze()
    has_bird = tr_labels.sum(axis=1) > 0
    is_trainable_ss = (flat_masks > 0.5) & has_bird
    ss_X, ss_folds, ss_perch = build_soundscape_probe_features(
        tr_emb,
        tr_logits,
        cfg=cfg,
        n_windows=n_windows,
        train_pack=train_pack,
        build_folds=build_folds,
        list_group_oof_splits_fn=list_group_oof_splits_fn,
        log_fn=log_fn,
        tr_family_max_te=tr_family_max_te,
        tr_family_mean_te=tr_family_mean_te,
    )
    ss_family_mean = None
    if tr_family_mean_te is not None and int(tr_family_mean_te.shape[0]) == int(tr_emb.shape[0]):
        ss_family_mean = np.asarray(tr_family_mean_te, dtype=np.float32)
    elif tr_family_max_te is not None and int(tr_family_max_te.shape[0]) == int(tr_emb.shape[0]):
        # Fallback baseline source when mode=max (or mean is unavailable).
        ss_family_mean = np.asarray(tr_family_max_te, dtype=np.float32)
    return ss_X, ss_y, ss_folds, is_trainable_ss, flat_masks, n_ss_rows, ss_perch, ss_family_mean


def prepare_train_flat_data(
    tr_emb: np.ndarray,
    tr_labels: np.ndarray,
    tr_masks: np.ndarray,
    tr_logits: np.ndarray,
    primary_labels: list[str],
    *,
    cfg: BaseCFG,
    data_cache_dir: Path,
    train_csv_path: Path,
    seed: int,
    n_windows: int,
    resolve_cache_file_fn: Callable[[list[Path], str], Path],
    list_group_oof_splits_fn: Callable[..., list[tuple[np.ndarray, np.ndarray]]] | None = None,
    train_pack: Any | None = None,
    build_folds: bool = True,
    log_fn: Callable[..., None] | None = None,
    tr_family_max_te: np.ndarray | None = None,
    tr_family_mean_te: np.ndarray | None = None,
    probe_branch_pseudo_row_mask: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
]:
    """Prepare flat (window-level) feature matrix for CatBoost probe training/inference."""
    (
        ss_X,
        ss_y,
        ss_folds,
        is_trainable_ss,
        flat_masks,
        n_ss_rows,
        ss_perch,
        ss_family_mean,
    ) = prepare_flat_data_soundscape(
        tr_emb,
        tr_labels,
        tr_masks,
        tr_logits,
        cfg=cfg,
        n_windows=n_windows,
        list_group_oof_splits_fn=list_group_oof_splits_fn,
        train_pack=train_pack,
        build_folds=build_folds,
        log_fn=log_fn,
        tr_family_max_te=tr_family_max_te,
        tr_family_mean_te=tr_family_mean_te,
    )
    n_emb_rows = int(tr_emb.shape[0])
    if probe_branch_pseudo_row_mask is None:
        pf_aligned = np.zeros(n_emb_rows, dtype=bool)
    else:
        pf_aligned = np.asarray(probe_branch_pseudo_row_mask, dtype=bool).reshape(-1)
        if int(pf_aligned.shape[0]) != n_emb_rows:
            raise ValueError(
                f"probe_branch_pseudo_row_mask len {pf_aligned.shape[0]} must match tr_emb rows {n_emb_rows}"
            )

    if not cfg.cab.use_focus_data:
        _probe_fold_mode = str(cfg.cab.oof_fold_mode).strip().lower()
        if _probe_fold_mode == "combined_kfold":
            ss_folds = _flat_probe_folds_combined_multilabel_stratified(
                ss_y, cfg.oof_n_splits, seed
            )
        elif _probe_fold_mode != "group":
            raise ValueError(
                "cfg.cab.oof_fold_mode must be 'group' or 'combined_kfold' "
                f"(got {cfg.cab.oof_fold_mode!r})"
            )
        if log_fn is not None:
            _fold_note = (
                "folds=IterativeStratification"
                if _probe_fold_mode == "combined_kfold"
                else "folds=file-group (soundscape)"
            )
            log_fn(
                f"[cab] oof_fold_mode={_probe_fold_mode!r} flat_rows={int(ss_X.shape[0])} "
                f"(soundscape only; focus disabled; {_fold_note})"
            )
        return (
            ss_X,
            ss_y,
            ss_folds,
            is_trainable_ss,
            flat_masks,
            n_ss_rows,
            ss_perch,
            ss_family_mean,
            pf_aligned,
        )

    fc_perch_npz = resolve_cache_file_fn([data_cache_dir / "all_train_perch_cache.npz"], "all-train perch npz")
    # all_train_perch_cache.npz row order is aligned with train.csv by construction in data-process.
    fc_meta = pd.read_csv(train_csv_path)
    fc_arr = np.load(fc_perch_npz)
    fc_emb = fc_arr["embeddings"].astype(np.float32)
    fc_logits = (
        fc_arr["scores"].astype(np.float32)
        if "scores" in fc_arr
        else np.full((fc_emb.shape[0], tr_logits.shape[1]), np.nan, dtype=np.float32)
    )

    if int(fc_meta.shape[0]) != int(fc_emb.shape[0]):
        raise ValueError(
            f"all-train metadata rows {fc_meta.shape[0]} != perch rows {fc_emb.shape[0]}; "
            "all_train_perch_cache.npz must align with train.csv."
        )


    # Focus branch: same feature contract as soundscape; fallback remains baseline-only.
    fc_logits_work = fc_logits.astype(np.float32).copy()
    fc_frow = None
    _need_focus_family_row = bool(cfg.cab.use_perch_family_te)
    if _need_focus_family_row and "family_max_te" in fc_arr.files and "family_mean_te" in fc_arr.files:
        fc_frow = combine_probe_family_te_rows(
            fc_arr["family_max_te"].astype(np.float32),
            fc_arr["family_mean_te"].astype(np.float32),
            str(cfg.cab.perch_family_te_extract_mode),
        )

    use_perch_logits = probe_use_perch_logits_effective(cfg)
    if use_perch_logits:
        fc_emb = np.concatenate([fc_emb, fc_logits_work], axis=1)
    if cfg.cab.use_perch_family_te and fc_frow is not None:
        fc_emb = np.concatenate([fc_emb, fc_frow], axis=1)
    if train_pack is not None:
        fc_emb = np.concatenate([fc_emb, np.full((fc_emb.shape[0], 5), np.nan, dtype=np.float32)], axis=1)

    label_to_idx = {lab: i for i, lab in enumerate(primary_labels)}
    fc_y_list: list[int] = []
    fc_valid_idx: list[int] = []
    for i, pl in enumerate(fc_meta["primary_label"].astype(str)):
        if pl in label_to_idx:
            fc_y_list.append(label_to_idx[pl])
            fc_valid_idx.append(i)
    keep_focus_idx = _focus_keep_indices_by_class_cap(
        cfg=cfg,
        fc_meta=fc_meta,
        fc_valid_idx=fc_valid_idx,
        fc_y_list=fc_y_list,
        ss_y=ss_y,
        is_trainable_ss=is_trainable_ss,
        n_classes=len(primary_labels),
        log_fn=log_fn,
    )
    fc_valid_idx = [fc_valid_idx[k] for k in keep_focus_idx.tolist()]
    fc_y_list = [fc_y_list[k] for k in keep_focus_idx.tolist()]

    fc_X = fc_emb[fc_valid_idx]
    if cfg.cab.use_geo_distance_feature:
        fc_geo = _geo_distances_for_focus_rows(fc_meta, fc_valid_idx)
        fc_X = np.concatenate([fc_X, fc_geo], axis=1)
    fc_perch = fc_logits_work[fc_valid_idx].astype(np.float32)
    fc_y = np.zeros((len(fc_valid_idx), len(primary_labels)), dtype=np.float32)
    for row, cls_idx in enumerate(fc_y_list):
        fc_y[row, cls_idx] = 1.0

    _probe_fold_mode = str(cfg.cab.oof_fold_mode).strip().lower()
    if _probe_fold_mode not in ("group", "combined_kfold"):
        raise ValueError(
            "cfg.cab.oof_fold_mode must be 'group' or 'combined_kfold' "
            f"(got {cfg.cab.oof_fold_mode!r})"
        )

    # group: ss keeps file-level folds; focus OOF uses StratifiedKFold on primary_label (fc_y_list).
    # combined_kfold: fc_folds unused (full y gets iterative stratification below).
    fc_folds = np.zeros(len(fc_X), dtype=int)
    if len(fc_X) > 0 and _probe_fold_mode == "group":
        y_strat = np.asarray(fc_y_list, dtype=int)
        skf = StratifiedKFold(n_splits=cfg.oof_n_splits, shuffle=True, random_state=seed)
        try:
            for fold_i, (_, v_idx) in enumerate(skf.split(fc_X, y_strat)):
                fc_folds[v_idx] = fold_i
        except ValueError as exc:
            if log_fn is not None:
                log_fn(
                    f"[probe] StratifiedKFold on primary_label failed ({exc!r}); "
                    "falling back to shuffle KFold for focus rows."
                )
            kf_fc = KFold(n_splits=cfg.oof_n_splits, shuffle=True, random_state=seed)
            for fold_i, (_, v_idx) in enumerate(kf_fc.split(fc_X)):
                fc_folds[v_idx] = fold_i

    X = np.concatenate([ss_X, fc_X], axis=0)
    y = np.concatenate([ss_y, fc_y], axis=0)
    if _probe_fold_mode == "combined_kfold":
        folds = _flat_probe_folds_combined_multilabel_stratified(y, cfg.oof_n_splits, seed)
    else:
        folds = np.concatenate([ss_folds, fc_folds], axis=0)
    is_trainable = np.concatenate([is_trainable_ss, np.ones(len(fc_X), dtype=bool)])
    all_masks = np.concatenate([flat_masks, np.ones(len(fc_X), dtype=np.float32)])
    perch_logits_aligned = np.concatenate([ss_perch, fc_perch], axis=0)

    pseudo_flat_full = np.concatenate([pf_aligned, np.zeros(len(fc_X), dtype=bool)]).astype(bool)

    family_mean_aligned = None
    fc_family_mean = None
    if "family_mean_te" in fc_arr.files:
        fc_family_mean = fc_arr["family_mean_te"].astype(np.float32)
    elif "family_max_te" in fc_arr.files:
        # Fallback baseline source when mode=max (or mean is unavailable).
        fc_family_mean = fc_arr["family_max_te"].astype(np.float32)
    if ss_family_mean is not None and fc_family_mean is not None:
        family_mean_aligned = np.concatenate([ss_family_mean, fc_family_mean[fc_valid_idx]], axis=0)
    elif ss_family_mean is not None:
        family_mean_aligned = ss_family_mean
    elif fc_family_mean is not None:
        family_mean_aligned = fc_family_mean[fc_valid_idx]

    if log_fn is not None:
        _fold_note2 = (
            "folds=IterativeStratification on y"
            if _probe_fold_mode == "combined_kfold"
            else "folds=group(ss)+stratified_kfold(focus,primary_label)"
        )
        _geo_note = (
            ", cab_geo_distance=on (ss=0, focus=train.csv vs Pantanal bbox)"
            if cfg.cab.use_geo_distance_feature
            else ""
        )
        log_fn(
            f"[Flat Data] Prepared aligned data: ss={ss_X.shape}, fc={fc_X.shape}, "
            f"trainable={is_trainable.sum()} oof_fold_mode={_probe_fold_mode!r} ({_fold_note2}){_geo_note}"
        )
    return (
        X,
        y,
        folds,
        is_trainable,
        all_masks,
        n_ss_rows,
        perch_logits_aligned,
        family_mean_aligned,
        pseudo_flat_full,
    )


def build_perch_teacher_cab_targets(
    perch_logits_aligned: np.ndarray,
    y_hard: np.ndarray,
    all_masks: np.ndarray,
    *,
    n_classes: int,
    cfg: BaseCFG,
    perch_class_mapped: np.ndarray | None,
    pseudo_row_mask: np.ndarray | None,
) -> np.ndarray:
    """
    Build CatBoost MultiCrossEntropy training targets from Perch logits and optional soft labels.

    Teacher knobs (eps, mapped-only, distill on/off, pseudo blend) are read from ``cfg.cab``.

    Supervised rows (all_masks > 0.5): if ``cfg.cab.use_perch_teacher_targets``, use
    t=(1-eps)*y_hard + eps*sigma(Perch) per class (after optional mapped-only masking); else keep hard y in [0,1].
    Mask-inactive rows (<=0.5): clipped sigma(perch) only. Pseudo probe rows (pseudo_row_mask): convex blend of pseudo
    CSV probabilities with sigma(perch) via ``cfg.cab.pseudo_perch_blend_weight``.
    """
    y_hard = np.asarray(y_hard, dtype=np.float32)
    if y_hard.ndim != 2:
        raise ValueError(f"y_hard must be 2D; got shape {y_hard.shape}")
    nc = int(n_classes)
    if y_hard.shape[1] != nc:
        raise ValueError(f"y_hard columns ({y_hard.shape[1]}) must equal n_classes ({nc})")

    z = np.nan_to_num(np.asarray(perch_logits_aligned, dtype=np.float32).copy())
    if z.ndim != 2:
        raise ValueError(f"perch_logits_aligned must be 2D; got shape {z.shape}")
    if z.shape[0] != y_hard.shape[0]:
        raise ValueError(
            f"perch rows {z.shape[0]} != y_hard rows {y_hard.shape[0]}"
        )
    if z.shape[1] < nc:
        raise ValueError(
            f"perch columns {z.shape[1]} < n_classes ({nc})"
        )
    if z.shape[1] > nc:
        z = z[:, :nc]

    m_flat = np.asarray(all_masks, dtype=np.float32).reshape(-1)
    if int(m_flat.shape[0]) != int(y_hard.shape[0]):
        raise ValueError(
            f"all_masks rows {int(m_flat.shape[0])} != y_hard rows {int(y_hard.shape[0])}"
        )
    m_row = m_flat > 0.5

    z_clip = np.clip(z, -50.0, 50.0)
    t_teacher = 1.0 / (1.0 + np.exp(-z_clip))

    # CAB Perch-teacher hyperparameters from runtime config (BaseCFG.cab).
    cab_cfg = cfg.cab
    eps_f = float(np.clip(float(cab_cfg.perch_teacher_eps), 0.0, 1.0))
    eps0_f = float(np.clip(float(cab_cfg.perch_teacher_neg_row_eps0), 0.0, 1.0))
    mapped_only = bool(cab_cfg.perch_teacher_mapped_only)
    supervised_teacher_distill = bool(cab_cfg.use_perch_teacher_targets)
    pseudo_perch_blend_w = float(cab_cfg.pseudo_perch_blend_weight)

    # Zero teacher mass on competition classes absent from Perch labels.csv mapping.
    if mapped_only and perch_class_mapped is not None:
        mc = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
        if mc.shape[0] == nc:
            t_teacher *= mc.astype(np.float32).reshape(1, -1)

    # Per-class sigmoid(Perch) probs for mask-off rows where CAB never trains; no hard-label mixing.
    teacher_only_clipped = np.clip(t_teacher.astype(np.float32), 1e-7, 1.0 - 1e-7)

    uni_row = np.full((1, nc), 1.0 / float(nc), dtype=np.float32)
    pos = y_hard > 0.5
    y01 = np.clip(y_hard.astype(np.float32), 0.0, 1.0)
    tt_f = t_teacher.astype(np.float32, copy=False)
    if supervised_teacher_distill:
        # Convex teacher: same formula on every class dim whether y is 0 or 1.
        soft = np.float32(1.0 - eps_f) * y01 + np.float32(eps_f) * tt_f
    else:
        soft = y01
    no_hard_pos = (np.sum(pos.astype(np.float32), axis=1) <= 0.5) & m_row
    if eps0_f > 0.0:
        blend = np.float32(1.0 - eps0_f) * soft + np.float32(eps0_f) * uni_row
        soft = np.where(no_hard_pos.reshape(-1, 1), blend, soft)

    soft_clipped = np.clip(soft, 1e-7, 1.0 - 1e-7).astype(np.float32)

    if supervised_teacher_distill:
        base_out = np.where(
            m_row.reshape(-1, 1),
            soft_clipped,
            teacher_only_clipped,
        ).astype(np.float32, copy=False)
    else:
        y_sup = np.clip(y_hard.astype(np.float32), 0.0, 1.0)
        base_out = np.where(
            m_row.reshape(-1, 1),
            y_sup,
            teacher_only_clipped,
        ).astype(np.float32, copy=False)

    if pseudo_row_mask is not None:
        pm = np.asarray(pseudo_row_mask, dtype=bool).reshape(-1)
        if pm.shape[0] != int(y_hard.shape[0]):
            raise ValueError(
                f"pseudo_row_mask rows {pm.shape[0]} != label rows {y_hard.shape[0]}"
            )
        if np.any(pm):
            w_b = float(np.clip(float(pseudo_perch_blend_w), 0.0, 1.0))
            pseudo_probs = np.clip(y_hard.astype(np.float32), 0.0, 1.0)
            distill_mix = np.float32(1.0 - w_b) * pseudo_probs + np.float32(w_b) * t_teacher.astype(
                np.float32, copy=False
            )
            distill_mix = np.clip(distill_mix, 1e-7, 1.0 - 1e-7).astype(np.float32)
            base_out = np.where(pm.reshape(-1, 1), distill_mix, base_out).astype(np.float32, copy=False)

    return base_out


def cab_joint_n_perch_columns(
    n_classes: int, use_perch_logits: bool, perch_class_mapped: np.ndarray | None, *, cfg: BaseCFG
) -> int:
    """Number of Perch logit columns in CatBoost joint features after optional unmapped drop."""
    if not use_perch_logits:
        return 0
    if not cfg.cab.drop_unmapped_perch_logits or perch_class_mapped is None:
        return int(n_classes)
    mc = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    if mc.shape[0] != int(n_classes):
        return int(n_classes)
    return int(mc.sum())


def prepare_probe_features(
    full_X: np.ndarray,
    d_pca: int,
    n_classes: int,
    *,
    cfg: BaseCFG,
    perch_class_mapped: np.ndarray | None = None,
    n_families: int = 5,
) -> np.ndarray:
    """Construct feature columns for the CatBoost joint-head probe (PCA + optional Perch + family_te + meta)."""
    use_perch_logits = probe_use_perch_logits_effective(cfg)
    use_fam = bool(cfg.cab.use_perch_family_te)
    n_fam = int(n_families) if use_fam else 0
    d_p = int(d_pca)
    nc = int(n_classes)
    cols: list[int] = list(range(d_p))
    n_cab_pl = cab_joint_n_perch_columns(nc, use_perch_logits, perch_class_mapped, cfg=cfg)
    if use_perch_logits:
        drop_um = cfg.cab.drop_unmapped_perch_logits and perch_class_mapped is not None
        mc = np.asarray(perch_class_mapped, dtype=bool).reshape(-1) if drop_um else None
        if drop_um and mc is not None and mc.shape[0] == nc:
            for c in range(nc):
                if mc[c]:
                    cols.append(d_p + c)
        else:
            cols.extend(range(d_p, d_p + nc))
    off = d_p + n_cab_pl
    if use_fam:
        cols.extend(range(off, off + n_fam))
        off += n_fam
    if cfg.cab.use_meta:
        cols.extend(range(off, off + 5))
        off += 5
    if cfg.cab.use_geo_distance_feature:
        cols.append(int(full_X.shape[1] - 1))
    return full_X[:, cols]
