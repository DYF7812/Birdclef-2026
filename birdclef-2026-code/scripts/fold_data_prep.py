from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from bc2026_utils import SOUNDSCAPE_FNAME_RE, parse_soundscape_filename


@dataclass
class PackedSet:
    """File-level packed arrays with shape (N_files, 12, ...)."""

    emb: np.ndarray
    logits: np.ndarray
    labels: np.ndarray
    masks: np.ndarray
    site_ids: np.ndarray
    hour_ids: np.ndarray
    year_ids: np.ndarray
    doy_sin: np.ndarray
    doy_cos: np.ndarray
    groups: np.ndarray
    row_ids_2d: np.ndarray
    filenames: list[str]
    # Optional Perch family-proxy TE (n_families columns), aligned with emb windows; from merged perch cache or online extract.
    family_max_te: np.ndarray | None = None
    family_mean_te: np.ndarray | None = None
    # Optional distilled SED ONNX window probs aligned with filenames (infer-only; avoids second disk decode when prefilled online).
    sed_precomputed_probs_3d: np.ndarray | None = None


def resolve_cache_file(
    candidates: list[Path],
    desc: str,
    log_fn: Callable[..., None] | None = None,
) -> Path:
    """Return the first existing cache path from candidates."""
    for p in candidates:
        if p.exists():
            if log_fn is not None:
                log_fn(f"[cache] {desc}: {p}")
            return p
    raise FileNotFoundError(f"Missing {desc}. Checked: {[str(p) for p in candidates]}")


def resolve_aug_cache_dir(
    cache_root: Path,
    aug_source: str,
    swap_aug_cache_dir: Path,
) -> Path:
    """Resolve augmented cache directory by CFG.aug.source."""
    src = str(aug_source).strip().lower()
    if src in ("aug", ""):
        return cache_root
    if src == "swap_aug":
        return swap_aug_cache_dir
    raise ValueError(f"Unsupported CFG.aug.source={aug_source!r}; expected 'aug' or 'swap_aug'.")


def _group_key(filename: str, fname_re: re.Pattern[str] = SOUNDSCAPE_FNAME_RE) -> str:
    """Build GroupKFold key from soundscape filename (source + file_id + site)."""
    base_name = Path(str(filename)).name
    m = fname_re.match(base_name)
    if m:
        src = base_name.split("_", 2)[1]
        return f"{src}_{m.group(1)}_{m.group(2)}"
    return str(filename)


def _merge_rare_richness_buckets(y: np.ndarray, n_splits: int) -> np.ndarray:
    """Merge sparse richness buckets into nearest buckets until counts are split-safe."""
    out = np.asarray(y, dtype=np.int64).copy()
    if out.size == 0:
        return out
    while True:
        vals, cnts = np.unique(out, return_counts=True)
        if len(vals) <= 1:
            return out
        min_idx = int(np.argmin(cnts))
        min_cnt = int(cnts[min_idx])
        if min_cnt >= int(n_splits):
            return out
        src_val = int(vals[min_idx])
        candidates = [int(v) for v in vals.tolist() if int(v) != src_val]
        dst_val = min(
            candidates,
            key=lambda v: (abs(v - src_val), -int(cnts[np.where(vals == v)[0][0]]), v),
        )
        out[out == src_val] = dst_val


def _oof_stratification_y(
    pack: PackedSet,
    n_splits: int,
    cfg: Any,
    log_fn: Callable[..., None] | None = None,
) -> np.ndarray:
    """Per-file stratification labels for StratifiedGroupKFold from richness buckets."""
    mx = pack.labels.max(axis=1)
    richness = (mx > float(cfg.oof_richness_prob_thr)).sum(axis=1).astype(np.int64)
    y_base = np.clip(richness, 0, int(cfg.oof_richness_max_bucket))
    mode = str(cfg.oof_richness_mode).strip().lower()
    if mode == "merge_rare":
        y_out = _merge_rare_richness_buckets(y_base, n_splits)
    else:
        y_out = y_base
    try:
        c_base = {int(v): int(c) for v, c in zip(*np.unique(y_base, return_counts=True))}
        c_out = {int(v): int(c) for v, c in zip(*np.unique(y_out, return_counts=True))}
        if log_fn is not None:
            log_fn(f"[oof_split] richness buckets base={c_base}, used={c_out}, mode={mode}")
    except Exception:
        pass
    return y_out


def list_group_oof_splits(
    pack: PackedSet,
    n_splits: int,
    cfg: Any,
    log_fn: Callable[..., None] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """OOF train/val index pairs with StratifiedGroupKFold fallback to GroupKFold."""
    groups = np.asarray(pack.groups)
    n_files = len(groups)
    x_dummy = np.zeros(n_files, dtype=np.float32)
    y_strat = _oof_stratification_y(pack, n_splits, cfg, log_fn=log_fn)
    splitter_mode = str(cfg.oof_splitter).strip().lower()
    if splitter_mode not in {"group", "stratified_group"}:
        if log_fn is not None:
            log_fn(f"[oof_split] unknown oof_splitter='{splitter_mode}', fallback to 'group'.")
        splitter_mode = "group"

    if splitter_mode == "group":
        if log_fn is not None:
            log_fn(f"[oof_split] GroupKFold selected by CFG (n_splits={n_splits}, n_files={n_files}).")
        gkf = GroupKFold(n_splits=n_splits)
        return list(gkf.split(x_dummy, x_dummy, groups=groups))

    if len(np.unique(y_strat)) >= 2:
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            splits = list(sgkf.split(x_dummy, y_strat, groups=groups))
            if log_fn is not None:
                log_fn(
                    f"[oof_split] StratifiedGroupKFold ok: n_splits={n_splits}, n_files={n_files}, "
                    f"strat_y_unique={len(np.unique(y_strat))}"
                )
            return splits
        except ValueError as e:
            if log_fn is not None:
                log_fn(f"[oof_split] StratifiedGroupKFold failed ({e!s}); falling back to GroupKFold for all folds.")
    else:
        if log_fn is not None:
            log_fn(
                f"[oof_split] stratification y has single class (richness buckets); "
                f"using GroupKFold for all folds (n_splits={n_splits})."
            )

    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(x_dummy, x_dummy, groups=groups))


def subset_pack(pack: PackedSet, idx: np.ndarray) -> PackedSet:
    """Select one fold subset from PackedSet."""
    return PackedSet(
        emb=pack.emb[idx],
        logits=pack.logits[idx],
        labels=pack.labels[idx],
        masks=pack.masks[idx],
        site_ids=pack.site_ids[idx],
        hour_ids=pack.hour_ids[idx],
        year_ids=pack.year_ids[idx],
        doy_sin=pack.doy_sin[idx],
        doy_cos=pack.doy_cos[idx],
        groups=pack.groups[idx],
        row_ids_2d=pack.row_ids_2d[idx],
        filenames=[pack.filenames[i] for i in idx.tolist()],
        family_max_te=pack.family_max_te[idx] if pack.family_max_te is not None else None,
        family_mean_te=pack.family_mean_te[idx] if pack.family_mean_te is not None else None,
        sed_precomputed_probs_3d=(
            pack.sed_precomputed_probs_3d[idx]
            if pack.sed_precomputed_probs_3d is not None
            else None
        ),
    )


def _safe_hour(x: object) -> int:
    """Convert hour-like value into [0, 23]."""
    try:
        return int(x) % 24
    except Exception:
        return 0


def load_perch_cache(meta_path: Path, npz_path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load soundscape meta parquet and Perch cache arrays."""
    meta = pd.read_parquet(meta_path)
    arr = np.load(npz_path)
    emb = arr["embeddings"].astype(np.float32)
    logits = arr["scores"].astype(np.float32)
    labels = arr["labels"].astype(np.float32) if "labels" in arr else np.zeros_like(logits, dtype=np.float32)
    masks = arr["masks"].astype(np.float32) if "masks" in arr else np.ones((len(emb), 1), dtype=np.float32)
    return meta, emb, logits, labels, masks


def load_perch_cache_for_row_ids(
    meta_path: Path,
    npz_path: Path,
    row_ids: Sequence[str] | pd.Series,
    *,
    log_fn: Callable[..., None] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load only Perch cache rows whose ``row_id`` appears in ``row_ids`` (mmap slice; preserves order)."""
    want = pd.Series(row_ids, dtype=str).astype(str)
    meta_full = pd.read_parquet(meta_path).reset_index(drop=True)
    if "row_id" not in meta_full.columns:
        raise ValueError(f"meta parquet missing row_id column: {meta_path}")
    key_to_idx = meta_full["row_id"].astype(str)
    idx_map = pd.Series(np.arange(len(meta_full), dtype=np.int64), index=key_to_idx)
    missing = want[~want.isin(idx_map.index)]
    if int(missing.shape[0]) > 0:
        raise ValueError(
            f"{int(missing.shape[0])} row_id values missing from nolabels meta ({meta_path}); "
            f"example={missing.iloc[0]!r}"
        )
    idx = idx_map.loc[want].to_numpy(dtype=np.int64)
    sub_meta = meta_full.iloc[idx].reset_index(drop=True)
    arr = np.load(npz_path, mmap_mode="r")
    emb = np.asarray(arr["embeddings"][idx], dtype=np.float32)
    logits = np.asarray(arr["scores"][idx], dtype=np.float32)
    if "labels" in arr:
        labels = np.asarray(arr["labels"][idx], dtype=np.float32)
    else:
        labels = np.zeros_like(logits, dtype=np.float32)
    if "masks" in arr:
        masks = np.asarray(arr["masks"][idx], dtype=np.float32)
    else:
        masks = np.ones((len(emb), 1), dtype=np.float32)
    if log_fn is not None:
        log_fn(
            f"[cache] perch subset by row_id: kept {len(sub_meta)}/{len(meta_full)} rows "
            f"(meta={meta_path.name}, npz={npz_path.name})"
        )
    return sub_meta, emb, logits, labels, masks


def build_global_site_vocab(train_sc_dir: Path, log_fn: Callable[..., None] | None = None) -> list[str]:
    """Scan all train_soundscapes filenames to build a complete site vocabulary."""
    all_sites: set[str] = set()
    for p in train_sc_dir.glob("*.ogg"):
        fm = parse_soundscape_filename(p.name)
        s = fm.get("site", "UNK") or "UNK"
        if s != "UNK":
            all_sites.add(s)
    vocab = ["UNK"] + sorted(all_sites)
    if log_fn is not None:
        log_fn(f"[info] global site vocab: {len(vocab)} entries from {train_sc_dir}")
    return vocab


def build_global_site_vocab_from_cache_meta(
    *meta_parquet_paths: Path,
    log_fn: Callable[..., None] | None = None,
) -> list[str]:
    """
    Build site vocabulary from cached meta parquets (e.g. labeled + nolabels soundscapes).

    Use this when local train_soundscapes audio is incomplete but cache meta reflects the
    full competition site set (must match Phase-1 pretrain / Kaggle site_emb size).
    """
    all_sites: set[str] = set()
    loaded_names: list[str] = []
    for meta_path in meta_parquet_paths:
        p = Path(meta_path)
        if not p.exists():
            raise FileNotFoundError(f"Missing meta parquet for site vocab: {p}")
        meta = pd.read_parquet(p)
        loaded_names.append(p.name)
        if "site" in meta.columns:
            for s in meta["site"].dropna().astype(str).unique():
                if s and s != "UNK":
                    all_sites.add(s)
        elif "filename" in meta.columns:
            for fn in meta["filename"].dropna().astype(str).unique():
                fm = parse_soundscape_filename(fn)
                s = str(fm.get("site", "UNK") or "UNK")
                if s != "UNK":
                    all_sites.add(s)
    vocab = ["UNK"] + sorted(all_sites)
    if log_fn is not None:
        log_fn(
            f"[info] global site vocab: {len(vocab)} entries from meta parquets "
            f"({', '.join(loaded_names)})"
        )
    return vocab


def pack_by_file(
    meta: pd.DataFrame,
    emb: np.ndarray,
    logits: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    *,
    n_windows: int,
    year_base: int,
    year_vocab_size: int,
    site_vocab: list[str] | None = None,
    family_max_te_row: np.ndarray | None = None,
    family_mean_te_row: np.ndarray | None = None,
    sed_precomputed_probs_3d: np.ndarray | None = None,
) -> PackedSet:
    """Pack row-level cache arrays into file-level windows."""
    df = meta.copy().reset_index(drop=True)
    if "window_idx" not in df.columns:
        if "start_sec" in df.columns:
            df["window_idx"] = (df["start_sec"].astype(int) // 5).astype(int)
        else:
            df["window_idx"] = df.groupby("filename").cumcount().astype(int)
    df["_row"] = np.arange(len(df))
    df = df.sort_values(["filename", "window_idx", "_row"], kind="mergesort").reset_index(drop=True)

    idx = df["_row"].to_numpy(dtype=np.int64)
    emb = emb[idx]
    logits = logits[idx]
    labels = labels[idx]
    masks = masks[idx]
    if family_max_te_row is not None:
        if int(family_max_te_row.shape[0]) != int(emb.shape[0]):
            raise ValueError("family_max_te_row rows must match emb rows.")
        family_max_te_row = family_max_te_row[idx]
    if family_mean_te_row is not None:
        if int(family_mean_te_row.shape[0]) != int(emb.shape[0]):
            raise ValueError("family_mean_te_row rows must match emb rows.")
        family_mean_te_row = family_mean_te_row[idx]

    counts = df.groupby("filename", sort=False).size()
    valid_files = counts[counts == n_windows].index.tolist()
    if not valid_files:
        raise ValueError("No complete 12-window files found.")

    keep = df["filename"].isin(valid_files).to_numpy()
    df = df.loc[keep].reset_index(drop=True)
    emb = emb[keep]
    logits = logits[keep]
    labels = labels[keep]
    masks = masks[keep]
    if family_max_te_row is not None:
        family_max_te_row = family_max_te_row[keep]
    if family_mean_te_row is not None:
        family_mean_te_row = family_mean_te_row[keep]

    n_files = len(valid_files)
    d_input = emb.shape[1]
    n_classes = logits.shape[1]
    n_fam_max = int(family_max_te_row.shape[1]) if family_max_te_row is not None else 0
    n_fam_mean = int(family_mean_te_row.shape[1]) if family_mean_te_row is not None else 0

    first = df.groupby("filename", sort=False).first().reset_index()
    filenames = first["filename"].astype(str).tolist()

    site_vals = first["site"].fillna("UNK").astype(str).tolist() if "site" in first.columns else ["UNK"] * n_files
    if site_vocab is None:
        uniq_sites = ["UNK"] + sorted([s for s in set(site_vals) if s != "UNK"])
    else:
        uniq_sites = site_vocab
    site_to_idx = {s: i for i, s in enumerate(uniq_sites)}
    site_ids = np.array([site_to_idx.get(s, 0) for s in site_vals], dtype=np.int64)

    hour_vals = first["hour_utc"].tolist() if "hour_utc" in first.columns else [0] * n_files
    hour_ids = np.array([_safe_hour(h) for h in hour_vals], dtype=np.int64)

    year_ids = np.zeros(n_files, dtype=np.int64)
    doy_sin = np.zeros(n_files, dtype=np.float32)
    doy_cos = np.ones(n_files, dtype=np.float32)
    date_vals = first["date"].tolist() if "date" in first.columns else [None] * n_files
    for i, d in enumerate(date_vals):
        try:
            dt = datetime.strptime(str(d), "%Y%m%d") if d is not None else None
            if dt is not None:
                yr_offset = dt.year - year_base
                if 1 <= yr_offset <= year_vocab_size - 1:
                    year_ids[i] = yr_offset
                doy = dt.timetuple().tm_yday
                angle = 2.0 * np.pi * doy / 365.0
                doy_sin[i] = np.sin(angle)
                doy_cos[i] = np.cos(angle)
        except Exception:
            pass

    fam_max_3d = (
        family_max_te_row.reshape(n_files, n_windows, n_fam_max).astype(np.float32, copy=False)
        if family_max_te_row is not None
        else None
    )
    fam_mean_3d = (
        family_mean_te_row.reshape(n_files, n_windows, n_fam_mean).astype(np.float32, copy=False)
        if family_mean_te_row is not None
        else None
    )

    sed_pre_3d = None
    if sed_precomputed_probs_3d is not None:
        spe = np.asarray(sed_precomputed_probs_3d, dtype=np.float32)
        if spe.ndim != 3:
            raise ValueError(f"sed_precomputed_probs_3d must be 3D; got shape={spe.shape}")
        if int(spe.shape[0]) != int(n_files) or int(spe.shape[1]) != int(n_windows):
            raise ValueError(
                f"sed_precomputed_probs_3d shape {spe.shape} incompatible with n_files={n_files}, "
                f"n_windows={n_windows}"
            )
        sed_pre_3d = spe

    return PackedSet(
        emb=emb.reshape(n_files, n_windows, d_input),
        logits=logits.reshape(n_files, n_windows, n_classes),
        labels=labels.reshape(n_files, n_windows, n_classes),
        masks=masks.reshape(n_files, n_windows, 1),
        site_ids=site_ids,
        hour_ids=hour_ids,
        year_ids=year_ids,
        doy_sin=doy_sin,
        doy_cos=doy_cos,
        groups=np.array([_group_key(f) for f in filenames], dtype=object),
        row_ids_2d=df["row_id"].astype(str).to_numpy().reshape(n_files, n_windows),
        filenames=filenames,
        family_max_te=fam_max_3d,
        family_mean_te=fam_mean_3d,
        sed_precomputed_probs_3d=sed_pre_3d,
    )
