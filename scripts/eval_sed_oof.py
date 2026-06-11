"""
Notebook-aligned distilled SED fold-wise OOF for local diagnostics.

Assigns soundscape file folds via GroupKFold on ``soundscape_cache_meta.csv`` (66 files),
predicts each validation fold with a single ``sed_fold{k}.onnx`` (no cross-fold averaging),
and scatters window probabilities onto ``train_pack`` rows (12 windows per file, 792 rows).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from bc2026_utils import (
    build_sed_distilled_public_onnx_mel_batch,
    pack_soundscape_filenames_to_ogg_paths,
    run_distilled_sed_onnx_single_session_on_mel,
)
from fold_data_prep import PackedSet
from metrics_utils import format_grouped_macro_auc_metrics, format_masked_diag_metrics, macro_auc_masked_packed


def assign_sed_notebook_file_folds(
    sc_cache_meta_path: Path,
    *,
    n_folds: int = 5,
) -> dict[str, int]:
    """
    Reproduce distilled-SED notebook GroupKFold: one fold id per soundscape basename.

    Uses unique ``filename`` rows from ``soundscape_cache_meta.csv`` (739 windows / 66 files).
    Extra ``train_pack`` windows inherit the same fold via basename lookup.
    """

    sc = pd.read_csv(sc_cache_meta_path)
    sc_files = sc[["filename", "site"]].drop_duplicates().reset_index(drop=True)
    gkf = GroupKFold(n_splits=int(n_folds))
    sc_files["fold"] = -1
    for fold, (_, val_idx) in enumerate(gkf.split(sc_files, groups=sc_files["filename"])):
        sc_files.loc[sc_files.index[val_idx], "fold"] = int(fold)
    return {
        Path(str(fn)).name: int(fd)
        for fn, fd in zip(sc_files["filename"].astype(str), sc_files["fold"].astype(int))
    }


def sed_onnx_single_fold_probs_from_ogg_paths(
    ogg_paths: Sequence[Path | str],
    session: Any,
    *,
    n_classes_expected: int,
    n_windows: int,
    log_fn: Callable[..., None] | None = None,
    tax_smooth_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, list[Path]]:
    """
    Per-file mel + single ONNX session; raw sigmoid clip/frame blend (no temporal Gaussian).

    Returns flat ``(n_files * n_windows, n_classes)`` in ``ogg_paths`` order.
    """

    paths = [Path(p) for p in ogg_paths]
    nw = int(n_windows)
    nexp = int(n_classes_expected)
    neutral_row = np.full((nw, nexp), 0.5, dtype=np.float32)
    chunks_out: list[np.ndarray] = []

    for fi, pth in enumerate(paths):
        if not pth.is_file():
            if log_fn is not None:
                log_fn(f"[sed oof] missing ogg ({pth}); neutral probs")
            chunks_out.append(neutral_row)
            continue
        try:
            mel = build_sed_distilled_public_onnx_mel_batch(pth, n_windows=nw)
            pm = run_distilled_sed_onnx_single_session_on_mel(
                session,
                mel,
                gaussian_sigma=0.0,
                log_fn=log_fn,
                tax_smooth_fn=tax_smooth_fn,
            )
            chunks_out.append(_align_window_probs(pm, n_windows=nw, n_classes_expected=nexp, log_fn=log_fn))
        except Exception as exc:
            if log_fn is not None:
                log_fn(f"[sed oof] failed file={pth} ({exc}); neutral probs")
            chunks_out.append(neutral_row)

    if not chunks_out:
        return np.zeros((0, nexp), dtype=np.float32), paths
    return np.concatenate(chunks_out, axis=0).astype(np.float32, copy=False), paths


def _align_window_probs(
    pm: np.ndarray,
    *,
    n_windows: int,
    n_classes_expected: int,
    log_fn: Callable[..., None] | None,
) -> np.ndarray:
    """Pad/truncate one file's window matrix to (n_windows, n_classes)."""

    nw = int(n_windows)
    nexp = int(n_classes_expected)
    neutral = np.full((nw, nexp), 0.5, dtype=np.float32)
    pm_np = np.asarray(pm, dtype=np.float32)
    if pm_np.ndim != 2 or pm_np.shape[0] != nw:
        if log_fn is not None:
            log_fn(f"[sed oof] bad window shape={np.shape(pm)} vs n_windows={nw}; neutral fallback")
        return neutral
    nc_raw = int(pm_np.shape[-1])
    if nc_raw != nexp:
        if log_fn is not None:
            log_fn(f"[sed oof] n_classes={nc_raw} vs expected={nexp}; pad/truncate")
        fixed = np.full((nw, nexp), 0.5, dtype=np.float32)
        take = min(nc_raw, nexp)
        fixed[:, :take] = pm_np[:, :take]
        return fixed
    return pm_np.astype(np.float32, copy=False)


def build_sed_foldwise_oof_probs_flat(
    train_pack: PackedSet,
    sed_onnx_sessions: Sequence[Any],
    train_soundscapes_root: Path,
    sc_cache_meta_path: Path,
    *,
    n_classes: int,
    n_windows: int,
    n_folds: int,
    log_fn: Callable[..., None] | None = None,
    tax_smooth_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray | None:
    """
    Fold-wise SED OOF aligned to ``train_pack`` row order (filenames × n_windows).

    For each fold ``k``, files assigned to fold ``k`` are predicted only with ``sed_onnx_sessions[k]``.
    Unassigned files stay at neutral 0.5 until their val fold is processed.
    """

    if not sed_onnx_sessions:
        return None
    n_folds_eff = min(int(n_folds), len(sed_onnx_sessions))
    if n_folds_eff < 1:
        return None

    if not sc_cache_meta_path.is_file():
        if log_fn is not None:
            log_fn(f"[sed oof] missing cache meta: {sc_cache_meta_path}")
        return None

    file_to_fold = assign_sed_notebook_file_folds(sc_cache_meta_path, n_folds=n_folds_eff)
    nw = int(n_windows)
    nc = int(n_classes)
    n_files = len(train_pack.filenames)
    expected_flat = int(n_files * nw)
    if int(train_pack.row_ids_2d.size) != expected_flat:
        if log_fn is not None:
            log_fn(
                f"[sed oof] train_pack row count {train_pack.row_ids_2d.size} != "
                f"files*windows={expected_flat}; skip",
            )
        return None

    out = np.full((expected_flat, nc), 0.5, dtype=np.float32)
    fold_to_indices: list[list[int]] = [[] for _ in range(n_folds_eff)]
    n_mapped = 0
    for fi, fn in enumerate(train_pack.filenames):
        fk = file_to_fold.get(Path(str(fn)).name)
        if fk is None:
            if log_fn is not None:
                log_fn(f"[sed oof] no notebook fold for file={fn!r}")
            continue
        if int(fk) < 0 or int(fk) >= n_folds_eff:
            continue
        fold_to_indices[int(fk)].append(int(fi))
        n_mapped += 1

    if log_fn is not None:
        fold_counts = {k: len(fold_to_indices[k]) for k in range(n_folds_eff)}
        log_fn(
            f"[sed oof] notebook GroupKFold files mapped={n_mapped}/{n_files} "
            f"per_fold_files={fold_counts}",
        )

    ogg_root = Path(train_soundscapes_root)
    for fold_k in range(n_folds_eff):
        val_indices = fold_to_indices[fold_k]
        if not val_indices:
            continue
        val_fns = [train_pack.filenames[i] for i in val_indices]
        ogg_paths = pack_soundscape_filenames_to_ogg_paths(val_fns, ogg_root)
        if ogg_paths is None:
            if log_fn is not None:
                log_fn(f"[sed oof] fold={fold_k}: could not resolve ogg paths under {ogg_root}")
            continue
        flat_k, _ = sed_onnx_single_fold_probs_from_ogg_paths(
            ogg_paths,
            sed_onnx_sessions[fold_k],
            n_classes_expected=nc,
            n_windows=nw,
            log_fn=log_fn,
            tax_smooth_fn=tax_smooth_fn,
        )
        if int(flat_k.shape[0]) != len(val_indices) * nw:
            if log_fn is not None:
                log_fn(
                    f"[sed oof] fold={fold_k} flat rows {flat_k.shape[0]} != "
                    f"{len(val_indices) * nw}; skip fold scatter",
                )
            continue
        for j, fi in enumerate(val_indices):
            lo = fi * nw
            hi = lo + nw
            out[lo:hi, :] = flat_k[j * nw : (j + 1) * nw].astype(np.float32, copy=False)
        if log_fn is not None:
            log_fn(f"[sed oof] fold={fold_k}: wrote {len(val_indices)} val files ({len(val_indices) * nw} windows)")

    return out.astype(np.float32, copy=False)


def log_sed_oof_branch_metrics(
    train_pack: PackedSet,
    sed_probs_3d: np.ndarray,
    eval_masks_3d: np.ndarray,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    *,
    log_fn: Callable[..., None],
) -> float:
    """Log masked macro-AUC for fold-wise SED OOF probabilities."""

    auc_sed = macro_auc_masked_packed(sed_probs_3d, train_pack.labels, eval_masks_3d)
    diag = format_masked_diag_metrics(train_pack.labels, sed_probs_3d, eval_masks_3d)
    log_fn(f"[sed oof] Global macro_auc={auc_sed:.6f} | {diag}")
    log_fn(
        "[sed oof] "
        + format_grouped_macro_auc_metrics(
            train_pack.labels,
            sed_probs_3d,
            eval_masks_3d,
            train_class_present=train_class_present,
            perch_class_mapped=perch_class_mapped,
        )
    )
    return float(auc_sed)


def build_sed_oof_probs_flat_for_train_pack(
    *,
    stack_includes_sed: bool,
    sed_onnx_sessions: Any | None,
    train_pack: PackedSet,
    train_soundscapes_root: Path,
    sc_cache_meta_path: Path,
    n_classes: int,
    n_windows: int,
    n_folds: int,
    log_fn: Callable[..., None] | None = None,
    tax_smooth_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray | None:
    """Fold-wise distilled SED ONNX OOF aligned to ``train_pack`` rows (main train/infer path only).

    Returns flat probabilities ``(train_pack.row_ids_2d.size, n_classes)``, or ``None`` when gated/skipped.
    """

    if not stack_includes_sed or sed_onnx_sessions is None:
        return None
    if log_fn is not None:
        log_fn(
            f"[sed oof] fold-wise ONNX OOF (notebook GroupKFold on {Path(sc_cache_meta_path).name}, "
            f"n_folds={int(n_folds)}, raw clip/frame blend, no cross-fold average)",
        )
    return build_sed_foldwise_oof_probs_flat(
        train_pack,
        sed_onnx_sessions,
        Path(train_soundscapes_root),
        Path(sc_cache_meta_path),
        n_classes=int(n_classes),
        n_windows=int(n_windows),
        n_folds=int(n_folds),
        log_fn=log_fn,
        tax_smooth_fn=tax_smooth_fn,
    )
