"""
Load iterative pseudo-label ProtoSSM checkpoints and fuse their test predictions
with the main stack (SSM + CAB + SED) in percentile-rank space.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import bc2026_pseudo_iter_train as pseudo_iter_train
import numpy as np
import pandas as pd
import torch

from base_config import BaseCFG
from fold_data_prep import PackedSet


def build_pseudo_iter_alpha_vector(cfg: BaseCFG, *, n_iters: int = 4) -> np.ndarray:
    """Resolve iter0..iter{n_iters-1} global fusion masses from ``cfg.stack.pseudo_iter_alpha``."""
    alpha_map = cfg.stack.pseudo_iter_alpha
    out = np.zeros((int(n_iters),), dtype=np.float32)
    for i in range(int(n_iters)):
        key = f"iter{i}"
        if key in alpha_map:
            out[i] = float(np.clip(float(alpha_map[key]), 0.0, 1.0))
    return out


def spearman_corr_to_fusion_scale(
    corr: float,
    *,
    corr_full: float,
    corr_zero: float,
    curve_power: float,
) -> float:
    """Map seed Spearman rank correlation to a per-class fusion weight multiplier.

    Smooth parabolic decay on ``[corr_zero, corr_full]``:

        t = (r - corr_zero) / (corr_full - corr_zero)
        scale = 1 - (1 - t) ** curve_power

    ``curve_power=2`` gives a quadratic with zero slope at ``corr_full`` (slow start) and
    a steeper mid-to-low segment (e.g. scale ~0.75 at r=0.85 when zero=0.7, full=1.0).
    """
    r = float(corr)
    if not np.isfinite(r):
        return 0.0
    hi = float(corr_full)
    lo = float(corr_zero)
    power = max(float(curve_power), 1e-6)
    if r >= hi:
        return 1.0
    if r <= lo:
        return 0.0
    span = max(hi - lo, 1e-12)
    t = float(np.clip((r - lo) / span, 0.0, 1.0))
    return float(1.0 - (1.0 - t) ** power)


def apply_pseudo_iter_spearman_fusion_scale_vector(
    cfg: BaseCFG,
    per_class_corr: np.ndarray,
) -> np.ndarray:
    """Map per-class Spearman vs seed to fusion multipliers (static CSV and dynamic modes).

    When ``pseudo_iter_spearman_enabled`` is False, returns ones (use ``pseudo_iter_alpha`` only).
    """
    corr = np.asarray(per_class_corr, dtype=np.float64).reshape(-1)
    if not bool(cfg.stack.pseudo_iter_spearman_enabled):
        return np.ones_like(corr, dtype=np.float32)
    st = cfg.stack
    scales = np.asarray(
        [
            spearman_corr_to_fusion_scale(
                corr[c],
                corr_full=float(st.pseudo_iter_spearman_corr_full),
                corr_zero=float(st.pseudo_iter_spearman_corr_zero),
                curve_power=float(st.pseudo_iter_spearman_curve_power),
            )
            for c in range(int(corr.size))
        ],
        dtype=np.float64,
    )
    return scales.astype(np.float32)


def load_pseudo_iter_spearman_matrix(
    csv_path: Path,
    primary_labels: list[str],
    *,
    n_iters: int = 4,
) -> np.ndarray | None:
    """Load per-iter per-class Spearman vs seed from ``pseudo_iter_class_spearman.csv``."""
    path = Path(csv_path)
    if not path.is_file():
        return None
    df = pd.read_csv(path, index_col=0)
    out = np.full((int(n_iters), len(primary_labels)), np.nan, dtype=np.float64)
    for i in range(int(n_iters)):
        key = f"iter{i}"
        if key not in df.index:
            continue
        row = df.loc[key]
        for c, lab in enumerate(primary_labels):
            if lab in row.index:
                out[i, c] = float(row[lab])
    return out


def build_pseudo_iter_class_weight_matrix(
    cfg: BaseCFG,
    primary_labels: list[str],
    *,
    spearman_dir: Path | None = None,
    n_iters: int = 4,
    log_fn: Callable[..., None] | None = None,
) -> np.ndarray:
    """Effective fusion masses ``(n_iters, n_classes)`` = alpha * Spearman scale."""
    base = build_pseudo_iter_alpha_vector(cfg, n_iters=n_iters)
    nc = len(primary_labels)
    out = np.tile(base.reshape(-1, 1), (1, nc)).astype(np.float32)
    if not bool(cfg.stack.pseudo_iter_spearman_enabled):
        return out

    csv_name = str(cfg.stack.pseudo_iter_spearman_csv).strip()
    csv_path = Path(spearman_dir) / csv_name if spearman_dir is not None else Path(csv_name)
    spearman = load_pseudo_iter_spearman_matrix(csv_path, primary_labels, n_iters=n_iters)
    if spearman is None:
        if log_fn is not None:
            log_fn(f"[pseudo_iter infer] Spearman CSV not found ({csv_path}); use config alpha only")
        return out

    scales = np.ones_like(spearman, dtype=np.float64)
    for i in range(int(n_iters)):
        scales[i, :] = apply_pseudo_iter_spearman_fusion_scale_vector(cfg, spearman[i, :])
    out = (out.astype(np.float64) * scales).astype(np.float32)
    if log_fn is not None:
        active = base > 1e-12
        if bool(np.any(active)):
            mean_scale = float(np.nanmean(scales[active]))
            st = cfg.stack
            log_fn(
                f"[pseudo_iter infer] Spearman class scale from {csv_path.name}: "
                f"mean_scale={mean_scale:.4f} "
                f"curve=1-(1-t)^{float(st.pseudo_iter_spearman_curve_power):.1f} "
                f"full={float(st.pseudo_iter_spearman_corr_full):.2f} "
                f"zero={float(st.pseudo_iter_spearman_corr_zero):.2f}"
            )
    return out


def pseudo_iter_fusion_enabled(cfg: BaseCFG, *, n_iters: int = 4) -> bool:
    """True when any configured pseudo-iter global alpha is strictly positive."""
    return float(np.max(build_pseudo_iter_alpha_vector(cfg, n_iters=n_iters))) > 1e-12


def apply_pseudo_class_alpha_per_class_masses(
    cfg: BaseCFG,
    primary_labels: list[str],
    iter_mass_vec: np.ndarray,
    stack_mass_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Override per-class iter/stack masses from ``cfg.stack.pseudo_class_alpha`` (dynamic mode only)."""
    class_map = cfg.stack.pseudo_class_alpha
    if not class_map:
        return iter_mass_vec, stack_mass_vec

    iter_out = np.asarray(iter_mass_vec, dtype=np.float32).copy()
    stack_out = np.asarray(stack_mass_vec, dtype=np.float32).copy()
    for c, lab in enumerate(primary_labels):
        key = str(lab).strip()
        if key not in class_map:
            continue
        w_iter = float(np.clip(float(class_map[key]), 0.0, 1.0))
        iter_out[c] = w_iter
        stack_out[c] = float(np.clip(1.0 - w_iter, 0.0, 1.0))
    return iter_out, stack_out


def _normalize_pseudo_w_2d(pseudo_w: np.ndarray, n_classes: int, n_iters: int) -> np.ndarray:
    """Accept ``(n_iters,)`` or ``(n_iters, n_classes)`` weight arrays."""
    w = np.asarray(pseudo_w, dtype=np.float64)
    if w.ndim == 1:
        if int(w.size) != int(n_iters):
            raise ValueError(f"pseudo_w length {w.size} != n_iters {n_iters}")
        w = np.tile(w.reshape(-1, 1), (1, int(n_classes)))
    elif w.ndim == 2:
        if w.shape != (int(n_iters), int(n_classes)):
            raise ValueError(f"pseudo_w shape {w.shape} != ({n_iters}, {n_classes})")
    else:
        raise ValueError(f"pseudo_w must be 1d or 2d, got ndim={w.ndim}")
    return np.clip(w, 0.0, 1.0)


def _rank_power_fuse_sample_columns(
    cols: list[np.ndarray],
    weights: list[float],
    *,
    eps_v: float,
) -> np.ndarray:
    """Fuse aligned sample columns in percentile-rank space: ``prod(rank_i ** w_i)`` (weights not normalized).

    Input probabilities and computed percentile ranks are clipped to ``[eps_v, 1 - eps_v]`` before
    ``** w`` so a zero rank cannot hard-zero the fused product.
    """
    x_stack = np.stack(cols, axis=1)
    p_rank = np.clip(np.asarray(x_stack, dtype=np.float64), eps_v, 1.0 - eps_v)
    ranks = pd.DataFrame(p_rank).rank(axis=0, method="average", pct=True).to_numpy(dtype=np.float64)
    ranks = np.clip(ranks, eps_v, 1.0 - eps_v)
    fused = np.ones(int(ranks.shape[0]), dtype=np.float64)
    for i, w in enumerate(weights):
        wi = float(np.clip(float(w), 0.0, 1.0))
        if wi <= 1e-12:
            continue
        fused = fused * np.power(ranks[:, i], wi)
    return np.clip(fused, 0.0, 1.0).astype(np.float32)


def _pct_rank_sample_column(col: np.ndarray, *, eps_v: float) -> np.ndarray:
    """Percentile-rank one sample column across rows (rank-space renormalization)."""
    p_rank = np.clip(np.asarray(col, dtype=np.float64).reshape(-1), eps_v, 1.0 - eps_v)
    return (
        pd.DataFrame(p_rank)
        .rank(axis=0, method="average", pct=True)
        .to_numpy(dtype=np.float64)
        .reshape(-1)
        .astype(np.float32)
    )


def _fuse_prob_mats_rank_power_2d(
    prob_mats: list[np.ndarray],
    weights: np.ndarray,
    *,
    rank_eps: float,
    renormalize: bool = True,
) -> np.ndarray | None:
    """Fuse ``(n_rows, n_classes)`` matrices with direct rank-power exponents per class.

    When ``renormalize`` is True, pct-rank each fused column (geometric blend then rank-space normalize).
    """
    active: list[tuple[np.ndarray, float]] = []
    for mat, w in zip(prob_mats, np.asarray(weights, dtype=np.float64).reshape(-1)):
        w_v = float(np.clip(float(w), 0.0, 1.0))
        if w_v <= 1e-12:
            continue
        arr = np.asarray(mat, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"rank-power fuse expects 2d matrices, got shape {arr.shape}")
        active.append((arr, w_v))
    if not active:
        return None

    ref_shape = active[0][0].shape
    for mat, _ in active:
        if mat.shape != ref_shape:
            raise ValueError(f"rank-power fuse shape mismatch: {mat.shape} vs {ref_shape}")

    eps_v = float(np.clip(float(rank_eps), 1e-12, 0.49))
    flat_list = [mat.astype(np.float32, copy=False) for mat, _ in active]
    ws = [w for _, w in active]
    n_rows, nc = int(ref_shape[0]), int(ref_shape[1])
    out = np.zeros((n_rows, nc), dtype=np.float32)
    for c in range(nc):
        cols = [flat[:, c] for flat in flat_list]
        fused_col = _rank_power_fuse_sample_columns(cols, ws, eps_v=eps_v)
        if renormalize:
            fused_col = _pct_rank_sample_column(fused_col, eps_v=eps_v)
        out[:, c] = np.clip(fused_col, 0.0, 1.0).astype(np.float32)
    return out.astype(np.float32, copy=False)


def _fuse_prob_mats_rank_weighted_2d(
    prob_mats: list[np.ndarray],
    weights: np.ndarray,
    *,
    rank_eps: float,
) -> np.ndarray | None:
    """Fuse ``(n_rows, n_classes)`` probability matrices in percentile-rank space."""
    active: list[tuple[np.ndarray, float]] = []
    for mat, w in zip(prob_mats, np.asarray(weights, dtype=np.float64).reshape(-1)):
        w_v = float(np.clip(float(w), 0.0, 1.0))
        if w_v <= 1e-12:
            continue
        arr = np.asarray(mat, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"rank fuse expects 2d matrices, got shape {arr.shape}")
        active.append((arr, w_v))
    if not active:
        return None

    ref_shape = active[0][0].shape
    for mat, _ in active:
        if mat.shape != ref_shape:
            raise ValueError(f"rank fuse shape mismatch: {mat.shape} vs {ref_shape}")

    eps_v = float(np.clip(float(rank_eps), 1e-12, 0.49))
    flat_list = [mat.astype(np.float32, copy=False) for mat, _ in active]
    w_arr = np.asarray([w for _, w in active], dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum <= 1e-12:
        w_arr[:] = 1.0 / max(len(w_arr), 1)
    else:
        w_arr = w_arr / w_sum

    n_rows, nc = int(ref_shape[0]), int(ref_shape[1])
    out = np.zeros((n_rows, nc), dtype=np.float32)
    for c in range(nc):
        cols = [flat[:, c] for flat in flat_list]
        x_stack = np.stack(cols, axis=1)
        p_rank = np.clip(np.asarray(x_stack, dtype=np.float64), eps_v, 1.0 - eps_v)
        ranks = pd.DataFrame(p_rank).rank(axis=0, method="average", pct=True).to_numpy(dtype=np.float64)
        out[:, c] = np.clip(ranks @ w_arr, 0.0, 1.0).astype(np.float32)
    return out.astype(np.float32, copy=False)


def _fuse_iter_only_rank_weighted(
    pseudo_probs_3d_list: list[np.ndarray | None],
    iter_alpha: np.ndarray,
    *,
    rank_eps: float,
    rank_power: bool = False,
) -> np.ndarray | None:
    """Fuse active iter outputs in rank space only; returns None when no active iter exists."""
    active_items: list[tuple[np.ndarray, float]] = []
    for i, probs in enumerate(pseudo_probs_3d_list):
        if probs is None:
            continue
        w = float(np.clip(float(iter_alpha[i]), 0.0, 1.0))
        if w <= 1e-12:
            continue
        active_items.append((np.asarray(probs, dtype=np.float32), w))
    if not active_items:
        return None

    base_shape = active_items[0][0].shape
    nf, nw, nc = int(base_shape[0]), int(base_shape[1]), int(base_shape[2])
    for p, _ in active_items:
        if p.shape != base_shape:
            raise ValueError(f"iter-only rank fuse shape mismatch: {p.shape} vs {base_shape}")

    mats = [p.reshape(-1, nc) for p, _ in active_items]
    ws = np.asarray([w for _, w in active_items], dtype=np.float64)
    if rank_power and len(active_items) > 1:
        fused_2d = _fuse_prob_mats_rank_power_2d(mats, ws, rank_eps=rank_eps, renormalize=True)
    else:
        fused_2d = _fuse_prob_mats_rank_weighted_2d(mats, ws, rank_eps=rank_eps)
    if fused_2d is None:
        return None
    return fused_2d.reshape(nf, nw, nc).astype(np.float32, copy=False)


def resolve_pseudo_iter_seed_probs_path(cfg: BaseCFG, data_cache_dir: Path) -> Path:
    """Resolve seed pseudo probs under ``DATA_CACHE_DIR`` (same path as ``bc2026_pseudo_iter_train.load_seed_probs``)."""
    rel = Path(str(cfg.stack.pseudo_iter_seed_probs_relpath).strip())
    if not rel.parts or str(rel) in (".", ""):
        raise ValueError("cfg.stack.pseudo_iter_seed_probs_relpath must be a non-empty relative path")
    if rel.is_absolute():
        raise ValueError(
            "cfg.stack.pseudo_iter_seed_probs_relpath must be relative to DATA_CACHE_DIR, not absolute"
        )
    return Path(data_cache_dir) / rel


def _load_seed_probs_matrix(
    seed_probs_path: Path,
    primary_labels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Load seed pseudo probs matrix and row_id vector from ``DATA_CACHE_DIR``."""
    if not seed_probs_path.is_file():
        raise FileNotFoundError(f"dynamic Spearman seed probs not found: {seed_probs_path}")
    seed_df = pd.read_csv(seed_probs_path)
    if "row_id" not in seed_df.columns:
        raise ValueError(f"dynamic Spearman seed probs missing row_id column: {seed_probs_path}")
    missing_cols = [c for c in primary_labels if c not in seed_df.columns]
    if missing_cols:
        seed_df = pd.concat(
            [seed_df, pd.DataFrame(0.0, index=seed_df.index, columns=missing_cols, dtype=np.float32)],
            axis=1,
        )
    seed_row_ids = seed_df["row_id"].astype(str).to_numpy()
    seed_probs = np.clip(seed_df[primary_labels].to_numpy(dtype=np.float32), 0.0, 1.0).astype(np.float32)
    return seed_row_ids, seed_probs


def _load_iter_probs_csv_aligned_to_seed(
    csv_path: Path,
    *,
    seed_row_ids: np.ndarray,
    primary_labels: list[str],
) -> np.ndarray | None:
    """Load one iter prediction CSV aligned to seed ``row_id`` order."""
    if not csv_path.is_file():
        return None
    iter_df = pd.read_csv(csv_path)
    if "row_id" not in iter_df.columns:
        raise ValueError(f"pseudo iter probs missing row_id column: {csv_path}")
    missing_cols = [c for c in primary_labels if c not in iter_df.columns]
    if missing_cols:
        iter_df = pd.concat(
            [iter_df, pd.DataFrame(0.0, index=iter_df.index, columns=missing_cols, dtype=np.float32)],
            axis=1,
        )
    iter_df = iter_df.set_index(iter_df["row_id"].astype(str))
    aligned = iter_df.reindex(seed_row_ids.astype(str))
    if aligned[primary_labels].isna().any().any():
        return None
    return np.clip(aligned[primary_labels].to_numpy(dtype=np.float32), 0.0, 1.0).astype(np.float32)


def compute_dynamic_iter_class_corr_from_weights_dir(
    cfg: BaseCFG,
    *,
    primary_labels: list[str],
    weights_dir: Path,
    data_cache_dir: Path,
    rank_eps: float,
    n_iters: int = 4,
    log_fn: Callable[..., None] | None = None,
) -> np.ndarray | None:
    """Rank-fuse cached iter CSVs (``pseudo_iter_probs_template``) vs seed; return per-class Spearman."""
    seed_probs_path = resolve_pseudo_iter_seed_probs_path(cfg, Path(data_cache_dir))
    try:
        seed_row_ids, seed_probs_2d = _load_seed_probs_matrix(seed_probs_path, primary_labels)
    except (FileNotFoundError, ValueError) as exc:
        if log_fn is not None:
            log_fn(f"[pseudo_iter infer] dynamic Spearman: cannot load seed probs ({exc})")
        return None

    iter_alpha = build_pseudo_iter_alpha_vector(cfg, n_iters=n_iters)
    probs_template = str(cfg.stack.pseudo_iter_probs_template)
    iter_mats: list[np.ndarray] = []
    iter_ws: list[float] = []
    for i in range(int(n_iters)):
        w = float(np.clip(float(iter_alpha[i]), 0.0, 1.0))
        if w <= 1e-12:
            continue
        csv_path = Path(weights_dir) / probs_template.format(iter_idx=int(i))
        mat = _load_iter_probs_csv_aligned_to_seed(
            csv_path,
            seed_row_ids=seed_row_ids,
            primary_labels=primary_labels,
        )
        if mat is None:
            if log_fn is not None:
                log_fn(
                    "[pseudo_iter infer] dynamic Spearman: skip "
                    f"iter{i} csv missing or row_id mismatch ({csv_path})"
                )
            continue
        iter_mats.append(mat)
        iter_ws.append(w)

    if not iter_mats:
        if log_fn is not None:
            log_fn("[pseudo_iter infer] dynamic Spearman: no usable iter probs CSV under weights_dir")
        return None

    # Single active iter: raw CSV vs seed (matches ``bc2026_pseudo_iter_train`` iter CSV logging).
    # Multiple iters: rank-fuse by alpha, pct-rank the fused matrix, then Spearman vs seed (rank space
    # after fusion differs from any single iter raw CSV).
    if len(iter_mats) == 1:
        fused_for_spearman = iter_mats[0].astype(np.float32, copy=False)
    else:
        rank_power = bool(cfg.stack.pseudo_iter_rank_power)
        if rank_power:
            rank_fused = _fuse_prob_mats_rank_power_2d(
                iter_mats,
                np.asarray(iter_ws, dtype=np.float64),
                rank_eps=rank_eps,
                renormalize=True,
            )
        else:
            rank_fused = _fuse_prob_mats_rank_weighted_2d(
                iter_mats,
                np.asarray(iter_ws, dtype=np.float64),
                rank_eps=rank_eps,
            )
        if rank_fused is None:
            return None
        if rank_power:
            fused_for_spearman = rank_fused.astype(np.float32, copy=False)
        else:
            eps_v = float(np.clip(float(rank_eps), 1e-12, 0.49))
            fused_for_spearman = (
                pd.DataFrame(np.clip(rank_fused, eps_v, 1.0 - eps_v))
                .rank(axis=0, method="average", pct=True)
                .to_numpy(dtype=np.float32)
            )

    return _spearman_corr_per_class_against_seed(
        seed_probs_2d=seed_probs_2d,
        iter_fused_probs_2d=fused_for_spearman,
        primary_labels=primary_labels,
        log_fn=log_fn,
        log_label="iter_dynamic_rank_fused_csv_vs_seed",
    )


def _fuse_stack_with_pseudo_iter_rank_static(
    base: np.ndarray,
    pseudo_probs_3d_list: list[np.ndarray | None],
    w_2d: np.ndarray,
    *,
    eps_v: float,
    rank_power: bool = False,
) -> np.ndarray:
    """Static stack + pseudo-iter fusion using ``pseudo_w`` (optional Spearman scaling pre-applied in ``w_2d``).

    When ``rank_power`` is False, uses normalized weighted average of percentile ranks.
    When True, multiple iters are rank-power fused internally (pct-rank renormalize), then blended with stack
    via ``rank_stack ** w_stack * rank_iter_fused ** sum(w_iter)``; a single active iter skips internal fusion.
    """
    nf, nw, nc = int(base.shape[0]), int(base.shape[1]), int(base.shape[2])
    n_iters = len(pseudo_probs_3d_list)
    flat_base = base.reshape(-1, nc).astype(np.float32, copy=False)
    n_samples = int(flat_base.shape[0])
    out = np.zeros((n_samples, nc), dtype=np.float32)

    for c in range(nc):
        cols: list[np.ndarray] = [flat_base[:, c]]
        pseudo_ws: list[float] = []
        w_sum_pseudo = 0.0
        for i in range(n_iters):
            if pseudo_probs_3d_list[i] is None:
                continue
            w_ic = float(w_2d[i, c])
            if w_ic <= 1e-12:
                continue
            p = np.asarray(pseudo_probs_3d_list[i], dtype=np.float32)
            if p.shape != base.shape:
                raise ValueError(f"pseudo iter {i} shape {p.shape} != stack shape {base.shape}")
            cols.append(p.reshape(-1, nc)[:, c])
            pseudo_ws.append(w_ic)
            w_sum_pseudo += w_ic
        if not pseudo_ws:
            out[:, c] = np.clip(cols[0], 0.0, 1.0).astype(np.float32)
            continue
        w_base = max(1.0 - w_sum_pseudo, 0.0)
        if rank_power:
            if len(pseudo_ws) == 1:
                out[:, c] = _rank_power_fuse_sample_columns(
                    cols,
                    [w_base] + pseudo_ws,
                    eps_v=eps_v,
                )
            else:
                iter_fused_col = _rank_power_fuse_sample_columns(cols[1:], pseudo_ws, eps_v=eps_v)
                iter_fused_col = _pct_rank_sample_column(iter_fused_col, eps_v=eps_v)
                out[:, c] = _rank_power_fuse_sample_columns(
                    [cols[0], iter_fused_col],
                    [w_base, w_sum_pseudo],
                    eps_v=eps_v,
                )
            continue
        w_arr = np.clip(np.asarray([w_base] + pseudo_ws, dtype=np.float64), 0.0, 1.0)
        w_sum = float(w_arr.sum())
        if w_sum <= 1e-12:
            w_arr = np.ones(len(cols), dtype=np.float64) / len(cols)
        else:
            w_arr = w_arr / w_sum
        x_stack = np.stack(cols, axis=1)
        p_rank = np.clip(np.asarray(x_stack, dtype=np.float64), eps_v, 1.0 - eps_v)
        ranks = pd.DataFrame(p_rank).rank(axis=0, method="average", pct=True).to_numpy(dtype=np.float64)
        out[:, c] = np.clip(ranks @ w_arr, 0.0, 1.0).astype(np.float32)

    return out.reshape(nf, nw, nc).astype(np.float32, copy=False)


def _spearman_corr_per_class_against_seed(
    seed_probs_2d: np.ndarray,
    iter_fused_probs_2d: np.ndarray,
    *,
    primary_labels: list[str],
    log_fn: Callable[..., None] | None,
    log_label: str,
) -> np.ndarray:
    """Compute per-class Spearman correlation and emit one-line diagnostics."""
    if seed_probs_2d.shape != iter_fused_probs_2d.shape:
        raise ValueError(
            f"dynamic Spearman shape mismatch: seed={seed_probs_2d.shape}, fused={iter_fused_probs_2d.shape}"
        )
    global_corr = pseudo_iter_train.spearman_corr_1d(seed_probs_2d, iter_fused_probs_2d)
    per_class = np.asarray(
        [
            pseudo_iter_train.spearman_corr_1d(seed_probs_2d[:, c], iter_fused_probs_2d[:, c])
            for c in range(seed_probs_2d.shape[1])
        ],
        dtype=np.float64,
    )
    if log_fn is not None:
        finite = per_class[np.isfinite(per_class)]
        if finite.size == 0:
            log_fn(f"[iter][spearman] {log_label} global={global_corr:.5f} per_class=nan")
        else:
            min_idx = int(np.nanargmin(per_class))
            log_fn(
                f"[iter][spearman] {log_label} global={global_corr:.5f} "
                f"class_mean={float(np.nanmean(per_class)):.5f} "
                f"class_median={float(np.nanmedian(per_class)):.5f} "
                f"class_min={float(np.nanmin(per_class)):.5f} "
                f"class_min_label={primary_labels[min_idx]}"
            )
    return per_class.astype(np.float32)


def fuse_stack_with_pseudo_iter_rank(
    stack_probs_3d: np.ndarray,
    pseudo_probs_3d_list: list[np.ndarray | None],
    pseudo_w: np.ndarray,
    *,
    rank_eps: float,
    cfg: BaseCFG | None = None,
    primary_labels: list[str] | None = None,
    row_ids_2d: np.ndarray | None = None,
    weights_dir: Path | None = None,
    data_cache_dir: Path | None = None,
    log_fn: Callable[..., None] | None = None,
) -> np.ndarray:
    """Weighted percentile-rank blend with per-class pseudo masses; stack mass = ``1 - sum(pseudo_w_c)``."""
    base = np.asarray(stack_probs_3d, dtype=np.float32)
    nf, nw, nc = int(base.shape[0]), int(base.shape[1]), int(base.shape[2])
    n_iters = len(pseudo_probs_3d_list)
    w_2d = _normalize_pseudo_w_2d(pseudo_w, nc, n_iters)
    eps_v = float(np.clip(float(rank_eps), 1e-12, 0.49))
    rank_power = bool(cfg.stack.pseudo_iter_rank_power) if cfg is not None else False

    use_dynamic_seed = cfg is not None and bool(cfg.stack.pseudo_iter_dynamic_seed_spearman_enabled)
    class_corr: np.ndarray | None = None
    if use_dynamic_seed:
        if primary_labels is None:
            raise ValueError("dynamic pseudo-iter Spearman mode requires primary_labels")
        if weights_dir is None:
            raise ValueError("dynamic pseudo-iter Spearman mode requires weights_dir=PSEUDO_ITER_TRAIN_DIR")
        if data_cache_dir is None:
            raise ValueError("dynamic pseudo-iter Spearman mode requires data_cache_dir=DATA_CACHE_DIR")
        class_corr = compute_dynamic_iter_class_corr_from_weights_dir(
            cfg,
            primary_labels=primary_labels,
            weights_dir=Path(weights_dir),
            data_cache_dir=Path(data_cache_dir),
            rank_eps=eps_v,
            n_iters=n_iters,
            log_fn=log_fn,
        )
        if class_corr is None:
            if log_fn is not None:
                log_fn(
                    "[pseudo_iter infer] dynamic Spearman unavailable; fallback to static rank fusion "
                    f"(pseudo_iter_spearman_enabled={bool(cfg.stack.pseudo_iter_spearman_enabled)})"
                )
            use_dynamic_seed = False

    if use_dynamic_seed:
        iter_alpha = build_pseudo_iter_alpha_vector(cfg, n_iters=n_iters)
        iter_total_mass = float(np.sum(np.clip(iter_alpha, 0.0, 1.0)))
        iter_total_mass = float(np.clip(iter_total_mass, 0.0, 1.0))
        if iter_total_mass <= 1e-12:
            return np.clip(base, 0.0, 1.0).astype(np.float32, copy=False)
        iter_fused_3d = _fuse_iter_only_rank_weighted(
            pseudo_probs_3d_list,
            iter_alpha,
            rank_eps=eps_v,
            rank_power=rank_power,
        )
        if iter_fused_3d is None:
            if log_fn is not None:
                log_fn("[pseudo_iter infer] dynamic Spearman mode: no active iter inference outputs; stack unchanged")
            return np.clip(base, 0.0, 1.0).astype(np.float32, copy=False)
        corr_scale = apply_pseudo_iter_spearman_fusion_scale_vector(cfg, class_corr)
        iter_mass_vec = np.clip(iter_total_mass * corr_scale, 0.0, 1.0).astype(np.float32)
        stack_mass_vec = np.clip(1.0 - iter_mass_vec, 0.0, 1.0).astype(np.float32)
        iter_mass_vec, stack_mass_vec = apply_pseudo_class_alpha_per_class_masses(
            cfg,
            primary_labels,
            iter_mass_vec,
            stack_mass_vec,
        )
        if rank_power:
            flat_base = base.reshape(-1, nc).astype(np.float32, copy=False)
            flat_iter = iter_fused_3d.reshape(-1, nc).astype(np.float32, copy=False)
            n_samples = int(flat_base.shape[0])
            out_2d = np.zeros((n_samples, nc), dtype=np.float32)
            for c in range(nc):
                w_stack = float(stack_mass_vec[c])
                w_iter = float(iter_mass_vec[c])
                if w_iter <= 1e-12:
                    out_2d[:, c] = np.clip(flat_base[:, c], 0.0, 1.0).astype(np.float32)
                    continue
                if w_stack <= 1e-12:
                    out_2d[:, c] = np.clip(flat_iter[:, c], 0.0, 1.0).astype(np.float32)
                    continue
                out_2d[:, c] = _rank_power_fuse_sample_columns(
                    [flat_base[:, c], flat_iter[:, c]],
                    [w_stack, w_iter],
                    eps_v=eps_v,
                )
            out = out_2d.reshape(nf, nw, nc).astype(np.float32, copy=False)
        else:
            out = (
                stack_mass_vec.reshape(1, 1, nc) * base.astype(np.float32)
                + iter_mass_vec.reshape(1, 1, nc) * iter_fused_3d.astype(np.float32)
            ).astype(np.float32)
        if log_fn is not None:
            n_class_alpha = sum(
                1 for lab in primary_labels if str(lab).strip() in cfg.stack.pseudo_class_alpha
            )
            log_fn(
                "[pseudo_iter infer] dynamic Spearman mode enabled: "
                f"iter_total_mass={iter_total_mass:.4f} "
                f"iter_mass_mean={float(np.mean(iter_mass_vec)):.4f} "
                f"iter_mass_min={float(np.min(iter_mass_vec)):.4f} "
                f"iter_mass_max={float(np.max(iter_mass_vec)):.4f} "
                f"pseudo_class_alpha_overrides={n_class_alpha} "
                f"class_corr_source=PSEUDO_ITER_TRAIN_DIR/{cfg.stack.pseudo_iter_probs_template} "
                f"spearman_parabolic={bool(cfg.stack.pseudo_iter_spearman_enabled)} "
                f"rank_power={rank_power}"
            )
        return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

    return _fuse_stack_with_pseudo_iter_rank_static(
        base,
        pseudo_probs_3d_list,
        w_2d,
        eps_v=eps_v,
        rank_power=rank_power,
    )


def load_iter_model_meta(weights_path: Path) -> dict | None:
    """Load the companion JSON meta for a checkpoint; returns None if the file is absent.

    The meta file is saved by ``save_iter_model_meta`` during training and records
    critical config fields (disable_perch_logits, use_site_features, …) so that
    inference does not rely on the CFG baked into the currently-loaded training module.
    """
    p = Path(weights_path)
    meta_path = p.with_name(p.stem + ".meta.json")
    if not meta_path.is_file():
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


@torch.no_grad()
def infer_pseudo_iter_probs_3d_list(
    pack: PackedSet,
    *,
    weights_dir: Path,
    weights_template: str,
    pseudo_w: np.ndarray,
    n_classes: int,
    n_sites: int,
    n_families: int,
    class_to_family: list[int],
    perch_class_mapped: np.ndarray,
    device: torch.device,
    log_fn: Callable[..., None] | None = None,
) -> list[np.ndarray | None]:
    """Run ProtoSSM pseudo-iter students on ``pack``; None slots for inactive weights or missing checkpoints."""
    w_arr = np.asarray(pseudo_w, dtype=np.float32)
    n_iters = int(w_arr.shape[0]) if w_arr.ndim == 1 else int(w_arr.shape[0])
    w_2d = _normalize_pseudo_w_2d(pseudo_w, n_classes, n_iters)
    n_iters = int(w_2d.shape[0])
    out: list[np.ndarray | None] = [None] * n_iters
    batch_size = max(1, int(pseudo_iter_train.CFG.pseudo_iter.train_file_batch_size))

    for iter_idx in range(n_iters):
        if float(np.max(w_2d[iter_idx])) <= 1e-12:
            continue
        weights_path = Path(weights_dir) / str(weights_template).format(iter_idx=int(iter_idx))
        if not weights_path.is_file():
            if log_fn is not None:
                log_fn(f"[pseudo_iter infer] skip iter{iter_idx}: missing weights {weights_path}")
            continue

        # Load the critical-config snapshot saved alongside this checkpoint.
        # Fields found in the meta override the current CFG so that the model is
        # built and run with exactly the settings it was trained with.
        meta = load_iter_model_meta(weights_path)
        pi_overrides: dict = meta.get("pseudo_iter", {}) if meta is not None else {}

        # Temporarily patch pseudo_iter class attributes; restore them in the finally block.
        _pi_cls = pseudo_iter_train.CFG.pseudo_iter
        _saved: dict = {}
        for _k, _v in pi_overrides.items():
            if hasattr(_pi_cls, _k):
                _saved[_k] = getattr(_pi_cls, _k)
                setattr(_pi_cls, _k, _v)

        if log_fn is not None and meta is not None:
            log_fn(
                f"[pseudo_iter infer] iter{iter_idx}: loaded meta "
                + ", ".join(f"{k}={v}" for k, v in pi_overrides.items())
            )

        try:
            model = pseudo_iter_train.load_state_into_iter_model(
                weights_path,
                pack_tr=pack,
                n_classes=n_classes,
                n_sites=n_sites,
                n_families=n_families,
                class_to_family=class_to_family,
                perch_class_mapped=perch_class_mapped,
                cfg=pseudo_iter_train.CFG,
                iter_idx=iter_idx,
                device=device,
            )
            model.eval()
            n_p = int(pack.emb.shape[0])
            nw = int(pack.emb.shape[1])
            parts: list[np.ndarray] = []
            for start in range(0, n_p, batch_size):
                idx = np.arange(start, min(start + batch_size, n_p), dtype=np.int64)
                batch = pseudo_iter_train.tensor_batch(pack, idx, device)
                batch["site"] = pseudo_iter_train.clamp_site_ids_tensor(
                    batch["site"], int(model.site_emb.num_embeddings)
                )
                logits, _, _ = model(
                    batch["emb"],
                    batch["logits"],
                    batch["site"],
                    batch["hour"],
                    batch["year"],
                    batch["doy_sin"],
                    batch["doy_cos"],
                    None,
                )
                parts.append(torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32))
            flat = np.concatenate(parts, axis=0).reshape(n_p, nw, n_classes).astype(np.float32, copy=False)
            out[iter_idx] = flat
            if log_fn is not None:
                log_fn(f"[pseudo_iter infer] iter{iter_idx} probs from {weights_path.name}")
        finally:
            # Restore patched class attributes to avoid side-effects on later iters.
            for _k, _v in _saved.items():
                setattr(_pi_cls, _k, _v)

    return out


def resolve_pseudo_iter_n_sites(site_vocab: list[str], pack: PackedSet) -> int:
    """Site embedding rows large enough for ``pack`` and the global vocab."""
    return int(pseudo_iter_train.resolve_n_sites(site_vocab, pack))
