"""
Per-class SED fusion mass from aligned SSM + SED OOF (stacking-style rank HC, AUC objective).

Fusion inlet matches diagnostics / submit: SSM after temporal smooth + PostProcessMul (topn),
SED after ``sed_gaussian_sigma`` Gaussian on the window axis.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

from base_config import BaseCFG
from fold_data_prep import PackedSet
from model_utils import fast_auc
from post_process import apply_post_process_mul_probs_3d


def _ridgecv_window_mask_flat(
    masks: np.ndarray,
    *,
    n_files: int,
    n_windows: int,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Flatten packed masks for per-class sample selection."""
    m = np.asarray(masks, dtype=np.float64)
    n_flat = int(n_files) * int(n_windows)
    if m.ndim == 3 and int(m.shape[2]) == 1:
        window_mask_flat = m.reshape(n_flat)
        return window_mask_flat, None
    if m.ndim == 3 and int(m.shape[2]) == int(n_classes):
        return np.max(m.reshape(n_flat, n_classes), axis=1), m.reshape(n_flat, n_classes)
    raise ValueError(
        f"ridgecv unsupported train_pack.masks shape {m.shape}; "
        f"expected (n_files, n_windows, 1) or (..., n_classes={n_classes})"
    )


def resolve_ridgecv_primary_labels(
    ridgecv_class: list[str],
    primary_labels: list[str],
) -> set[str]:
    """Map ``ridgecv_class`` tokens to ``primary_label`` strings present in this run."""
    label_set = {str(lab).strip() for lab in primary_labels}
    out: set[str] = set()
    for tok in ridgecv_class:
        t = str(tok).strip()
        if t in label_set:
            out.add(t)
    return out


def apply_sed_gaussian_probs_3d(sed_probs_3d: np.ndarray, *, cfg: BaseCFG) -> np.ndarray:
    """Gaussian smooth SED window probabilities on axis=1 (inference-aligned)."""
    p_sed = np.asarray(sed_probs_3d, dtype=np.float32)
    sigma = float(cfg.stack.sed_gaussian_sigma)
    if sigma > 0.0:
        p_sed = gaussian_filter1d(p_sed, sigma=sigma, axis=1, mode="nearest").astype(
            np.float32, copy=False
        )
    return p_sed


def build_stack_fusion_inlet_probs_3d(
    prob_base: np.ndarray,
    sed_probs_3d_raw: np.ndarray,
    *,
    cfg: BaseCFG,
    primary_labels: list[str],
    taxonomy_df: "pd.DataFrame | None",
    masks_3d: np.ndarray,
    apply_cfg_temporal_prob_smooth_fn: Callable[..., np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Build trunk + SED tensors at stack-fusion inlet (same order as ``diag_utils`` / submit)."""
    use_proto = bool(cfg.use_proto)
    use_smooth = bool(cfg.use_temporal_prob_smooth) and use_proto
    p = np.asarray(prob_base, dtype=np.float32)
    if use_smooth:
        p = apply_cfg_temporal_prob_smooth_fn(
            p,
            primary_labels,
            taxonomy_df,
            cfg=cfg,
            masks_3d=masks_3d,
        ).astype(np.float32, copy=False)
    post_mul_mode = str(cfg.post_process_mul).strip().lower()
    use_post_mul = post_mul_mode != "none" and use_proto
    if use_post_mul:
        p = apply_post_process_mul_probs_3d(p, cfg=cfg, masks_3d=masks_3d).astype(
            np.float32, copy=False
        )
    p_sed = apply_sed_gaussian_probs_3d(sed_probs_3d_raw, cfg=cfg)
    return p, p_sed


def _percentile_rank_1d(p: np.ndarray, rank_eps: float) -> np.ndarray:
    """Percentile ranks in ``[0, 1]`` (average ties), aligned with pandas ``rank(pct=True)``."""
    x = np.clip(np.asarray(p, dtype=np.float64).reshape(-1), rank_eps, 1.0 - rank_eps)
    n = int(x.shape[0])
    if n <= 1:
        return np.zeros((n,), dtype=np.float64)
    r = rankdata(x, method="average")
    return (r - 1.0) / float(n - 1)


def _rank_fuse_ssm_sed_weighted(
    r_ssm: np.ndarray,
    r_sed: np.ndarray,
    w_sed: float,
) -> np.ndarray:
    """Weighted rank blend used when ``rank_power_mask[c]`` is false (SSM + SED only)."""
    w_sed_c = float(np.clip(w_sed, 0.0, 1.0))
    w_ssm_c = float(np.clip(1.0 - w_sed_c, 0.0, 1.0))
    w_arr = np.asarray([w_ssm_c, w_sed_c], dtype=np.float64)
    w_sum = float(w_arr.sum())
    if w_sum <= 1e-12:
        w_arr = np.asarray([0.5, 0.5], dtype=np.float64)
    else:
        w_arr = w_arr / w_sum
    return (w_arr[0] * r_ssm + w_arr[1] * r_sed).astype(np.float64, copy=False)


def _masked_binary_auc(y: np.ndarray, p: np.ndarray, sel: np.ndarray) -> float:
    """ROC-AUC on ``sel`` rows; returns ``nan`` when positives or negatives are absent."""
    y_m = np.asarray(y, dtype=np.float64).reshape(-1)[sel]
    p_m = np.asarray(p, dtype=np.float64).reshape(-1)[sel]
    if y_m.size < 2:
        return float("nan")
    if float(y_m.min()) == float(y_m.max()):
        return float("nan")
    return float(fast_auc(y_m, p_m))


def _hill_climb_w_sed_rank_auc(
    p_ssm_c: np.ndarray,
    p_sed_c: np.ndarray,
    y_c: np.ndarray,
    sel: np.ndarray,
    *,
    w_sed_max: float,
    rank_eps: float,
    n_iterations: int,
) -> tuple[float, float, dict[str, int | float | str]]:
    """Per-class stacking-style HC (``hill_climbing_ensemble``): greedy SSM vs SED rank picks.

    Each round tries adding SSM (idx 0) or SED (idx 1) to a running sum and scores the running
  mean ``current / (round + 1)`` with masked binary AUC. After ``n_iterations`` rounds,
    ``w_sed = sed_picks / n_iterations`` (then clipped to ``w_sed_max``).
    """
    r_ssm = _percentile_rank_1d(p_ssm_c[sel], rank_eps)
    r_sed = _percentile_rank_1d(p_sed_c[sel], rank_eps)
    y_sel = np.asarray(y_c, dtype=np.float64).reshape(-1)[sel]
    oof_proc = [r_ssm, r_sed]
    n_models = 2
    model_counts = np.zeros(n_models, dtype=np.int64)
    current = np.zeros_like(r_ssm, dtype=np.float64)
    all_true = np.ones((y_sel.shape[0],), dtype=bool)

    n_iters = max(int(n_iterations), 1)
    w_max = float(np.clip(w_sed_max, 0.0, 1.0))
    last_round_auc = float("nan")
    n_hc_eval = 0

    for i in range(n_iters):
        round_best_score = -1.0
        round_best_j = -1
        for j in range(n_models):
            n_hc_eval += 1
            temp_pred = current + oof_proc[j]
            blended = temp_pred / float(i + 1)
            sc = _masked_binary_auc(y_sel, blended, all_true)
            if np.isfinite(sc) and sc > round_best_score:
                round_best_score = float(sc)
                round_best_j = int(j)
        if round_best_j < 0:
            break
        model_counts[round_best_j] += 1
        current = current + oof_proc[round_best_j]
        last_round_auc = round_best_score

    w_sed_raw = float(model_counts[1]) / float(n_iters)
    w_sed = float(np.clip(w_sed_raw, 0.0, w_max))
    fused_final = _rank_fuse_ssm_sed_weighted(r_ssm, r_sed, w_sed)
    auc_at_weight = _masked_binary_auc(y_sel, fused_final, all_true)
    auc_best = float(auc_at_weight) if np.isfinite(auc_at_weight) else last_round_auc

    stats: dict[str, int | float | str] = {
        "hc_rounds": int(n_iters),
        "n_hc_eval": int(n_hc_eval),
        "sed_picks": int(model_counts[1]),
        "ssm_picks": int(model_counts[0]),
        "w_sed_raw": float(w_sed_raw),
        "auc_last_round": float(last_round_auc) if np.isfinite(last_round_auc) else float("nan"),
    }
    return w_sed, auc_best, stats


def _format_ridgecv_log_line(
    lab: str,
    *,
    w_sed: float,
    w_sed_max: float,
    n_sel: int,
    auc_best: float,
    hc_stats: dict[str, int | float | str],
) -> str:
    w_raw = float(hc_stats["w_sed_raw"])
    at_cap = int(w_sed >= float(w_sed_max) - 1e-6 and w_raw > float(w_sed_max) + 1e-6)
    return (
        f"[ridgecv] label={lab} w_sed={w_sed:.4f} w_sed_raw={w_raw:.4f} n={n_sel} auc={auc_best:.4f} "
        f"sed_picks={hc_stats['sed_picks']} "
        f"ssm_picks={hc_stats['ssm_picks']}"
    )


def log_ridgecv_fit_lines(
    log_lines: list[str],
    log_fn: Callable[..., None],
) -> None:
    """Emit deferred per-class HC lines (pipeline-order logging in diagnostics)."""
    for line in log_lines:
        log_fn(line)


def fit_ridgecv_sed_mass_ssm_sed(
    *,
    cfg: BaseCFG,
    train_pack: PackedSet,
    prob_ssm_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    primary_labels: list[str],
    taxonomy_df: "pd.DataFrame | None" = None,
    masks_3d: np.ndarray | None = None,
    log_fn: Callable[..., None] | None = None,
    log_lines_out: list[str] | None = None,
    inlet_already_prepared: bool = False,
) -> dict[str, float]:
    """Fit per-class ``w_sed`` via stacking-style rank HC (SSM vs SED) to maximize masked AUC.

    When ``inlet_already_prepared`` is False, ``prob_ssm_3d`` is treated as ``prob_base`` and
    this function applies temporal smooth + PostProcessMul + SED Gaussian internally.
    When True, ``prob_ssm_3d`` / ``sed_probs_3d`` must already match the stack fusion inlet.

    Deferred logging: pass ``log_lines_out=[]`` and ``log_fn=None``; call
    ``log_ridgecv_fit_lines`` after PostProcessMul in diagnostics.
    """
    ridgecv_tokens = cfg.stack.ridgecv_class
    if not ridgecv_tokens:
        return {}

    target_labels = resolve_ridgecv_primary_labels(ridgecv_tokens, primary_labels)
    if not target_labels:
        return {}

    eval_masks = train_pack.masks if masks_3d is None else masks_3d
    p_ssm = np.asarray(prob_ssm_3d, dtype=np.float64)
    p_sed = np.asarray(sed_probs_3d, dtype=np.float64)
    if not inlet_already_prepared:
        raise ValueError(
            "fit_ridgecv_sed_mass_ssm_sed: set inlet_already_prepared=True when passing "
            "tensors from build_stack_fusion_inlet_probs_3d"
        )

    labels = np.asarray(train_pack.labels, dtype=np.float64)
    if p_ssm.shape != p_sed.shape or p_ssm.shape != labels.shape:
        raise ValueError(
            f"ridgecv shape mismatch: ssm={p_ssm.shape} sed={p_sed.shape} labels={labels.shape}"
        )

    n_files, n_windows, n_classes = p_ssm.shape
    window_mask_flat, per_class_mask_flat = _ridgecv_window_mask_flat(
        train_pack.masks,
        n_files=n_files,
        n_windows=n_windows,
        n_classes=n_classes,
    )
    label_to_idx = {str(lab).strip(): i for i, lab in enumerate(primary_labels)}

    w_sed_max = float(np.clip(float(cfg.stack.ridgecv_w_sed_max), 0.0, 1.0))
    min_samples = int(cfg.stack.ridgecv_min_masked_samples)
    rank_eps = float(cfg.stack.rank_eps)
    n_iterations = int(cfg.stack.ridgecv_hc_iterations)

    fitted: dict[str, float] = {}
    p_ssm_flat = p_ssm.reshape(-1, n_classes)
    p_sed_flat = p_sed.reshape(-1, n_classes)
    y_flat = labels.reshape(-1, n_classes)

    for lab in sorted(target_labels):
        c = label_to_idx.get(lab)
        if c is None:
            continue
        if per_class_mask_flat is not None:
            sel = per_class_mask_flat[:, c] > 0.5
        else:
            sel = window_mask_flat > 0.5
        n_sel = int(sel.sum())
        if n_sel < min_samples:
            msg = f"[ridgecv] skip label={lab}: masked_samples={n_sel} < min={min_samples}"
            if log_fn is not None:
                log_fn(msg)
            if log_lines_out is not None:
                log_lines_out.append(msg)
            continue

        w_sed, auc_best, hc_stats = _hill_climb_w_sed_rank_auc(
            p_ssm_flat[:, c],
            p_sed_flat[:, c],
            y_flat[:, c],
            sel,
            w_sed_max=w_sed_max,
            rank_eps=rank_eps,
            n_iterations=n_iterations,
        )
        if not np.isfinite(auc_best):
            msg = f"[ridgecv] skip label={lab}: AUC undefined on masked rows (n={n_sel})"
            if log_fn is not None:
                log_fn(msg)
            if log_lines_out is not None:
                log_lines_out.append(msg)
            continue

        w_sed = float(np.clip(w_sed, 0.0, w_sed_max))
        fitted[lab] = w_sed
        line = _format_ridgecv_log_line(
            lab,
            w_sed=w_sed,
            w_sed_max=w_sed_max,
            n_sel=n_sel,
            auc_best=float(auc_best),
            hc_stats=hc_stats,
        )
        if log_fn is not None:
            log_fn(line)
        if log_lines_out is not None:
            log_lines_out.append(line)

    return fitted
