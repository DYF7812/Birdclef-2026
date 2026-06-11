from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from base_config import BaseCFG


def power_sharpen(pred: np.ndarray, alpha: float) -> np.ndarray:
    """Element-wise ``p ** alpha`` on probabilities in ``[0, 1]`` (``alpha == 1`` is a no-op)."""
    return np.power(np.clip(pred, 0.0, 1.0), float(alpha)).astype(np.float32)


def apply_power_sharpen_probs_3d(probs_3d: np.ndarray, *, alpha: float) -> np.ndarray:
    """Apply ``power_sharpen`` when ``alpha != 1.0``; preserves input shape."""
    a = float(alpha)
    if abs(a - 1.0) < 1e-12:
        return np.asarray(probs_3d, dtype=np.float32, copy=False)
    x = np.asarray(probs_3d, dtype=np.float32)
    sh = x.shape
    flat = power_sharpen(x.reshape(-1, sh[-1]), a)
    return flat.reshape(sh)


def build_per_taxon_temperature_vector(
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame | None,
    *,
    cfg: BaseCFG,
) -> np.ndarray | None:
    """Per-class logit divisors from taxonomy ``class_name`` (None when ``cfg.per_taxon_temperatures`` is off)."""
    if not cfg.per_taxon_temperatures:
        return None
    from bc2026_utils import _taxonomy_label_maps_for_stack

    class_name_by_label, _ = _taxonomy_label_maps_for_stack(taxonomy_df)
    texture_set = set(cfg.per_taxon_texture_taxa)
    default_cls = str(cfg.per_taxon_default_class_name)
    temps = np.ones(len(primary_labels), dtype=np.float32)
    for ci, label in enumerate(primary_labels):
        cls = str(class_name_by_label.get(str(label), default_cls) or default_cls)
        temps[ci] = (
            float(cfg.per_taxon_texture_temperature)
            if cls in texture_set
            else float(cfg.per_taxon_non_texture_temperature)
        )
    return temps


def apply_per_taxon_temperature_logits(
    logits: np.ndarray,
    per_class_temperatures: np.ndarray | None,
) -> np.ndarray:
    """Divide logits by per-class temperatures along the last axis."""
    if per_class_temperatures is None:
        return logits
    t = np.asarray(per_class_temperatures, dtype=np.float32).reshape(*(1,) * (logits.ndim - 1), -1)
    return logits / t


def apply_per_taxon_temperature_probs_3d(
    probs_3d: np.ndarray,
    per_class_temperatures: np.ndarray | None,
) -> np.ndarray:
    """Logit-space per-taxon temperature on probabilities, then sigmoid (notebook-aligned)."""
    if per_class_temperatures is None:
        return np.asarray(probs_3d, dtype=np.float32, copy=False)
    p = np.clip(np.asarray(probs_3d, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    z = (np.log(p) - np.log(1.0 - p)).astype(np.float32)
    z = apply_per_taxon_temperature_logits(z, per_class_temperatures)
    return (1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))).astype(np.float32)


def _family_alpha_by_column(
    primary_labels: list[str],
    class_name_by_label: dict[str, str],
    smooth_family_alpha: dict[str, float],
) -> tuple[np.ndarray, list[str]]:
    """Build per-class temporal smoothing alpha and family names from taxonomy mapping."""
    unknown_alpha = float(smooth_family_alpha.get("Unknown", 0.0))
    col_alpha: list[float] = []
    family_by_col: list[str] = []
    for lab in primary_labels:
        family = str(class_name_by_label.get(str(lab), "Unknown") or "Unknown")
        alpha = float(smooth_family_alpha.get(family, unknown_alpha))
        col_alpha.append(alpha)
        family_by_col.append(family)
    return np.asarray(col_alpha, dtype=np.float32), family_by_col


def _linear_temporal_neighbor_weights(
    n_rows: int,
    n_windows: int,
    m_bin: np.ndarray | None,
    *,
    boundary_align_interior: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-window prev/next weights for linear taxonomy temporal smooth."""
    if m_bin is None:
        prev_w = np.ones((n_rows, n_windows), dtype=np.float32)
        next_w = np.ones((n_rows, n_windows), dtype=np.float32)
        if boundary_align_interior:
            prev_w[:, 0] = 0.0
            next_w[:, -1] = 0.0
        return prev_w, next_w
    if boundary_align_interior:
        z = np.zeros((n_rows, 1), dtype=np.float32)
        prev_w = np.concatenate([z, m_bin[:, :-1]], axis=1)
        next_w = np.concatenate([m_bin[:, 1:], z], axis=1)
        return prev_w, next_w
    prev_w = np.concatenate([m_bin[:, :1], m_bin[:, :-1]], axis=1)
    next_w = np.concatenate([m_bin[:, 1:], m_bin[:, -1:]], axis=1)
    return prev_w, next_w


def _smooth_cols_fixed12_probs(
    probs_flat: np.ndarray,
    cols: np.ndarray,
    alpha_by_col: np.ndarray,
    n_windows: int,
    *,
    smooth_mask_mode: str,
    boundary_align_interior: bool = False,
    masks_3d: np.ndarray | None = None,
) -> np.ndarray:
    """Apply per-class linear neighbor smoothing along fixed windows."""
    if cols.size == 0:
        return probs_flat
    s = probs_flat.copy()
    n_cols = s.shape[1]
    if alpha_by_col.shape[0] != cols.size:
        raise ValueError(f"alpha_by_col width mismatch: got {alpha_by_col.shape[0]}, expected {cols.size}.")
    if np.max(alpha_by_col) <= 0.0:
        return probs_flat
    view = s.reshape(-1, n_windows, n_cols)
    n_rows = int(view.shape[0])
    x = view[:, :, cols]
    prev_x = np.concatenate([x[:, :1, :], x[:, :-1, :]], axis=1)
    next_x = np.concatenate([x[:, 1:, :], x[:, -1:, :]], axis=1)
    alpha = alpha_by_col.reshape(1, 1, -1).astype(np.float32, copy=False)
    mode = str(smooth_mask_mode).strip().lower()
    align = bool(boundary_align_interior)
    m_bin = None
    if masks_3d is not None and mode != "off":
        m_bin = (masks_3d.reshape(-1, n_windows) > 0.5).astype(np.float32)
    prev_w, next_w = _linear_temporal_neighbor_weights(
        n_rows, n_windows, m_bin, boundary_align_interior=align
    )
    neighbor_sum = prev_w + next_w
    denom = np.where(neighbor_sum > 0.0, neighbor_sum, 1.0).astype(np.float32)
    neighbor_avg = (prev_x * prev_w[:, :, None] + next_x * next_w[:, :, None]) / denom[:, :, None]
    has_neighbor = neighbor_sum > 0.0
    smoothed_mix = (1.0 - alpha) * x + alpha * neighbor_avg
    smoothed = np.where(has_neighbor[:, :, None], smoothed_mix, x)
    if m_bin is None:
        view[:, :, cols] = smoothed
        return s
    # Keep mask==0 windows unchanged to avoid updating unreliable windows.
    view[:, :, cols] = np.where(m_bin[:, :, None] > 0.5, smoothed, x)
    return s


def _smooth_events_fixed12_probs(
    probs_flat: np.ndarray,
    cols: np.ndarray,
    alpha_by_col: np.ndarray,
    n_windows: int,
    *,
    smooth_mask_mode: str,
    masks_3d: np.ndarray | None = None,
) -> np.ndarray:
    """Apply per-class local-max event smoothing to preserve short peaks."""
    if cols.size == 0:
        return probs_flat
    s = probs_flat.copy()
    n_cols = s.shape[1]
    n_files_view = int(s.reshape(-1, n_windows, n_cols).shape[0])
    if alpha_by_col.ndim == 1:
        if alpha_by_col.shape[0] != cols.size:
            raise ValueError(f"alpha_by_col width mismatch: got {alpha_by_col.shape[0]}, expected {cols.size}.")
        alpha = alpha_by_col.reshape(1, 1, -1).astype(np.float32, copy=False)
    elif alpha_by_col.ndim == 2:
        if alpha_by_col.shape != (n_files_view, cols.size):
            raise ValueError(
                f"alpha_by_col shape mismatch: got {alpha_by_col.shape}, expected ({n_files_view}, {cols.size})."
            )
        alpha = alpha_by_col.reshape(n_files_view, 1, -1).astype(np.float32, copy=False)
    else:
        raise ValueError(f"alpha_by_col must be 1d or 2d, got ndim={alpha_by_col.ndim}.")
    if np.max(alpha) <= 0.0:
        return probs_flat
    view = s.reshape(-1, n_windows, n_cols)
    x = view[:, :, cols]
    prev_x = np.concatenate([x[:, :1, :], x[:, :-1, :]], axis=1)
    next_x = np.concatenate([x[:, 1:, :], x[:, -1:, :]], axis=1)
    mode = str(smooth_mask_mode).strip().lower()
    if masks_3d is None or mode == "off":
        local_max = np.maximum(x, np.maximum(prev_x, next_x))
        view[:, :, cols] = (1.0 - alpha) * x + alpha * local_max
        return s
    m_bin = (masks_3d.reshape(-1, n_windows) > 0.5).astype(np.float32)
    prev_m_bin = np.concatenate([m_bin[:, :1], m_bin[:, :-1]], axis=1)
    next_m_bin = np.concatenate([m_bin[:, 1:], m_bin[:, -1:]], axis=1)
    prev_eff = np.where(prev_m_bin[:, :, None] > 0.5, prev_x, x)
    next_eff = np.where(next_m_bin[:, :, None] > 0.5, next_x, x)
    local_max = np.maximum(x, np.maximum(prev_eff, next_eff))
    smoothed = (1.0 - alpha) * x + alpha * local_max
    view[:, :, cols] = np.where(m_bin[:, :, None] > 0.5, smoothed, x)
    return s


def apply_taxonomy_temporal_prob_smooth(
    probs_3d: np.ndarray,
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame,
    *,
    cfg: Any,
    masks_3d: np.ndarray | None = None,
) -> np.ndarray:
    """Apply taxonomy-family temporal smoothing on (n_files, n_windows, C) probabilities."""
    cn_map = (
        taxonomy_df.assign(primary_label=taxonomy_df["primary_label"].astype(str))
        .set_index("primary_label")["class_name"]
        .astype(str)
        .to_dict()
    )
    alpha_by_col, family_by_col = _family_alpha_by_column(
        primary_labels, cn_map, dict(cfg.smooth_family_alpha)
    )
    event_families = {str(x) for x in tuple(getattr(cfg, "smooth_family_event", tuple()))}
    idx_event = np.asarray([i for i, fam in enumerate(family_by_col) if fam in event_families], dtype=np.int64)
    idx_linear = np.asarray([i for i, fam in enumerate(family_by_col) if fam not in event_families], dtype=np.int64)
    n_files, nw, nc = probs_3d.shape
    flat = probs_3d.reshape(-1, nc)
    flat = _smooth_cols_fixed12_probs(
        flat,
        idx_linear,
        alpha_by_col[idx_linear] if idx_linear.size > 0 else np.zeros((0,), dtype=np.float32),
        nw,
        smooth_mask_mode=str(cfg.smooth_mask_mode),
        boundary_align_interior=bool(cfg.smooth_linear_boundary_align_interior),
        masks_3d=masks_3d,
    )
    flat = _smooth_events_fixed12_probs(
        flat,
        idx_event,
        alpha_by_col[idx_event] if idx_event.size > 0 else np.zeros((0,), dtype=np.float32),
        nw,
        smooth_mask_mode=str(cfg.smooth_mask_mode),
        masks_3d=masks_3d,
    )
    return flat.reshape(n_files, nw, nc)


def _apply_confidence_linear_on_view_cols(
    view: np.ndarray,
    cols: np.ndarray,
    alpha_fc: np.ndarray,
    *,
    smooth_mask_mode: str,
    masks_3d: np.ndarray | None,
    boundary_align_interior: bool,
) -> None:
    """In-place linear neighbor smooth with per-file alpha; same boundary weights as fixed-alpha path."""
    if cols.size == 0:
        return
    n_files, n_windows, _nc = view.shape
    if alpha_fc.shape != (n_files, cols.size):
        raise ValueError(f"alpha_fc shape mismatch: got {alpha_fc.shape}, expected ({n_files}, {cols.size}).")
    x_cols = view[:, :, cols]
    mode = str(smooth_mask_mode).strip().lower()
    m_bin = None
    if masks_3d is not None and mode != "off":
        if masks_3d.ndim == 3:
            m_bin = (masks_3d[:, :, 0] > 0.5).astype(np.float32)
        else:
            m_bin = (masks_3d > 0.5).astype(np.float32)
    prev_x = np.concatenate([x_cols[:, :1, :], x_cols[:, :-1, :]], axis=1)
    next_x = np.concatenate([x_cols[:, 1:, :], x_cols[:, -1:, :]], axis=1)
    prev_w, next_w = _linear_temporal_neighbor_weights(
        n_files,
        n_windows,
        m_bin,
        boundary_align_interior=bool(boundary_align_interior),
    )
    neighbor_sum = prev_w + next_w
    denom = np.where(neighbor_sum > 0.0, neighbor_sum, 1.0).astype(np.float32)
    neighbor_avg = (prev_x * prev_w[:, :, None] + next_x * next_w[:, :, None]) / denom[:, :, None]
    has_neighbor = neighbor_sum > 0.0
    alpha = alpha_fc.reshape(n_files, 1, cols.size).astype(np.float32, copy=False)
    smoothed_mix = (1.0 - alpha) * x_cols + alpha * neighbor_avg
    smoothed = np.where(has_neighbor[:, :, None], smoothed_mix, x_cols)
    if m_bin is None:
        view[:, :, cols] = smoothed
        return
    view[:, :, cols] = np.where(m_bin[:, :, None] > 0.5, smoothed, x_cols)


def _alpha_gated_by_file_class_confidence(
    alpha_by_col: np.ndarray,
    file_class_conf: np.ndarray,
    *,
    invert_gate: bool,
) -> np.ndarray:
    """Per-file gated alpha (n_files, n_classes); never exceeds ``smooth_family_alpha`` per class."""
    base = alpha_by_col.reshape(1, -1).astype(np.float32)
    if invert_gate:
        return base * file_class_conf
    return base * (1.0 - file_class_conf)


def apply_cfg_temporal_prob_smooth_3d(
    probs_3d: np.ndarray,
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame,
    *,
    cfg: BaseCFG,
    masks_3d: np.ndarray | None = None,
) -> np.ndarray:
    """Single temporal-smooth pass when ``use_temporal_prob_smooth`` (event vs linear split; per-branch confidence)."""
    if not bool(cfg.use_temporal_prob_smooth):
        return np.asarray(probs_3d, dtype=np.float32, copy=False)

    cn_map = (
        taxonomy_df.assign(primary_label=taxonomy_df["primary_label"].astype(str))
        .set_index("primary_label")["class_name"]
        .astype(str)
        .to_dict()
    )
    alpha_by_col, family_by_col = _family_alpha_by_column(
        primary_labels, cn_map, dict(cfg.smooth_family_alpha)
    )
    if np.max(alpha_by_col) <= 0.0:
        return np.asarray(probs_3d, dtype=np.float32, copy=False)

    event_families = {str(x) for x in tuple(cfg.smooth_family_event)}
    idx_event = np.asarray([i for i, fam in enumerate(family_by_col) if fam in event_families], dtype=np.int64)
    idx_linear = np.asarray([i for i, fam in enumerate(family_by_col) if fam not in event_families], dtype=np.int64)

    view = np.asarray(probs_3d, dtype=np.float32, copy=True)
    n_files, n_windows, nc = view.shape
    mask_mode = str(cfg.smooth_mask_mode)
    conf_event = bool(cfg.use_confidence_adaptive_event)
    conf_linear = bool(cfg.use_confidence_adaptive_linear)
    file_class_conf = None
    if conf_event or conf_linear:
        file_class_conf = view.max(axis=1).astype(np.float32)

    if idx_linear.size > 0:
        if conf_linear:
            alpha_lin = _alpha_gated_by_file_class_confidence(
                alpha_by_col[idx_linear],
                file_class_conf[:, idx_linear],
                invert_gate=bool(cfg.confidence_adaptive_linear_invert_gate),
            )
            _apply_confidence_linear_on_view_cols(
                view,
                idx_linear,
                alpha_lin,
                smooth_mask_mode=mask_mode,
                masks_3d=masks_3d,
                boundary_align_interior=bool(cfg.smooth_linear_boundary_align_interior),
            )
        else:
            flat = view.reshape(-1, nc)
            flat = _smooth_cols_fixed12_probs(
                flat,
                idx_linear,
                alpha_by_col[idx_linear],
                n_windows,
                smooth_mask_mode=mask_mode,
                boundary_align_interior=bool(cfg.smooth_linear_boundary_align_interior),
                masks_3d=masks_3d,
            )
            view = flat.reshape(n_files, n_windows, nc)

    if idx_event.size > 0:
        flat = view.reshape(-1, nc)
        if conf_event:
            alpha_evt = _alpha_gated_by_file_class_confidence(
                alpha_by_col[idx_event],
                file_class_conf[:, idx_event],
                invert_gate=False,
            )
        else:
            alpha_evt = alpha_by_col[idx_event]
        flat = _smooth_events_fixed12_probs(
            flat,
            idx_event,
            alpha_evt,
            n_windows,
            smooth_mask_mode=mask_mode,
            masks_3d=masks_3d,
        )
        view = flat.reshape(n_files, n_windows, nc)
    return view


def _apply_file_level_class_mul_probs_3d(
    probs_3d: np.ndarray,
    *,
    mode: str,
    topn: int,
    mul_power: float,
    masks_3d: np.ndarray | None,
    cfg_label: str,
) -> np.ndarray:
    """Per-file masked global or Top-N mean scale per class; multiply slice probs then clip."""
    p = probs_3d.astype(np.float32)
    mode_norm = str(mode).strip().lower()
    if mode_norm == "none":
        return p
    if masks_3d is None:
        raise ValueError(
            f"masks_3d is required for {cfg_label} in {{'global', 'topn'}} "
            "because mask==0 slices must be excluded from statistics."
        )
    if masks_3d.ndim == 3:
        m_base = masks_3d[:, :, 0]
    elif masks_3d.ndim == 2:
        m_base = masks_3d
    else:
        raise ValueError(f"Unexpected masks_3d.ndim={masks_3d.ndim}, expected 2 or 3.")
    m_bin = (m_base > 0.5).astype(np.float32)
    m_count = np.sum(m_bin, axis=1, keepdims=True).astype(np.float32)
    m_denom = np.maximum(m_count, 1.0)
    power = float(mul_power)
    if mode_norm == "global":
        global_mean = (np.sum(p * m_bin[:, :, None], axis=1, keepdims=True) / m_denom[:, :, None]).astype(
            np.float32
        )
        global_mean = np.power(global_mean, power).astype(np.float32)
        out = np.clip(p * global_mean, 0.0, 1.0).astype(np.float32)
        return np.where(m_bin[:, :, None] > 0.5, out, p).astype(np.float32)
    if mode_norm == "topn":
        n_windows = int(p.shape[1])
        effective_max_topn = int(max(1, min(int(np.max(m_count)), n_windows)))
        topn_eff = int(max(1, min(int(topn), effective_max_topn)))
        masked_for_topn = np.where(m_bin[:, :, None] > 0.5, p, -1.0).astype(np.float32)
        topn_vals = np.partition(masked_for_topn, kth=n_windows - topn_eff, axis=1)[:, -topn_eff:, :]
        topn_mean = np.mean(topn_vals, axis=1, keepdims=True).astype(np.float32)
        topn_mean = np.power(topn_mean, power).astype(np.float32)
        out = np.clip(p * topn_mean, 0.0, 1.0).astype(np.float32)
        return np.where(m_bin[:, :, None] > 0.5, out, p).astype(np.float32)
    raise ValueError(
        f"Unsupported {cfg_label}={mode!r}. Expected one of: none, global, topn."
    )


def apply_post_process_mul_probs_3d(
    probs_3d: np.ndarray,
    *,
    cfg: BaseCFG,
    masks_3d: np.ndarray | None,
) -> np.ndarray:
    """Apply ``post_process_mul`` on the Proto trunk (pre stack rank fusion)."""
    return _apply_file_level_class_mul_probs_3d(
        probs_3d,
        mode=str(cfg.post_process_mul),
        topn=int(cfg.post_process_mul_topn),
        mul_power=float(cfg.post_process_mul_power),
        masks_3d=masks_3d,
        cfg_label="post_process_mul",
    )


def apply_rank_power_mul_probs_3d(
    probs_3d: np.ndarray,
    *,
    cfg: BaseCFG,
    masks_3d: np.ndarray | None,
) -> np.ndarray:
    """Apply ``rank_power_mul`` after stack fusion and optional ``power_alpha``."""
    return _apply_file_level_class_mul_probs_3d(
        probs_3d,
        mode=str(cfg.rank_power_mul),
        topn=int(cfg.rank_power_mul_topn),
        mul_power=float(cfg.rank_power_mul_power),
        masks_3d=masks_3d,
        cfg_label="rank_power_mul",
    )


def build_stack_trunk_stage3_plain_3d(
    oof_final_probs: np.ndarray,
    *,
    fused_3d: np.ndarray,
    cfg: BaseCFG,
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame | None,
    masks_3d: np.ndarray,
) -> np.ndarray:
    """Proto trunk after temporal smooth and ``post_process_mul`` (pre CAB/SED stack fusion).

    Matches the inlet used for RidgeCV and OOF ``[SSM + SED]`` diagnostics.
    """

    use_proto = bool(cfg.use_proto)
    res_enabled = bool(cfg.residual_ssm.enabled) and use_proto
    prob_base = (
        np.asarray(oof_final_probs, dtype=np.float32)
        if res_enabled
        else np.asarray(fused_3d, dtype=np.float32)
    )
    prob = prob_base
    if use_proto and bool(cfg.use_temporal_prob_smooth):
        prob = apply_cfg_temporal_prob_smooth_3d(
            prob,
            list(primary_labels),
            taxonomy_df,
            cfg=cfg,
            masks_3d=masks_3d,
        )
    post_mul_mode = str(cfg.post_process_mul).strip().lower()
    use_post_mul = post_mul_mode != "none" and use_proto
    if use_post_mul:
        prob = apply_post_process_mul_probs_3d(prob, cfg=cfg, masks_3d=masks_3d)
    return np.asarray(prob, dtype=np.float32)


def apply_final_postprocess(
    probs_3d: np.ndarray,
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame,
    *,
    cfg: BaseCFG,
    masks_3d: np.ndarray | None = None,
) -> np.ndarray:
    """Apply temporal smooth (when enabled), then ``post_process_mul`` on the Proto trunk.

    Multiplier always runs here in probability space, before stack rank fusion.
    """
    p = apply_cfg_temporal_prob_smooth_3d(
        probs_3d,
        primary_labels,
        taxonomy_df,
        cfg=cfg,
        masks_3d=masks_3d,
    ).astype(np.float32)
    return apply_post_process_mul_probs_3d(p, cfg=cfg, masks_3d=masks_3d)


def apply_sonotype_mirror_probs_3d(
    probs_3d: np.ndarray,
    primary_labels: list[str],
    mirror_pairs: tuple[tuple[str, ...], ...],
    *,
    top_k: int = 3,
) -> np.ndarray:
    """Max-pool class probabilities within each sonotype mirror group (per file/window).

    For every inner tuple of labels present in ``primary_labels``, each (file, window) slice
    sets all those class columns to the max probability among the tuple on that slice.
    Labels missing from ``primary_labels`` are skipped; groups with fewer than two hits are ignored.
    """
    if not mirror_pairs:
        return probs_3d
    col_to_idx: dict[str, int] = {str(lab): i for i, lab in enumerate(primary_labels)}
    idx_groups: list[tuple[float, np.ndarray]] = []
    for group in mirror_pairs:
        if len(group) == 2 and isinstance(group[0], (float, int)) and isinstance(group[1], tuple):
            conf = float(group[0])
            labels = group[1]
        else:
            conf = 1.0
            labels = group
        valid_idx = [col_to_idx[str(s)] for s in labels if str(s) in col_to_idx]
        if len(valid_idx) >= 2:
            idx_groups.append((conf, np.asarray(valid_idx, dtype=np.intp)))
    if not idx_groups:
        return probs_3d
    out = np.array(probs_3d, dtype=np.float32, copy=True)
    nw = int(out.shape[1])
    k = min(int(top_k), nw)
    for conf, idx_arr in idx_groups:
        slice_orig = out[..., idx_arr]
        group_max_orig = slice_orig.max(axis=-1, keepdims=True)
        infection_source = group_max_orig
        if k > 0:
            top_k_mean = np.sort(group_max_orig, axis=1)[:, -k:, :].mean(axis=1, keepdims=True)
            infection_source = np.minimum(group_max_orig, top_k_mean).astype(np.float32, copy=False)
        is_max = (slice_orig == group_max_orig)
        follower_target = np.maximum(slice_orig, infection_source * conf).astype(np.float32, copy=False)
        out[..., idx_arr] = np.where(is_max, slice_orig, follower_target)
    return out


def apply_sonotype_imply_probs_3d(
    probs_3d: np.ndarray,
    primary_labels: list[str],
    imply_pairs: tuple[tuple[str, ...], ...],
    *,
    top_k: int = 3,
) -> np.ndarray:
    """Raise follower class probabilities to at least the leader on each (file, window) slice.

    Each inner tuple is ``(leader, follower, ...)``. Only the leader column sets the floor for
    every following label; follower columns never update the leader (one-way implication).
    Groups with fewer than two labels present in ``primary_labels`` are skipped.
    """
    if not imply_pairs:
        return probs_3d
    col_to_idx: dict[str, int] = {str(lab): i for i, lab in enumerate(primary_labels)}
    leader_follower_groups: list[tuple[float, int, list[int]]] = []
    for group in imply_pairs:
        if len(group) == 2 and isinstance(group[0], (float, int)) and isinstance(group[1], tuple):
            conf = float(group[0])
            labels = group[1]
        else:
            conf = 1.0
            labels = group
        if len(labels) < 2:
            continue
        leader_s = str(labels[0])
        if leader_s not in col_to_idx:
            continue
        follower_idx = [col_to_idx[str(s)] for s in labels[1:] if str(s) in col_to_idx]
        if follower_idx:
            leader_follower_groups.append((conf, col_to_idx[leader_s], follower_idx))
    if not leader_follower_groups:
        return probs_3d
    out = np.array(probs_3d, dtype=np.float32, copy=True)
    nw = int(out.shape[1])
    k = min(int(top_k), nw)
    for conf, leader_idx, follower_idx in leader_follower_groups:
        leader_orig = out[..., leader_idx : leader_idx + 1].astype(np.float32, copy=False)
        infection_source = leader_orig
        if k > 0:
            top_k_mean = np.sort(leader_orig, axis=1)[:, -k:, :].mean(axis=1, keepdims=True)
            infection_source = np.minimum(leader_orig, top_k_mean).astype(np.float32, copy=False)
        for f_idx in follower_idx:
            out[..., f_idx] = np.maximum(out[..., f_idx], infection_source[..., 0] * conf).astype(np.float32, copy=False)
    return out


def _build_tax_smoothing_multi_member_index_groups(
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame,
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Map genus and class_name buckets to class column indices (multi-member groups only)."""
    from bc2026_utils import _scientific_to_genus

    species_to_genus: dict[str, str] = {}
    species_to_class: dict[str, str] = {}
    for _, row in taxonomy_df.iterrows():
        label = str(row["primary_label"])
        sci = str(row.get("scientific_name", ""))
        cls = str(row.get("class_name", ""))
        genus = _scientific_to_genus(sci) if sci else label
        species_to_genus[label] = genus
        species_to_class[label] = cls

    genus_groups: dict[str, list[int]] = {}
    class_groups: dict[str, list[int]] = {}
    for ci, col in enumerate(primary_labels):
        genus_key = species_to_genus.get(col, col)
        class_key = species_to_class.get(col, "")
        genus_groups.setdefault(genus_key, []).append(ci)
        if class_key:
            class_groups.setdefault(class_key, []).append(ci)

    multi_genus = {g: members for g, members in genus_groups.items() if len(members) > 1}
    multi_class = {cl: members for cl, members in class_groups.items() if len(members) > 1}
    return multi_genus, multi_class


def apply_tax_hierarchical_smoothing_probs_3d(
    probs_3d: np.ndarray,
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame | None,
    *,
    genus_alpha: float,
    class_alpha: float,
) -> np.ndarray:
    """Blend each slice toward genus/class sibling means (v221 TAX_SMOOTHING_POSTPROC logic)."""
    if taxonomy_df is None or taxonomy_df.empty:
        return np.asarray(probs_3d, dtype=np.float32, copy=False)

    multi_genus, multi_class = _build_tax_smoothing_multi_member_index_groups(
        primary_labels, taxonomy_df
    )
    x = np.asarray(probs_3d, dtype=np.float32).copy()
    sh = x.shape
    flat = x.reshape(-1, sh[-1])

    alpha_genus = float(genus_alpha)
    for members in multi_genus.values():
        idx = np.asarray(members, dtype=np.intp)
        genus_mean = flat[:, idx].mean(axis=1, keepdims=True)
        flat[:, idx] = (1.0 - alpha_genus) * flat[:, idx] + alpha_genus * genus_mean

    alpha_class = float(class_alpha)
    for members in multi_class.values():
        idx = np.asarray(members, dtype=np.intp)
        class_mean = flat[:, idx].mean(axis=1, keepdims=True)
        flat[:, idx] = (1.0 - alpha_class) * flat[:, idx] + alpha_class * class_mean

    return flat.reshape(sh).astype(np.float32, copy=False)


def apply_cfg_tax_smoothing_probs_3d(
    probs_3d: np.ndarray,
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame | None,
    *,
    cfg: BaseCFG,
) -> np.ndarray:
    """Apply hierarchical taxonomy smoothing when ``cfg.tax_smoothing_enable`` is True."""
    if not bool(cfg.tax_smoothing_enable):
        return np.asarray(probs_3d, dtype=np.float32, copy=False)
    return apply_tax_hierarchical_smoothing_probs_3d(
        probs_3d,
        primary_labels,
        taxonomy_df,
        genus_alpha=float(cfg.tax_smoothing_genus_alpha),
        class_alpha=float(cfg.tax_smoothing_class_alpha),
    )


def _pct_rank_axis0_f32(x_2d: np.ndarray) -> np.ndarray:
    """Column-wise percentile ranks in [0, 1], matching ``pandas.DataFrame.rank(axis=0, pct=True)``."""

    return pd.DataFrame(np.asarray(x_2d, dtype=np.float32)).rank(axis=0, pct=True).to_numpy(np.float32)


def _pct_rank_axis1_f32(x_2d: np.ndarray) -> np.ndarray:
    """Row-wise percentile ranks in [0, 1], matching ``pandas.DataFrame.rank(axis=1, pct=True)``."""

    return pd.DataFrame(np.asarray(x_2d, dtype=np.float32)).rank(axis=1, pct=True).to_numpy(np.float32)


def _tax_smooth_to_prob_space(
    probs_3d: np.ndarray,
    proto_probs_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    *,
    w_ssm: float,
    w_sed: float,
) -> np.ndarray:
    """Pre-step for prob-mode tax smoothing: rank-normalise input, then quantile-map to prob space.

    Column-wise percentile-ranks the (potentially rank-power-distorted) ``probs_3d`` and maps
    each column's ranks back to a probability distribution via linear quantile interpolation
    through the SSM×w_ssm + SED×w_sed linear blend reference (``lin_f``).
    Returns a 3-D array with the same shape as ``probs_3d`` in the recovered probability space.
    Call ``_tax_smooth_to_rank_space`` on the output after smoothing to restore rank-space values.
    """
    fused = np.asarray(probs_3d, dtype=np.float32)
    proto = np.asarray(proto_probs_3d, dtype=np.float32)
    sed = np.asarray(sed_probs_3d, dtype=np.float32)

    sh = fused.shape
    n_rows = int(sh[0]) * int(sh[1]) if fused.ndim == 3 else int(sh[0])
    nc = int(sh[-1])

    fused_f = fused.reshape(n_rows, nc)
    proto_f = np.clip(proto.reshape(n_rows, nc), 0.0, 1.0).astype(np.float32, copy=False)
    sed_f = np.clip(sed.reshape(n_rows, nc), 0.0, 1.0).astype(np.float32, copy=False)

    # Column-wise rank-normalise the distorted fused input to [0, 1].
    normalised_rank = _pct_rank_axis0_f32(fused_f)

    # Build probability reference: SSM + SED linear blend.
    w_sum = float(w_ssm) + float(w_sed)
    if w_sum <= 0.0:
        w_sum = 1.0
    lin_f = np.clip(
        (float(w_ssm) * proto_f + float(w_sed) * sed_f) / w_sum, 0.0, 1.0
    ).astype(np.float32, copy=False)

    # Quantile-map each column's normalised rank back to probability space via lin_f.
    prob_recovered = np.empty_like(fused_f, dtype=np.float32)
    for c in range(nc):
        ref_sorted = np.sort(lin_f[:, c])
        prob_recovered[:, c] = _map_unit_quantiles_through_sorted_reference(
            ref_sorted, normalised_rank[:, c]
        )

    return prob_recovered.reshape(sh).astype(np.float32, copy=False)


def _tax_smooth_to_rank_space(smoothed_probs_3d: np.ndarray) -> np.ndarray:
    """Post-step for prob-mode tax smoothing: column-wise rank-normalise back to [0, 1] rank space.

    Applies ``_pct_rank_axis0_f32`` to the flattened result from taxonomy smoothing in probability
    space, and reshapes to the original 3-D shape.  The output is ready for downstream rank-space
    operations (e.g. row-wise suppression/enhancement).
    """
    arr = np.asarray(smoothed_probs_3d, dtype=np.float32)
    sh = arr.shape
    n_rows = int(sh[0]) * int(sh[1]) if arr.ndim == 3 else int(sh[0])
    nc = int(sh[-1])
    out_rank = _pct_rank_axis0_f32(arr.reshape(n_rows, nc))
    return out_rank.reshape(sh).astype(np.float32, copy=False)


def _submit_row_wise_reference_flat(
    fused_probs_3d: np.ndarray,
    proto_probs_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    *,
    w_ssm: float,
    w_sed: float,
) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared fused / linear-blend flats and percentile ranks for row-wise post-process."""

    fused = np.asarray(fused_probs_3d, dtype=np.float32)
    proto = np.asarray(proto_probs_3d, dtype=np.float32)
    sed = np.asarray(sed_probs_3d, dtype=np.float32)
    if fused.shape != proto.shape or fused.shape != sed.shape:
        raise ValueError(
            f"Shape mismatch for submit row-wise post-process: fused={fused.shape}, "
            f"proto={proto.shape}, sed={sed.shape}"
        )
    n_p, nw, nc = int(fused.shape[0]), int(fused.shape[1]), int(fused.shape[2])
    fused_f = fused.reshape(-1, nc)
    class_ranks = _pct_rank_axis0_f32(fused_f)

    w_sum = float(w_ssm) + float(w_sed)
    if w_sum <= 0.0:
        raise ValueError("w_ssm + w_sed must be > 0 for row-wise post-process.")
    lin_f = np.clip(
        (float(w_ssm) * proto.reshape(-1, nc) + float(w_sed) * sed.reshape(-1, nc)) / w_sum,
        0.0,
        1.0,
    ).astype(np.float32, copy=False)
    row_ranks = _pct_rank_axis1_f32(lin_f)
    return n_p, nw, nc, fused_f, lin_f, class_ranks, row_ranks


def row_wise_adaptive_class_gates_enabled(cfg: BaseCFG) -> bool:
    """True when ``row_wise_gate_lo < row_wise_gate_hi`` (per-class C1/E1); else scalar ``gate_lo`` / ``enhance_gate_lo``."""
    return float(cfg.row_wise_gate_lo) < float(cfg.row_wise_gate_hi)


# Concave rarity remap for C1: gate rises slowly near gate_lo (common) and steepens toward gate_hi (rare).
_ROW_WISE_GATE_CURVE_POWER: float = 2.0


def _row_wise_map_p_mean_to_factor(p_mean: np.ndarray) -> np.ndarray:
    """Linearly map per-class column means to [1.0, 2.0]; return 1.0 when degenerate."""
    v = np.asarray(p_mean, dtype=np.float64).reshape(-1)
    lo = float(np.min(v))
    hi = float(np.max(v))
    if hi <= lo:
        return np.ones_like(v, dtype=np.float64)
    return 1.0 + (v - lo) / (hi - lo)


def _row_wise_norm_score_to_unit(score: np.ndarray) -> np.ndarray:
    """Min-max score to [0, 1]; 1 = most common (highest score), 0 = rarest."""
    v = np.asarray(score, dtype=np.float64).reshape(-1)
    lo = float(np.min(v))
    hi = float(np.max(v))
    if hi <= lo:
        return np.full_like(v, 0.5, dtype=np.float64)
    return (v - lo) / (hi - lo)


def _row_wise_score_unit_to_gate_sup(
    score_unit: np.ndarray,
    gate_lo: float,
    gate_hi: float,
    *,
    curve_power: float = _ROW_WISE_GATE_CURVE_POWER,
) -> np.ndarray:
    """Map normalized score to per-class C1 gate (common -> gate_lo, rare -> gate_hi)."""
    t = np.asarray(score_unit, dtype=np.float64).reshape(-1)
    rarity = 1.0 - t
    return np.float64(gate_lo) + np.power(rarity, float(curve_power)) * np.float64(gate_hi - gate_lo)


def _row_wise_class_perc_broadcast(class_perc: float | np.ndarray, n_classes: int) -> np.ndarray:
    """Broadcast scalar or per-class C1/E1 tail thresholds to shape ``(n_classes,)``."""
    cp = np.asarray(class_perc, dtype=np.float32).reshape(-1)
    if cp.size == 1:
        return np.full((int(n_classes),), float(cp[0]), dtype=np.float32)
    if cp.size != int(n_classes):
        raise ValueError(f"class_perc length {cp.size} != n_classes {n_classes}")
    return cp.astype(np.float32, copy=False)


def build_row_wise_adaptive_class_thresholds(
    fused_probs_3d: np.ndarray,
    *,
    ss_positive_windows: np.ndarray,
    train_files: np.ndarray,
    primary_labels: list[str],
    cfg: BaseCFG,
    class_group: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build per-class suppress (C1) and enhance (E1 tail) thresholds (docs/row_wise.md §8)."""
    fused_f = np.asarray(fused_probs_3d, dtype=np.float32).reshape(-1, int(fused_probs_3d.shape[-1]))
    nc = int(fused_f.shape[1])
    gate_lo = float(cfg.row_wise_gate_lo)
    gate_hi = float(cfg.row_wise_gate_hi)
    enh_lo = float(cfg.row_wise_enhance_gate_lo)
    enh_hi = float(cfg.row_wise_enhance_gate_hi)

    ss_win = np.asarray(ss_positive_windows, dtype=np.float64).reshape(-1)
    if ss_win.shape[0] != nc:
        raise ValueError(f"ss_positive_windows length {ss_win.shape[0]} != n_classes {nc}")
    train_f = np.asarray(train_files, dtype=np.float64).reshape(-1)
    if train_f.shape[0] != nc:
        raise ValueError(f"train_files length {train_f.shape[0]} != n_classes {nc}")

    ss_sum = max(float(ss_win.sum()), 1.0)
    train_sum = max(float(train_f.sum()), 1.0)
    richness = 2.0 * (ss_win / ss_sum) + (train_f / train_sum)

    p_mean = fused_f.mean(axis=0).astype(np.float64, copy=False)
    p_factor = _row_wise_map_p_mean_to_factor(p_mean)
    score = richness * p_factor
    score_unit = _row_wise_norm_score_to_unit(score)

    gate_sup = _row_wise_score_unit_to_gate_sup(score_unit, gate_lo, gate_hi).astype(np.float32, copy=False)
    # E1 tail: invert C1 position in [gate_lo, gate_hi] — common (low Gate_sup) -> wide band (enh_hi),
    # rare (high Gate_sup) -> narrow band (enh_lo). Do not reuse score_unit linearly (same direction as gate_norm).
    gate_span = float(gate_hi - gate_lo)
    if gate_span > 0.0:
        gate_norm = np.clip(
            (gate_sup.astype(np.float64) - np.float64(gate_lo)) / np.float64(gate_span),
            0.0,
            1.0,
        )
        enhance_unit = 1.0 - gate_norm
    else:
        enhance_unit = np.full((nc,), 0.5, dtype=np.float64)
    enhance_perc = (enh_lo + enhance_unit * (enh_hi - enh_lo)).astype(np.float32, copy=False)

    labels = list(primary_labels)
    if len(labels) != nc:
        labels = [str(i) for i in range(nc)]

    groups = np.asarray(class_group, dtype=object).reshape(-1) if class_group is not None else None
    if groups is not None and groups.shape[0] != nc:
        raise ValueError(f"class_group length {groups.shape[0]} != n_classes {nc}")

    audit = pd.DataFrame(
        {
            "primary_label": labels,
            "class_group": [str(groups[i]) for i in range(nc)] if groups is not None else [""] * nc,
            "ss_positive_windows": ss_win.astype(np.int64),
            "train_files": train_f.astype(np.int64),
            "richness": richness.astype(np.float64),
            "p_mean": p_mean.astype(np.float64),
            "p_factor": p_factor.astype(np.float64),
            "score": score.astype(np.float64),
            "score_unit": score_unit.astype(np.float64),
            "Gate_sup": gate_sup.astype(np.float64),
            "enhance_unit": enhance_unit.astype(np.float64),
            "enhance_class_perc": enhance_perc.astype(np.float64),
        }
    )
    return gate_sup, enhance_perc, audit


def resolve_row_wise_class_thresholds(
    fused_probs_3d: np.ndarray,
    *,
    ss_positive_windows: np.ndarray | None,
    train_files: np.ndarray | None,
    primary_labels: list[str],
    cfg: BaseCFG,
    class_group: np.ndarray | None = None,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Scalar or per-class (C1 suppress, E1 tail) thresholds from CFG."""
    if not row_wise_adaptive_class_gates_enabled(cfg):
        return float(cfg.row_wise_gate_lo), float(cfg.row_wise_enhance_gate_lo)
    if ss_positive_windows is None or train_files is None:
        raise ValueError(
            "Adaptive row_wise gates (gate_lo < gate_hi) require ss_positive_windows and train_files "
            "(pass CLASS_META_CATALOG fields at the call site)."
        )
    gate_sup, enhance_perc, _audit = build_row_wise_adaptive_class_thresholds(
        fused_probs_3d,
        ss_positive_windows=ss_positive_windows,
        train_files=train_files,
        primary_labels=primary_labels,
        cfg=cfg,
        class_group=class_group,
    )
    return gate_sup, enhance_perc


def write_row_wise_gate_audit_csv(
    fused_probs_3d: np.ndarray,
    *,
    ss_positive_windows: np.ndarray,
    train_files: np.ndarray,
    primary_labels: list[str],
    cfg: BaseCFG,
    out_path: Path,
    class_group: np.ndarray | None = None,
) -> Path:
    """Write per-class row-wise gate audit CSV (dry-run diagnostics)."""
    _gate_sup, _enh, audit = build_row_wise_adaptive_class_thresholds(
        fused_probs_3d,
        ss_positive_windows=ss_positive_windows,
        train_files=train_files,
        primary_labels=primary_labels,
        cfg=cfg,
        class_group=class_group,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out_path, index=False)
    return out_path


def _fill_row_wise_gate_stats(stats_out: dict[str, float], gate: np.ndarray, *, prefix: str) -> None:
    """Write gate hit counts into ``stats_out`` using ``{prefix}_cells`` key names."""

    penalized_cells = int(gate.sum())
    total_cells = int(gate.size)
    stats_out[f"{prefix}_cells"] = float(penalized_cells)
    stats_out[f"{prefix}_rows"] = float(int(np.any(gate, axis=1).sum()))
    stats_out[f"{prefix}_classes"] = float(int(np.any(gate, axis=0).sum()))
    stats_out[f"{prefix}_ratio"] = float(penalized_cells / max(total_cells, 1))
    stats_out["total_rows"] = float(gate.shape[0])
    stats_out["total_classes"] = float(gate.shape[1])
    stats_out["total_cells"] = float(total_cells)


def apply_submit_row_wise_suppression(
    fused_probs_3d: np.ndarray,
    proto_probs_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    *,
    class_perc: float | np.ndarray = 0.25,
    row_perc: float = 0.10,
    gap_thresh: float = 0.30,
    beta: float = 3.0,
    w_ssm: float = 0.65,
    w_sed: float = 0.35,
    stats_out: dict[str, float] | None = None,
) -> np.ndarray:
    """Apply triple-gated row-wise suppression on submit probabilities.

    C1 uses fused column percentile rank. C2/C3 use linear blend
    ``(w_ssm * proto + w_sed * sed)`` to keep row-wise semantics in probability space.
    ``class_perc`` may be a scalar or per-class vector ``(n_classes,)``.
    All classes use the same triple-gate rules (no ``rank_power_mask`` exemption).
    """

    n_p, nw, nc, fused_f, lin_f, class_ranks, row_ranks = _submit_row_wise_reference_flat(
        fused_probs_3d,
        proto_probs_3d,
        sed_probs_3d,
        w_ssm=w_ssm,
        w_sed=w_sed,
    )

    row_sorted_lin = np.sort(lin_f, axis=1)
    row_top10_mean_lin = row_sorted_lin[:, -10:].mean(axis=1, keepdims=True)
    gap = row_top10_mean_lin - lin_f

    cp = _row_wise_class_perc_broadcast(class_perc, nc)
    gate = (
        (class_ranks < cp.reshape(1, -1))
        & (row_ranks < float(row_perc))
        & (gap > float(gap_thresh))
    )

    penalty = np.ones_like(fused_f, dtype=np.float32)
    if np.any(gate):
        effective_gap = gap[gate] - float(gap_thresh)
        penalty[gate] = np.exp(-float(beta) * effective_gap).astype(np.float32, copy=False)
    out_f = fused_f * penalty

    if stats_out is not None:
        _fill_row_wise_gate_stats(stats_out, gate, prefix="penalized")

    return np.clip(out_f.reshape(n_p, nw, nc), 0.0, 1.0).astype(np.float32, copy=False)


def apply_submit_row_wise_enhancement(
    fused_probs_3d: np.ndarray,
    proto_probs_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    *,
    class_perc: float | np.ndarray = 0.15,
    row_perc: float = 0.05,
    gap_thresh: float = 0.20,
    delta: float = 1.0,
    gamma_max: float = 1.10,
    row_signal_max: float = 0.15,
    w_ssm: float = 0.65,
    w_sed: float = 0.35,
    stats_out: dict[str, float] | None = None,
) -> np.ndarray:
    """Apply triple-gated row-wise enhancement on submit probabilities.

    E1 uses fused column percentile rank (top tail). E2/E3 use the same linear
    blend reference as suppression for row-wise semantics.
    ``class_perc`` is the E1 tail mass (scalar or per-class ``(n_classes,)``).
    """

    n_p, nw, nc, fused_f, lin_f, class_ranks, row_ranks = _submit_row_wise_reference_flat(
        fused_probs_3d,
        proto_probs_3d,
        sed_probs_3d,
        w_ssm=w_ssm,
        w_sed=w_sed,
    )

    row_sorted_lin = np.sort(lin_f, axis=1)
    n_bottom = max(1, nc // 2)
    row_bottom50_mean_lin = row_sorted_lin[:, :n_bottom].mean(axis=1, keepdims=True)
    gap_pos = lin_f - row_bottom50_mean_lin

    cp = _row_wise_class_perc_broadcast(class_perc, nc)
    class_hi = (1.0 - cp).reshape(1, -1)
    row_hi = 1.0 - float(row_perc)
    gate = (
        (class_ranks > class_hi)
        & (row_ranks > row_hi)
        & (gap_pos > float(gap_thresh))
        & (row_bottom50_mean_lin < float(row_signal_max))
    )

    boost = np.ones_like(fused_f, dtype=np.float32)
    if np.any(gate):
        effective_gap = gap_pos[gate] - float(gap_thresh)
        boost[gate] = np.minimum(
            1.0 + float(delta) * effective_gap,
            float(gamma_max),
        ).astype(np.float32, copy=False)
    out_f = fused_f * boost

    if stats_out is not None:
        _fill_row_wise_gate_stats(stats_out, gate, prefix="enhanced")

    return np.clip(out_f.reshape(n_p, nw, nc), 0.0, 1.0).astype(np.float32, copy=False)


def _proto_context_kernel_smooth_rows(
    p_proto_2d: np.ndarray,
    file_ids: np.ndarray,
) -> np.ndarray:
    """Fat-tailed t kernel (half-width 3 windows) along time within each file_id group."""

    offs = np.arange(-3, 4, dtype=np.float32)
    proto_kernel = (1.0 + (offs / 1.20) ** 2 / 2.0) ** (-1.5)
    proto_kernel = (proto_kernel / proto_kernel.sum()).astype(np.float32)
    pa = np.array(p_proto_2d, dtype=np.float32, copy=True)
    for fid in np.unique(file_ids):
        m = file_ids == fid
        x = p_proto_2d[m]
        if int(x.shape[0]) <= 1:
            continue
        xp = np.pad(x, ((3, 3), (0, 0)), mode="edge")
        acc = np.zeros_like(x, dtype=np.float32)
        for i in range(7):
            acc += proto_kernel[i] * xp[i : i + int(x.shape[0])].astype(np.float32, copy=False)
        pa[m] = acc
    return pa


def _map_unit_quantiles_through_sorted_reference(values_sorted_asc: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Linear interpolation on the empirical CDF of ``values_sorted_asc`` (ascending)."""

    vals = np.asarray(values_sorted_asc, dtype=np.float32).reshape(-1)
    qq = np.asarray(q, dtype=np.float32)
    n = int(vals.shape[0])
    if n <= 0:
        raise ValueError("values_sorted_asc must be non-empty.")
    if n == 1:
        return np.broadcast_to(vals[0], qq.shape).astype(np.float32, copy=False)
    pos = np.clip(qq.astype(np.float64) * float(n - 1), 0.0, float(n - 1))
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    lo = np.clip(lo, 0, n - 1)
    hi = np.clip(hi, 0, n - 1)
    vlo = vals[lo].astype(np.float32, copy=False)
    vhi = vals[hi].astype(np.float32, copy=False)
    w = (pos - lo.astype(np.float64)).astype(np.float32)
    return ((1.0 - w) * vlo + w * vhi).astype(np.float32, copy=False)


def build_submit_rank_gate_masks(
    proto_probs_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    row_ids_2d: np.ndarray,
) -> dict[str, np.ndarray]:
    """Precompute Gate3 exclusion masks from fixed proto/SED references (public notebook order).

    ``fake_only`` and ``proto_cont`` are defined before Gate1/Gate2 modify fused probabilities.
    Gate1/Gate2 keep their own internal logic; only Gate3 consumes this dict via ``gate_masks``.
    """
    eps = 1e-5
    proto = np.asarray(proto_probs_3d, dtype=np.float32)
    sed = np.asarray(sed_probs_3d, dtype=np.float32)
    if proto.shape != sed.shape:
        raise ValueError(
            f"Shape mismatch for submit rank gate masks: proto={proto.shape}, sed={sed.shape}"
        )
    nc = int(proto.shape[-1])
    row_ids_flat = np.asarray(row_ids_2d, dtype=object).reshape(-1)
    file_ids = np.asarray(["_".join(str(r).split("_")[:-1]) for r in row_ids_flat.tolist()], dtype=object)

    p_proto_f = np.clip(proto.reshape(-1, nc), eps, 1.0 - eps).astype(np.float32, copy=False)
    p_sed_f = np.clip(sed.reshape(-1, nc), eps, 1.0 - eps).astype(np.float32, copy=False)

    rank_proto = _pct_rank_axis0_f32(p_proto_f)
    rank_sed = _pct_rank_axis0_f32(p_sed_f)
    fake_only = (p_proto_f > 0.50) & (p_sed_f < 0.05)

    pa_ctx = _proto_context_kernel_smooth_rows(p_proto_f, file_ids)
    xctx = _pct_rank_axis0_f32(pa_ctx)
    proto_cont = (xctx > 0.88) & (rank_proto > 0.75) & (p_sed_f < 0.12) & (~fake_only)

    return {
        "fake_only": fake_only,
        "proto_cont": proto_cont,
        "rank_proto": rank_proto,
        "rank_sed": rank_sed,
    }


def apply_submit_noise_suppression(
    fused_probs_3d: np.ndarray,
    proto_probs_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    rank_power_mask: np.ndarray,
    *,
    proto_rank_blend: float = 0.08,
) -> np.ndarray:
    """Public-notebook Gate1: rank-space blend toward Proto when Proto is confident but SED disagrees.

    ``fake_only`` rows use ``(1 - w) * rank_fused + w * rank_proto`` with ``w = proto_rank_blend`` (default 0.08).
    Classes with ``rank_power_mask[c]`` True are skipped (rank-power fusion already dampens noise).
    """
    eps = 1e-5
    fused = np.asarray(fused_probs_3d, dtype=np.float32)
    proto = np.asarray(proto_probs_3d, dtype=np.float32)
    sed = np.asarray(sed_probs_3d, dtype=np.float32)
    if fused.shape != proto.shape or fused.shape != sed.shape:
        raise ValueError(
            f"Shape mismatch for submit noise suppression: fused={fused.shape}, "
            f"proto={proto.shape}, sed={sed.shape}"
        )
    n_p, nw, nc = int(fused.shape[0]), int(fused.shape[1]), int(fused.shape[2])
    rp_mask = np.asarray(rank_power_mask, dtype=bool).reshape(-1)
    if rp_mask.size != nc:
        raise ValueError(f"rank_power_mask length {rp_mask.size} != n_classes {nc}")

    fused_f = fused.reshape(-1, nc)
    p_proto_f = np.clip(proto.reshape(-1, nc), eps, 1.0 - eps).astype(np.float32, copy=False)
    p_sed_f = np.clip(sed.reshape(-1, nc), eps, 1.0 - eps).astype(np.float32, copy=False)

    rank_proto = _pct_rank_axis0_f32(p_proto_f)
    pred_rank = _pct_rank_axis0_f32(fused_f)

    w = float(np.clip(proto_rank_blend, 0.0, 1.0))
    eligible_cols = (~rp_mask).reshape(1, -1)
    fake_only = (p_proto_f > 0.50) & (p_sed_f < 0.05) & eligible_cols
    pred_rank2 = np.where(
        fake_only,
        (1.0 - w) * pred_rank + w * rank_proto,
        pred_rank,
    ).astype(np.float32, copy=False)

    out_f = np.empty_like(fused_f, dtype=np.float32)
    for c in range(nc):
        col = fused_f[:, c].astype(np.float32, copy=False)
        ref_sorted = np.sort(col)
        out_f[:, c] = _map_unit_quantiles_through_sorted_reference(ref_sorted, pred_rank2[:, c])

    return np.clip(out_f.reshape(n_p, nw, nc), 0.0, 1.0).astype(np.float32, copy=False)


def apply_submit_proto_cont_temporal_continuity(
    fused_probs_3d: np.ndarray,
    proto_probs_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    row_ids_2d: np.ndarray,
) -> np.ndarray:
    """Public-notebook Gate2: temporal continuity ``proto_cont`` in rank space, mapped back to probabilities.

    Gate1 noise suppression is optional via ``CFG.noise_suppression`` (runs before this helper).
    ``fake_only`` here only excludes rows from ``proto_cont`` via ``~fake_only``.

    Requires SED probabilities aligned with ``proto_probs_3d`` / ``fused_probs_3d``. If inputs mismatch
    or SED is missing upstream, callers should skip calling this helper.
    """
    eps = 1e-5
    fused = np.asarray(fused_probs_3d, dtype=np.float32)
    proto = np.asarray(proto_probs_3d, dtype=np.float32)
    sed = np.asarray(sed_probs_3d, dtype=np.float32)
    if fused.shape != proto.shape or fused.shape != sed.shape:
        raise ValueError(
            f"Shape mismatch for submit_proto_cont: fused={fused.shape}, proto={proto.shape}, sed={sed.shape}"
        )
    n_p, nw, nc = int(fused.shape[0]), int(fused.shape[1]), int(fused.shape[2])
    row_ids_flat = np.asarray(row_ids_2d, dtype=object).reshape(-1)
    file_ids = np.asarray(["_".join(str(r).split("_")[:-1]) for r in row_ids_flat.tolist()], dtype=object)

    fused_f = fused.reshape(-1, nc)
    p_proto_f = np.clip(proto.reshape(-1, nc), eps, 1.0 - eps).astype(np.float32, copy=False)
    p_sed_f = np.clip(sed.reshape(-1, nc), eps, 1.0 - eps).astype(np.float32, copy=False)

    rank_proto = _pct_rank_axis0_f32(p_proto_f)
    pred_rank = _pct_rank_axis0_f32(fused_f)

    fake_only = (p_proto_f > 0.50) & (p_sed_f < 0.05)

    pa_ctx = _proto_context_kernel_smooth_rows(p_proto_f, file_ids)
    xctx = _pct_rank_axis0_f32(pa_ctx)

    proto_cont = (xctx > 0.88) & (rank_proto > 0.75) & (p_sed_f < 0.12) & (~fake_only)
    pred_rank2 = np.where(
        proto_cont,
        (1.0 - 0.15) * pred_rank + 0.15 * np.maximum(rank_proto, xctx).astype(np.float32, copy=False),
        pred_rank,
    ).astype(np.float32, copy=False)

    out_f = np.empty_like(fused_f, dtype=np.float32)
    for c in range(nc):
        col = fused_f[:, c].astype(np.float32, copy=False)
        ref_sorted = np.sort(col)
        out_f[:, c] = _map_unit_quantiles_through_sorted_reference(ref_sorted, pred_rank2[:, c])

    out = np.clip(out_f.reshape(n_p, nw, nc), 0.0, 1.0).astype(np.float32, copy=False)
    return out


def apply_submit_sed_spike_preserve(
    fused_probs_3d: np.ndarray,
    proto_probs_3d: np.ndarray,
    sed_probs_3d: np.ndarray,
    *,
    rank_sed_min: float = 0.95,
    rank_proto_max: float = 0.80,
    sed_blend: float = 0.12,
    gate_masks: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Public-notebook Gate3: SED spike preservation in rank space, mapped back to probabilities.

    Brief high-confidence SED detections that ProtoSSM missed. Excludes ``fake_only`` and
    ``proto_cont`` from ``build_submit_rank_gate_masks`` (pre-Gate1/2). ``pred_rank`` uses the
    current fused tensor after optional Gate1/Gate2 (notebook ``pred`` after gates 1-2).
    """
    fused = np.asarray(fused_probs_3d, dtype=np.float32)
    proto = np.asarray(proto_probs_3d, dtype=np.float32)
    sed = np.asarray(sed_probs_3d, dtype=np.float32)
    if fused.shape != proto.shape or fused.shape != sed.shape:
        raise ValueError(
            f"Shape mismatch for submit sed_spike_preserve: fused={fused.shape}, "
            f"proto={proto.shape}, sed={sed.shape}"
        )
    if gate_masks is None:
        raise ValueError(
            "apply_submit_sed_spike_preserve requires gate_masks from build_submit_rank_gate_masks"
        )
    n_p, nw, nc = int(fused.shape[0]), int(fused.shape[1]), int(fused.shape[2])

    fused_f = fused.reshape(-1, nc)
    flat_n = int(fused_f.shape[0])

    rank_proto = np.asarray(gate_masks["rank_proto"], dtype=np.float32)
    rank_sed = np.asarray(gate_masks["rank_sed"], dtype=np.float32)
    fake_only = np.asarray(gate_masks["fake_only"], dtype=bool)
    proto_cont = np.asarray(gate_masks["proto_cont"], dtype=bool)
    for name, arr in (
        ("rank_proto", rank_proto),
        ("rank_sed", rank_sed),
        ("fake_only", fake_only),
        ("proto_cont", proto_cont),
    ):
        if arr.shape != (flat_n, nc):
            raise ValueError(f"gate_masks {name} shape {arr.shape} != fused flat {(flat_n, nc)}")

    pred_rank = _pct_rank_axis0_f32(fused_f)

    sed_only = (
        (rank_sed > float(rank_sed_min))
        & (rank_proto < float(rank_proto_max))
        & (~fake_only)
        & (~proto_cont)
    )
    w = float(np.clip(sed_blend, 0.0, 1.0))
    pred_rank2 = np.where(
        sed_only,
        (1.0 - w) * pred_rank + w * rank_sed,
        pred_rank,
    ).astype(np.float32, copy=False)

    out_f = np.empty_like(fused_f, dtype=np.float32)
    for c in range(nc):
        col = fused_f[:, c].astype(np.float32, copy=False)
        ref_sorted = np.sort(col)
        out_f[:, c] = _map_unit_quantiles_through_sorted_reference(ref_sorted, pred_rank2[:, c])

    return np.clip(out_f.reshape(n_p, nw, nc), 0.0, 1.0).astype(np.float32, copy=False)


def _submit_has_aligned_proto_sed(
    fused_probs_3d: np.ndarray,
    proto_probs_3d: np.ndarray | None,
    sed_probs_3d: np.ndarray | None,
) -> bool:
    """True when Proto trunk and SED tensors match fused shape (Gate / row-wise aux)."""
    if proto_probs_3d is None or sed_probs_3d is None:
        return False
    proto = np.asarray(proto_probs_3d, dtype=np.float32)
    sed = np.asarray(sed_probs_3d, dtype=np.float32)
    fused = np.asarray(fused_probs_3d, dtype=np.float32)
    return proto.shape == fused.shape and sed.shape == fused.shape


def _log_row_wise_c1_gate_stats(
    stats_out: dict[str, float],
    class_perc: float | np.ndarray,
    *,
    cfg: BaseCFG,
) -> None:
    """Record whether C1 used scalar or per-class gates (dry-run diagnostics)."""
    stats_out["c1_gate_lo_cfg"] = float(cfg.row_wise_gate_lo)
    stats_out["c1_gate_hi_cfg"] = float(cfg.row_wise_gate_hi)
    cp = np.asarray(class_perc, dtype=np.float32).reshape(-1)
    if cp.size == 1:
        stats_out["c1_adaptive"] = 0.0
        stats_out["c1_gate_scalar"] = float(cp[0])
        return
    stats_out["c1_adaptive"] = 1.0
    stats_out["c1_gate_min"] = float(np.min(cp))
    stats_out["c1_gate_max"] = float(np.max(cp))
    stats_out["c1_gate_mean"] = float(np.mean(cp))


def _row_wise_class_thresholds_for_submit(
    fused_probs_3d: np.ndarray,
    *,
    primary_labels: list[str],
    cfg: BaseCFG,
    ss_positive_windows: np.ndarray | None,
    train_files: np.ndarray | None,
    row_wise_gate_csv_path: Path | None,
    class_group: np.ndarray | None = None,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Resolve suppress/enhance C1/E1 thresholds; optionally write gate audit CSV."""
    if not row_wise_adaptive_class_gates_enabled(cfg):
        return float(cfg.row_wise_gate_lo), float(cfg.row_wise_enhance_gate_lo)
    if ss_positive_windows is None or train_files is None:
        raise ValueError(
            "Adaptive row_wise gates (gate_lo < gate_hi) require ss_positive_windows and train_files."
        )
    gate_sup, enhance_perc, audit = build_row_wise_adaptive_class_thresholds(
        fused_probs_3d,
        ss_positive_windows=ss_positive_windows,
        train_files=train_files,
        primary_labels=primary_labels,
        cfg=cfg,
        class_group=class_group,
    )
    if row_wise_gate_csv_path is not None:
        out_path = Path(row_wise_gate_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        audit.to_csv(out_path, index=False)
    return gate_sup, enhance_perc


def submit_postprocess_stages(
    fused_probs_3d: np.ndarray,
    *,
    proto_probs_3d: np.ndarray | None,
    sed_probs_3d: np.ndarray | None,
    row_ids_2d: np.ndarray,
    primary_labels: list[str],
    cfg: BaseCFG,
    rank_power_mask: np.ndarray,
    class_group: np.ndarray | None = None,
    ss_positive_windows: np.ndarray | None = None,
    train_files: np.ndarray | None = None,
    row_wise_gate_csv_path: Path | None = None,
    taxonomy_df: pd.DataFrame | None = None,
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(stage_tag, probs_3d)`` for each submit-only post step (inlet first, then enabled ops)."""
    p = np.asarray(fused_probs_3d, dtype=np.float32)
    yield ("inlet", p)

    has_ps = _submit_has_aligned_proto_sed(p, proto_probs_3d, sed_probs_3d)
    proto = np.asarray(proto_probs_3d, dtype=np.float32) if has_ps else None
    sed = np.asarray(sed_probs_3d, dtype=np.float32) if has_ps else None

    gate3_masks: dict[str, np.ndarray] | None = None
    if has_ps and bool(cfg.sed_spike_preserve):
        gate3_masks = build_submit_rank_gate_masks(proto, sed, row_ids_2d)

    if bool(cfg.noise_suppression) and has_ps:
        p = apply_submit_noise_suppression(
            p,
            proto,
            sed,
            rank_power_mask,
        )
        yield ("gate1_noise_suppression", p)

    if bool(cfg.submit_proto_cont_enabled) and has_ps:
        p = apply_submit_proto_cont_temporal_continuity(
            p,
            proto,
            sed,
            row_ids_2d,
        )
        yield ("gate2_proto_cont", p)

    if bool(cfg.sed_spike_preserve) and has_ps and gate3_masks is not None:
        p = apply_submit_sed_spike_preserve(
            p,
            proto,
            sed,
            rank_sed_min=float(cfg.sed_spike_rank_sed_min),
            rank_proto_max=float(cfg.sed_spike_rank_proto_max),
            sed_blend=float(cfg.sed_spike_blend),
            gate_masks=gate3_masks,
        )
        yield ("gate3_sed_spike", p)

    _pairs_topk = int(getattr(cfg, "pairs_topk_mean", 0))

    if cfg.MIRROR_PAIRS:
        p = apply_sonotype_mirror_probs_3d(p, primary_labels, cfg.MIRROR_PAIRS, top_k=_pairs_topk)
        yield ("sonotype_mirror", p)

    if cfg.SONOTYPE_IMPLY_PAIRS:
        p = apply_sonotype_imply_probs_3d(p, primary_labels, cfg.SONOTYPE_IMPLY_PAIRS, top_k=_pairs_topk)
        yield ("sonotype_imply", p)

    if bool(cfg.tax_smoothing_enable):
        _tax_mode = str(getattr(cfg, "tax_smoothing_mode", "rank")).lower().strip()
        _smooth_input = p
        _prob_mode = _tax_mode == "prob" and has_ps
        if _prob_mode:
            # Pre-step: convert rank-space fused input to probability space via lin_f quantile mapping.
            _smooth_input = _tax_smooth_to_prob_space(
                p, proto, sed,
                w_ssm=float(cfg.row_wise_ssm_weight),
                w_sed=float(cfg.row_wise_sed_weight),
            )
        p = apply_cfg_tax_smoothing_probs_3d(_smooth_input, primary_labels, taxonomy_df, cfg=cfg)
        if _prob_mode:
            # Post-step: column-wise rank-normalise the smoothed probabilities back to rank space.
            p = _tax_smooth_to_rank_space(p)
        yield ("tax_smoothing", p)

    need_row_wise = has_ps and (
        bool(cfg.row_wise_suppression) or bool(cfg.row_wise_enhancement)
    )
    if need_row_wise:
        rw_class_perc, rw_enhance_perc = _row_wise_class_thresholds_for_submit(
            p,
            primary_labels=primary_labels,
            cfg=cfg,
            ss_positive_windows=ss_positive_windows,
            train_files=train_files,
            row_wise_gate_csv_path=row_wise_gate_csv_path,
            class_group=class_group,
        )
    else:
        rw_class_perc, rw_enhance_perc = float(cfg.row_wise_gate_lo), float(cfg.row_wise_enhance_gate_lo)

    if bool(cfg.row_wise_suppression) and has_ps:
        p = apply_submit_row_wise_suppression(
            p,
            proto,
            sed,
            class_perc=rw_class_perc,
            row_perc=float(cfg.row_wise_row_perc),
            gap_thresh=float(cfg.row_wise_gap_thresh),
            beta=float(cfg.row_wise_beta),
            w_ssm=float(cfg.row_wise_ssm_weight),
            w_sed=float(cfg.row_wise_sed_weight),
            stats_out=None,
        )
        yield ("row_wise_suppression", p)

    if bool(cfg.row_wise_enhancement) and has_ps:
        p = apply_submit_row_wise_enhancement(
            p,
            proto,
            sed,
            class_perc=rw_enhance_perc,
            row_perc=float(cfg.row_wise_enhance_row_perc),
            gap_thresh=float(cfg.row_wise_enhance_gap),
            delta=float(cfg.row_wise_enhance_delta),
            gamma_max=float(cfg.row_wise_enhance_gamma_max),
            row_signal_max=float(cfg.row_wise_enhance_row_signal_max),
            w_ssm=float(cfg.row_wise_ssm_weight),
            w_sed=float(cfg.row_wise_sed_weight),
            stats_out=None,
        )
        yield ("row_wise_enhancement", p)

    p = np.clip(p, 0.0, 1.0).astype(np.float32)
    yield ("pre_submit_final", p)


def apply_submit_postprocess_chain(
    fused_probs_3d: np.ndarray,
    *,
    proto_probs_3d: np.ndarray | None,
    sed_probs_3d: np.ndarray | None,
    row_ids_2d: np.ndarray,
    primary_labels: list[str],
    cfg: BaseCFG,
    rank_power_mask: np.ndarray,
    class_group: np.ndarray | None = None,
    ss_positive_windows: np.ndarray | None = None,
    train_files: np.ndarray | None = None,
    row_wise_gate_csv_path: Path | None = None,
    row_wise_suppression_stats_out: dict[str, float] | None = None,
    row_wise_enhancement_stats_out: dict[str, float] | None = None,
    taxonomy_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """Apply the full submit-only post chain (Gates, sonotype, row-wise); silent (no logging)."""
    p = np.asarray(fused_probs_3d, dtype=np.float32)
    has_ps = _submit_has_aligned_proto_sed(p, proto_probs_3d, sed_probs_3d)
    proto = np.asarray(proto_probs_3d, dtype=np.float32) if has_ps else None
    sed = np.asarray(sed_probs_3d, dtype=np.float32) if has_ps else None

    gate3_masks: dict[str, np.ndarray] | None = None
    if has_ps and bool(cfg.sed_spike_preserve):
        gate3_masks = build_submit_rank_gate_masks(proto, sed, row_ids_2d)

    if bool(cfg.noise_suppression) and has_ps:
        p = apply_submit_noise_suppression(p, proto, sed, rank_power_mask)

    if bool(cfg.submit_proto_cont_enabled) and has_ps:
        p = apply_submit_proto_cont_temporal_continuity(p, proto, sed, row_ids_2d)

    if bool(cfg.sed_spike_preserve) and has_ps and gate3_masks is not None:
        p = apply_submit_sed_spike_preserve(
            p,
            proto,
            sed,
            rank_sed_min=float(cfg.sed_spike_rank_sed_min),
            rank_proto_max=float(cfg.sed_spike_rank_proto_max),
            sed_blend=float(cfg.sed_spike_blend),
            gate_masks=gate3_masks,
        )

    _pairs_topk = int(getattr(cfg, "pairs_topk_mean", 0))

    if cfg.MIRROR_PAIRS:
        p = apply_sonotype_mirror_probs_3d(p, primary_labels, cfg.MIRROR_PAIRS, top_k=_pairs_topk)

    if cfg.SONOTYPE_IMPLY_PAIRS:
        p = apply_sonotype_imply_probs_3d(p, primary_labels, cfg.SONOTYPE_IMPLY_PAIRS, top_k=_pairs_topk)

    if bool(cfg.tax_smoothing_enable):
        _tax_mode = str(getattr(cfg, "tax_smoothing_mode", "rank")).lower().strip()
        _smooth_input = p
        _prob_mode = _tax_mode == "prob" and has_ps
        if _prob_mode:
            # Pre-step: convert rank-space fused input to probability space via lin_f quantile mapping.
            _smooth_input = _tax_smooth_to_prob_space(
                p, proto, sed,
                w_ssm=float(cfg.row_wise_ssm_weight),
                w_sed=float(cfg.row_wise_sed_weight),
            )
        p = apply_cfg_tax_smoothing_probs_3d(_smooth_input, primary_labels, taxonomy_df, cfg=cfg)
        if _prob_mode:
            # Post-step: column-wise rank-normalise the smoothed probabilities back to rank space.
            p = _tax_smooth_to_rank_space(p)

    need_row_wise = has_ps and (
        bool(cfg.row_wise_suppression) or bool(cfg.row_wise_enhancement)
    )
    if need_row_wise:
        rw_class_perc, rw_enhance_perc = _row_wise_class_thresholds_for_submit(
            p,
            primary_labels=primary_labels,
            cfg=cfg,
            ss_positive_windows=ss_positive_windows,
            train_files=train_files,
            row_wise_gate_csv_path=row_wise_gate_csv_path,
            class_group=class_group,
        )
    else:
        rw_class_perc, rw_enhance_perc = float(cfg.row_wise_gate_lo), float(cfg.row_wise_enhance_gate_lo)

    if bool(cfg.row_wise_suppression) and has_ps:
        if row_wise_suppression_stats_out is not None:
            _log_row_wise_c1_gate_stats(row_wise_suppression_stats_out, rw_class_perc, cfg=cfg)
        p = apply_submit_row_wise_suppression(
            p,
            proto,
            sed,
            class_perc=rw_class_perc,
            row_perc=float(cfg.row_wise_row_perc),
            gap_thresh=float(cfg.row_wise_gap_thresh),
            beta=float(cfg.row_wise_beta),
            w_ssm=float(cfg.row_wise_ssm_weight),
            w_sed=float(cfg.row_wise_sed_weight),
            stats_out=row_wise_suppression_stats_out,
        )

    if bool(cfg.row_wise_enhancement) and has_ps:
        p = apply_submit_row_wise_enhancement(
            p,
            proto,
            sed,
            class_perc=rw_enhance_perc,
            row_perc=float(cfg.row_wise_enhance_row_perc),
            gap_thresh=float(cfg.row_wise_enhance_gap),
            delta=float(cfg.row_wise_enhance_delta),
            gamma_max=float(cfg.row_wise_enhance_gamma_max),
            row_signal_max=float(cfg.row_wise_enhance_row_signal_max),
            w_ssm=float(cfg.row_wise_ssm_weight),
            w_sed=float(cfg.row_wise_sed_weight),
            stats_out=row_wise_enhancement_stats_out,
        )

    return np.clip(p, 0.0, 1.0).astype(np.float32)
