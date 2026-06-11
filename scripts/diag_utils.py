"""
Diagnostic helper functions extracted from train/infer script.
"""

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from bc2026_utils import build_train_perch_class_groups
from eval_sed_oof import log_sed_oof_branch_metrics
from stack_ridgecv import apply_sed_gaussian_probs_3d, log_ridgecv_fit_lines
from base_config import BaseCFG
from fold_data_prep import PackedSet, subset_pack
from train_data_prep import ClassMetaCatalog, class_group_has_ss_train_label
from metrics_utils import (
    format_grouped_macro_auc_metrics,
    format_masked_diag_metrics,
    macro_auc_masked_packed,
    macro_mask_fast_auc,
    write_oofcv5_oof_labels_auc_wide_csv,
)
from post_process import (
    apply_cfg_temporal_prob_smooth_3d,
    apply_post_process_mul_probs_3d,
    apply_power_sharpen_probs_3d,
    apply_rank_power_mul_probs_3d,
    row_wise_adaptive_class_gates_enabled,
    submit_postprocess_stages,
)


def log_oof_pre_submit_postprocess_auc(
    fused_probs_3d: np.ndarray,
    *,
    proto_probs_3d: np.ndarray | None,
    sed_probs_3d: np.ndarray | None,
    row_ids_2d: np.ndarray,
    primary_labels: list[str],
    cfg: BaseCFG,
    rank_power_mask: np.ndarray,
    class_meta_catalog: ClassMetaCatalog,
    train_pack: PackedSet,
    eval_masks_3d: np.ndarray,
    class_has_ss_train_label: np.ndarray,
    perch_class_mapped: np.ndarray,
    log_fn: Callable[..., None],
    row_wise_gate_csv_path: Path | None = None,
    taxonomy_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """Run submit-only post chain on OOF fused probs; log macro AUC per stage (OOF diagnostics only)."""
    prev_auc: float | None = None
    final_probs: np.ndarray | None = None
    for stage_tag, stage_probs in submit_postprocess_stages(
        fused_probs_3d,
        proto_probs_3d=proto_probs_3d,
        sed_probs_3d=sed_probs_3d,
        row_ids_2d=row_ids_2d,
        primary_labels=primary_labels,
        cfg=cfg,
        rank_power_mask=rank_power_mask,
        class_group=class_meta_catalog.class_group,
        ss_positive_windows=class_meta_catalog.ss_positive_windows,
        train_files=class_meta_catalog.train_files,
        row_wise_gate_csv_path=row_wise_gate_csv_path,
        taxonomy_df=taxonomy_df,
    ):
        stage_p = np.asarray(stage_probs, dtype=np.float32)
        auc_stage = macro_auc_masked_packed(stage_p, train_pack.labels, eval_masks_3d)
        stage_diag = format_masked_diag_metrics(train_pack.labels, stage_p, eval_masks_3d)
        if prev_auc is None:
            log_fn(
                f"[OOF PreSubmit] {stage_tag} macro_auc={auc_stage:.6f} | {stage_diag}"
            )
        else:
            log_fn(
                f"[OOF PreSubmit] {stage_tag} macro_auc={auc_stage:.6f} "
                f"(delta={auc_stage - prev_auc:+.4f}) | {stage_diag}"
            )
        if stage_tag in ("inlet", "pre_submit_final"):
            log_fn(
                f"[OOF PreSubmit] {stage_tag} "
                + format_grouped_macro_auc_metrics(
                    train_pack.labels,
                    stage_p,
                    eval_masks_3d,
                    train_class_present=class_has_ss_train_label,
                    perch_class_mapped=perch_class_mapped,
                )
            )
        prev_auc = auc_stage
        final_probs = stage_p
    if final_probs is None:
        raise RuntimeError("submit_postprocess_stages produced no stages")
    return final_probs


def _apply_rank_power_mul_oof_stage(
    fused_probs_3d: np.ndarray,
    *,
    cfg: BaseCFG,
    train_pack: PackedSet,
    eval_masks_3d: np.ndarray,
    class_has_ss_train_label: np.ndarray,
    perch_class_mapped: np.ndarray,
    log_fn: Callable[..., None],
) -> np.ndarray:
    """Optional fused-stack file-level mul after ``power_alpha``; logs OOF AUC when enabled."""
    rank_mul_mode = str(cfg.rank_power_mul).strip().lower()
    if rank_mul_mode == "none":
        return np.asarray(fused_probs_3d, dtype=np.float32)
    pre = np.asarray(fused_probs_3d, dtype=np.float32)
    post = apply_rank_power_mul_probs_3d(pre, cfg=cfg, masks_3d=eval_masks_3d).astype(np.float32)
    auc_pre = macro_auc_masked_packed(pre, train_pack.labels, eval_masks_3d)
    auc_post = macro_auc_masked_packed(post, train_pack.labels, eval_masks_3d)
    post_diag = format_masked_diag_metrics(train_pack.labels, post, eval_masks_3d)
    log_fn(
        f"[OOF RankPowerMul] Global macro_auc: {auc_post:.6f} "
        f"(delta_vs_fused_after_power={auc_post-auc_pre:+.4f}, mode={rank_mul_mode}, "
        f"power={float(cfg.rank_power_mul_power):.4g}) | {post_diag}"
    )
    log_fn(
        "[OOF RankPowerMul] "
        + format_grouped_macro_auc_metrics(
            train_pack.labels,
            post,
            eval_masks_3d,
            train_class_present=class_has_ss_train_label,
            perch_class_mapped=perch_class_mapped,
        )
    )
    return post


def _sed_oof_tensors_from_main_path(
    sed_oof_flat: np.ndarray | None,
    *,
    train_pack: PackedSet,
    n_classes: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Reshape main-path SED OOF flat probs to ``(flat, probs_3d)``; no ONNX inference here."""

    if sed_oof_flat is None:
        return None, None
    flat = np.asarray(sed_oof_flat, dtype=np.float32).reshape(-1, n_classes)
    p3 = flat.reshape(train_pack.labels.shape).astype(np.float32, copy=False)
    return flat, p3


def _sed_probs_at_stack_fusion_inlet(
    sed_3d_raw: np.ndarray | None,
    *,
    cfg: BaseCFG,
) -> np.ndarray | None:
    """One ``sed_gaussian_sigma`` pass on SED (OOF diag fusion / corr; matches inference and ridgecv inlet)."""

    if sed_3d_raw is None:
        return None
    return apply_sed_gaussian_probs_3d(sed_3d_raw, cfg=cfg)


def log_residual_fold_metrics(
    *,
    tag: str,
    fold_splits: list[tuple[np.ndarray, np.ndarray]],
    labels_3d: np.ndarray,
    pre_probs_3d: np.ndarray,
    post_probs_3d: np.ndarray,
    eval_masks_3d: np.ndarray,
    n_classes: int,
    best_losses: list[float],
    delta_label: str,
    log_fn: Callable[..., None],
) -> tuple[float, float]:
    """Log fold-level and mean/std metrics for corrected probabilities."""
    fold_post_aucs: list[float] = []
    for fold_i, (_, va_idx) in enumerate(fold_splits, start=1):
        y_va = labels_3d[va_idx].reshape(-1, n_classes)
        p_pre = pre_probs_3d[va_idx].reshape(-1, n_classes)
        p_post = post_probs_3d[va_idx].reshape(-1, n_classes)
        m_va = eval_masks_3d[va_idx].reshape(-1)
        auc_pre_i = macro_mask_fast_auc(y_va, p_pre, m_va)
        auc_post_i = macro_mask_fast_auc(y_va, p_post, m_va)
        fold_post_aucs.append(float(auc_post_i))
        best_loss_i = float(best_losses[fold_i - 1]) if (fold_i - 1) < len(best_losses) else float("nan")
        log_fn(
            f"[{tag}] fold={fold_i}/{len(fold_splits)} "
            f"best_val_loss={best_loss_i:.6f} "
            f"val_auc={auc_post_i:.4f} ({delta_label}={auc_post_i-auc_pre_i:+.4f})"
        )
    if fold_post_aucs:
        fold_post_std = float(np.std(np.asarray(fold_post_aucs, dtype=np.float64)))
        fold_loss_mean = float(np.mean(np.asarray(best_losses, dtype=np.float64))) if best_losses else float("nan")
        fold_loss_std = float(np.std(np.asarray(best_losses, dtype=np.float64))) if best_losses else float("nan")
        log_fn(
            f"[{tag}] {len(fold_post_aucs)}-fold mean "
            f"val_auc={float(np.mean(fold_post_aucs)):.4f} val_auc_std={fold_post_std:.6f} "
            f"best_val_loss={fold_loss_mean:.6f} best_val_loss_std={fold_loss_std:.6f}"
        )
    return (
        float(np.mean(fold_post_aucs)) if fold_post_aucs else float("nan"),
        float(np.std(np.asarray(fold_post_aucs, dtype=np.float64))) if fold_post_aucs else float("nan"),
    )


def log_proto_group_sim_alpha_means(
    models: list[Any],
    train_pack_proto: Any,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    *,
    cfg: type[BaseCFG],
    device: torch.device,
    year_vocab_size: int,
    list_group_oof_splits_fn: Callable[..., Any],
    log_fn: Callable[..., None],
    perch_family_te_teacher: np.ndarray | None = None,
) -> None:
    """
    Print Proto sim/alpha grouped means (A/B/C/D), averaged over folds.

    Notes:
    - alpha is the learned per-class sigmoid(fusion_alpha), fold-invariant across samples.
    - sim is reconstructed from species logits relation:
      species = alpha * sim + (1-alpha) * perch_eff
      where perch_eff includes optional TE additive branch.
    """
    _ = cfg
    if not models:
        return
    n_classes = int(train_pack_proto.labels.shape[-1])
    mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    if mapped.shape[0] != n_classes:
        raise ValueError(f"perch_class_mapped length {mapped.shape[0]} != n_classes {n_classes}")
    groups = build_train_perch_class_groups(train_class_present, mapped)
    fold_splits = list_group_oof_splits_fn(train_pack_proto, len(models))
    if len(fold_splits) != len(models):
        raise ValueError(f"fold_splits {len(fold_splits)} != models {len(models)}")

    fold_group_stats: dict[str, list[tuple[float, float]]] = {g: [] for g in ("A", "B", "C", "D")}
    for fold_i, ((_, va_idx), model) in enumerate(zip(fold_splits, models), start=1):
        va = subset_pack(train_pack_proto, va_idx)
        va_site_t = torch.tensor(va.site_ids, dtype=torch.long, device=device).clamp(0, model.site_emb.num_embeddings - 1)
        va_hour_t = torch.tensor(va.hour_ids, dtype=torch.long, device=device)
        va_year_t = torch.tensor(va.year_ids, dtype=torch.long, device=device).clamp(0, year_vocab_size - 1)
        va_ds_t = torch.tensor(va.doy_sin, dtype=torch.float32, device=device)
        va_dc_t = torch.tensor(va.doy_cos, dtype=torch.float32, device=device)
        va_te_t = None
        if perch_family_te_teacher is not None:
            va_te_t = torch.tensor(
                np.asarray(perch_family_te_teacher[va_idx], dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )

        model.eval()
        with torch.no_grad():
            va_out_t, _, _ = model(
                torch.tensor(va.emb, dtype=torch.float32, device=device),
                torch.tensor(va.logits, dtype=torch.float32, device=device),
                va_site_t,
                va_hour_t,
                va_year_t,
                va_ds_t,
                va_dc_t,
                va_te_t,
            )
        va_out = va_out_t.detach().cpu().numpy().astype(np.float32)
        alpha_c = torch.sigmoid(model.fusion_alpha).detach().cpu().numpy().astype(np.float32)
        alpha_denom = np.clip(alpha_c, 1e-6, 1.0)

        perch_eff = np.asarray(va.logits, dtype=np.float32)
        sim_est = (va_out - (1.0 - alpha_c[None, None, :]) * perch_eff) / alpha_denom[None, None, :]
        sim_cls = sim_est.mean(axis=(0, 1)).astype(np.float32)

        for g in ("A", "B", "C", "D"):
            idx = groups[g]
            if idx.size == 0:
                fold_group_stats[g].append((float("nan"), float("nan")))
                continue
            fold_group_stats[g].append((float(np.mean(sim_cls[idx])), float(np.mean(alpha_c[idx]))))

    def _fold_mean(vals: list[tuple[float, float]], part: int) -> float:
        arr = np.asarray([v[part] for v in vals], dtype=np.float64)
        return float(np.nanmean(arr)) if arr.size > 0 and np.any(np.isfinite(arr)) else float("nan")

    log_fn(
        "[ProtoSSM Sim/Alpha] 5-fold mean "
        f"A(sim={_fold_mean(fold_group_stats['A'], 0):.4f},alpha={_fold_mean(fold_group_stats['A'], 1):.4f}) "
        f"B(sim={_fold_mean(fold_group_stats['B'], 0):.4f},alpha={_fold_mean(fold_group_stats['B'], 1):.4f}) "
        f"C(sim={_fold_mean(fold_group_stats['C'], 0):.4f},alpha={_fold_mean(fold_group_stats['C'], 1):.4f}) "
        f"D(sim={_fold_mean(fold_group_stats['D'], 0):.4f},alpha={_fold_mean(fold_group_stats['D'], 1):.4f})"
    )


def log_file_level_top1_change_ratio(
    tag: str,
    pre_probs_3d: np.ndarray,
    post_probs_3d: np.ndarray,
    class_cols: list[str],
    masks_3d: np.ndarray | None = None,
    log_fn: Callable[..., None] = print,
) -> None:
    """Log file-level top-1 species change ratio before/after residual correction."""
    pre = np.asarray(pre_probs_3d, dtype=np.float32)
    post = np.asarray(post_probs_3d, dtype=np.float32)
    if pre.shape != post.shape or pre.ndim != 3:
        raise ValueError(
            f"Invalid pre/post shape for file-level top1 change ratio: "
            f"pre={pre.shape}, post={post.shape}"
        )
    n_files, _, n_classes = pre.shape
    if n_files <= 0:
        log_fn(f"[{tag}] File-level top1 change ratio: 0/0 (0.0000)")
        return

    pre_window = pre.copy()
    post_window = post.copy()
    valid_files = np.ones(n_files, dtype=bool)
    if masks_3d is not None:
        masks = np.asarray(masks_3d)
        if masks.shape[0] != n_files or masks.shape[1] != pre.shape[1]:
            raise ValueError(
                f"Invalid mask shape for file-level top1 change ratio: "
                f"mask={masks.shape}, probs={pre.shape}"
            )
        if masks.ndim == 2:
            window_valid = masks > 0
        elif masks.ndim == 3 and masks.shape[2] == 1:
            window_valid = np.squeeze(masks, axis=2) > 0
        elif masks.ndim == 3 and masks.shape[2] == n_classes:
            window_valid = np.any(masks > 0, axis=2)
        else:
            raise ValueError(
                f"Unsupported mask shape for file-level top1 change ratio: {masks.shape}"
            )
        valid_files = np.any(window_valid, axis=1)
        pre_window = np.where(window_valid[:, :, None], pre_window, -np.inf)
        post_window = np.where(window_valid[:, :, None], post_window, -np.inf)

    pre_file_scores = np.max(pre_window, axis=1)
    post_file_scores = np.max(post_window, axis=1)
    if not np.all(valid_files):
        pre_file_scores[~valid_files] = np.max(pre[~valid_files], axis=1)
        post_file_scores[~valid_files] = np.max(post[~valid_files], axis=1)

    pre_top_idx = np.argmax(pre_file_scores, axis=1)
    post_top_idx = np.argmax(post_file_scores, axis=1)
    changed = pre_top_idx != post_top_idx
    changed_count = int(np.sum(changed))
    ratio = float(changed_count / n_files)

    if changed_count > 0:
        sample_idx = int(np.where(changed)[0][0])
        pre_label = class_cols[int(pre_top_idx[sample_idx])]
        post_label = class_cols[int(post_top_idx[sample_idx])]
        log_fn(
            f"[{tag}] File-level top1 changed ratio: {changed_count}/{n_files} ({ratio:.4f}) "
            f"| sample_change={pre_label}->{post_label}"
        )
    else:
        log_fn(f"[{tag}] File-level top1 changed ratio: 0/{n_files} (0.0000)")


def _pearson_r_token_masked_flat(va: np.ndarray, vb: np.ndarray) -> str:
    """Return formatted Pearson r, ``nan``, or ``-`` for empty/too-short slices."""

    if int(va.size) < 2:
        return "-"
    sa = float(np.std(va))
    sb = float(np.std(vb))
    if sa < 1e-12 or sb < 1e-12:
        return "nan"
    return f"{float(np.corrcoef(va, vb)[0, 1]):.6f}"


def log_masked_pearson_corr_prob_tensors_3d_one_line(
    probs_a_3d: np.ndarray,
    probs_b_3d: np.ndarray,
    masks_3d: np.ndarray,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    *,
    tag: str,
    log_fn: Callable[..., None],
) -> None:
    """Log one Pearson r over all classes plus A/B/C/D train x Perch groups on a single line.

    Format: ``[corr] <tag> r=<all> A=... B=... C=... D=...`` where ``-`` means no classes/too few pairs.

    probs_a / probs_b: (files, windows, classes) probabilities; same mask rules as postprocess.
    """
    a = np.asarray(probs_a_3d, dtype=np.float64)
    b = np.asarray(probs_b_3d, dtype=np.float64)
    if a.ndim != 3 or b.ndim != 3 or a.shape != b.shape:
        log_fn(f"[corr] {tag}: bad shapes a={probs_a_3d.shape}, b={probs_b_3d.shape}")
        return
    m_in = np.asarray(masks_3d)
    if m_in.ndim == 3:
        m_bw = (m_in[:, :, 0] > 0.5).astype(np.float64)
    elif m_in.ndim == 2:
        m_bw = (m_in > 0.5).astype(np.float64)
    else:
        log_fn(f"[corr] {tag}: unsupported masks_3d.ndim={m_in.ndim}")
        return
    n_f, nw, nc = a.shape
    if m_bw.shape != (n_f, nw):
        log_fn(f"[corr] {tag}: mask_hw {m_bw.shape} vs probs {(n_f, nw)}")
        return
    sel_w = np.repeat((m_bw.reshape(-1) > 0.5), int(nc))
    va_all = a.reshape(-1)[sel_w]
    vb_all = b.reshape(-1)[sel_w]
    if int(va_all.size) < 2:
        return
    r_all = _pearson_r_token_masked_flat(va_all, vb_all)

    groups = build_train_perch_class_groups(train_class_present, perch_class_mapped)
    a_flat = a.reshape(-1, nc)
    b_flat = b.reshape(-1, nc)
    m_row = (m_bw.reshape(-1) > 0.5)
    parts: list[str] = []
    for gkey in ("A", "B", "C", "D"):
        idx = np.asarray(groups[gkey], dtype=np.int64)
        if idx.size == 0:
            tok = "-"
        else:
            va_g = a_flat[m_row][:, idx].reshape(-1)
            vb_g = b_flat[m_row][:, idx].reshape(-1)
            tok = _pearson_r_token_masked_flat(va_g, vb_g)
        parts.append(f"{gkey}={tok}")

    log_fn(f"[corr] {tag} r={r_all} {' '.join(parts)}")


def run_oof_diagnostic_pipeline(
    *,
    compute_diagnostic_auc: bool,
    fused_3d: np.ndarray,
    oof_final_probs: np.ndarray,
    train_pack: PackedSet,
    oof_keep_train_row_mask_flat: np.ndarray,
    res_models: list[Any],
    res_fold_best_losses_post: list[float],
    n_classes: int,
    primary_labels: list[str],
    model_oof_preds: dict[str, np.ndarray],
    class_group_ss_base: np.ndarray,
    class_meta_catalog: ClassMetaCatalog,
    perch_class_mapped: np.ndarray,
    taxonomy_df: pd.DataFrame | None,
    base_dir: Path,
    output_dir: Path,
    stage1_proto_oof_aligned_2d: np.ndarray | None,
    stage2_proto_oof_aligned_2d: np.ndarray | None,
    cab_oof_2d: np.ndarray | None,
    oof_pre_tax_smooth: np.ndarray | None = None,
    cab_mass_per_class: np.ndarray | None,
    n_ss_rows_base: int,
    cfg: BaseCFG,
    apply_cfg_temporal_prob_smooth_fn: Callable[..., np.ndarray],
    post_topn_fusion_with_events_fn: Callable[..., tuple[np.ndarray, dict[str, Any]]],
    list_group_oof_splits_fn: Callable[..., Any],
    w_sed_by_class: np.ndarray,
    sed_oof_flat: np.ndarray | None,
    rank_power_mask: np.ndarray,
    ridgecv_log_lines: list[str] | None = None,
    pseudo_iter_fuse_after_stack_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    log_fn: Callable[..., None],
) -> np.ndarray | None:
    """Run OOF diagnostic AUC stages and export wide per-class AUC CSV.

    ``fused_3d`` is the Proto trunk (pre topn); CAB / distilled SED ONNX merge only after ``apply_final_postprocess`` when enabled.
    ``w_sed_by_class`` and ``sed_oof_flat`` must come from the main train/infer path (no SED ONNX in this module).
    Returns ``sed_oof_flat`` echo for optional ``oofcv5_sed_predictions.csv`` export.

    **Stdout ordering (VERBOSE):** logs follow the same operator order as ``birdclef2026-train-infer._run_full_inference``:
    assembled Proto trunk ``prob_base`` (``oof_final_probs``) first, optional SED OOF branch metrics, then an optional
    **attribution-only** ResidualSSM block, temporal smooth, PostProcessMul, deferred ``[ridgecv]`` lines from the main
    path (``ridgecv_log_lines``), then CAB/SED correlation and fusion.

    PIPELINE_INVARIANT_SUBMIT_MATCH (do not regress):
        OOF metrics label "Stage 3" as temporal smooth (if any) plus ``post_process_mul`` on the Proto trunk
        (``prob_stage3_plain``). CAB then SED branch fusion use that outlet as the main branch, then optional
        pseudo-iter rank fusion (``pseudo_iter_fuse_after_stack_fn``), then ``power_alpha``, then optional
        ``rank_power_mul`` on the fused tensor (decoupled CFG).
        Notebook submit path ``birdclef2026-train-infer._run_full_inference`` must keep the same operator order.
        Fusing CAB on a different trunk stage than diagnostics silently invalidates LB vs OOF.
    """

    use_proto_trunk: bool = bool(cfg.use_proto)
    use_smooth: bool = bool(cfg.use_temporal_prob_smooth) and use_proto_trunk
    post_mul_mode: str = str(cfg.post_process_mul).strip().lower()
    use_post_mul: bool = (post_mul_mode != "none") and use_proto_trunk
    rank_mul_mode: str = str(cfg.rank_power_mul).strip().lower()
    use_rank_power_mul: bool = (rank_mul_mode != "none") and use_proto_trunk
    res_cfg_enabled: bool = bool(cfg.residual_ssm.enabled) and use_proto_trunk
    res_diag_tag = "OOF ResidualSSM"
    res_delta_lbl = "delta_vs_pre_residual"
    trunk_corr_tag = "SSM" if use_proto_trunk else "trunk"
    cab_diag_tag = "[SSM + CAB]" if use_proto_trunk else "[CAB]"
    sed_only_diag_tag = "[SSM + SED]" if use_proto_trunk else "[SED]"
    sed_cab_diag_tag = "[SSM + CAB + SED]" if use_proto_trunk else "[CAB + SED]"
    pseudo_iter_diag_tag = "[SSM + CAB + SED + PseudoIter]" if use_proto_trunk else "[CAB + SED + PseudoIter]"
    # Trunk-only residual: when enabled, ``oof_final_probs`` already includes ResidualSSM (see train script); else equals ``fused_3d``.
    # See docstring: PIPELINE_INVARIANT_SUBMIT_MATCH — CAB/SED branch order must match ``_run_full_inference``.

    if not compute_diagnostic_auc:
        return None

    class_group_g = np.asarray(class_group_ss_base).reshape(-1)
    class_has_ss_train_label = class_group_has_ss_train_label(class_group_g)
    w_sed_by_class = np.asarray(w_sed_by_class, dtype=np.float32).reshape(-1)
    if int(w_sed_by_class.size) != int(n_classes):
        raise ValueError(f"w_sed_by_class length {w_sed_by_class.size} != n_classes {n_classes}")

    # Proto trunk probabilities: ``prob_base`` is the active trunk entering TemporalSmooth (== ``oof_final_probs`` when
    # residual is enabled, else == ``fused_3d``). ``prob_pre_residual`` is the pre-ResidualSSM trunk snapshot.
    prob_pre_residual = fused_3d.astype(np.float32)
    use_post_stack_residual_eval = bool(res_cfg_enabled)
    prob_base = oof_final_probs if use_post_stack_residual_eval else prob_pre_residual
    eval_masks_3d = train_pack.masks
    if bool(cfg.aug.enabled):
        eval_masks_3d = eval_masks_3d * oof_keep_train_row_mask_flat.reshape(train_pack.masks.shape).astype(np.float32)

    auc_ens = macro_auc_masked_packed(prob_base, train_pack.labels, eval_masks_3d)
    if use_proto_trunk:
        post_order = "TemporalSmooth -> PostProcessMul -> CAB -> SED"
        if pseudo_iter_fuse_after_stack_fn is not None:
            post_order += " -> PseudoIter"
        post_order += " -> power"
        if use_rank_power_mul:
            post_order += " -> RankPowerMul"
        if res_cfg_enabled:
            log_fn(
                "[OOF Pipeline] Proto trunk operator order: pseudo two-stage blend -> ResidualSSM(blended trunk) -> "
                f"prob_base; then {post_order}"
            )
        else:
            log_fn(
                "[OOF Pipeline] Proto trunk operator order: pseudo two-stage blend (ResidualSSM off) -> prob_base; "
                f"then {post_order}"
            )
        trunk_diag = format_masked_diag_metrics(train_pack.labels, prob_base, eval_masks_3d)
        log_fn(f"[OOF Proto trunk] Global macro_auc={auc_ens:.4f} | {trunk_diag}")
        log_fn(
            "[OOF Proto trunk] "
            + format_grouped_macro_auc_metrics(
                train_pack.labels,
                prob_base,
                eval_masks_3d,
                train_class_present=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
            )
        )

    want_sed_oof = (
        sed_oof_flat is not None
        and bool(cfg.stack.sed_enable)
        and float(np.max(w_sed_by_class)) > 1e-12
    )
    sed_flat_main, sed_3d_main = _sed_oof_tensors_from_main_path(
        sed_oof_flat, train_pack=train_pack, n_classes=n_classes
    )
    if want_sed_oof and sed_3d_main is not None:
        log_sed_oof_branch_metrics(
            train_pack,
            sed_3d_main,
            eval_masks_3d,
            class_has_ss_train_label,
            perch_class_mapped,
            log_fn=log_fn,
        )

    if use_post_stack_residual_eval:
        prob_res = oof_pre_tax_smooth if oof_pre_tax_smooth is not None else prob_base
        auc_pre_res = macro_auc_masked_packed(prob_pre_residual, train_pack.labels, eval_masks_3d)
        auc_post_res = float(macro_auc_masked_packed(prob_res, train_pack.labels, eval_masks_3d))
        fold_splits_post = list_group_oof_splits_fn(train_pack, len(res_models))
        log_fn(
            f"[{res_diag_tag}: attribution] Offline AUC deltas vs trunk snapshot ({res_delta_lbl}); "
            "ResidualSSM is not re-trained here (fold val_loss values are from the earlier fit pass)."
        )
        log_residual_fold_metrics(
            tag=res_diag_tag,
            fold_splits=fold_splits_post,
            labels_3d=train_pack.labels,
            pre_probs_3d=prob_pre_residual,
            post_probs_3d=prob_res,
            eval_masks_3d=eval_masks_3d,
            n_classes=n_classes,
            best_losses=res_fold_best_losses_post,
            delta_label=res_delta_lbl,
            log_fn=log_fn,
        )
        log_fn(
            f"[{res_diag_tag}: attribution] Global macro_auc={auc_post_res:.4f} "
            f"({res_delta_lbl}={auc_post_res-auc_pre_res:+.4f})"
        )
        log_file_level_top1_change_ratio(
            tag=res_diag_tag,
            pre_probs_3d=prob_pre_residual,
            post_probs_3d=prob_res,
            class_cols=primary_labels,
            masks_3d=eval_masks_3d,
            log_fn=log_fn,
        )

    prob_after_smooth = prob_base
    auc_after_smooth = auc_ens
    if use_smooth:
        prob_after_smooth = apply_cfg_temporal_prob_smooth_fn(
            prob_base,
            primary_labels,
            taxonomy_df,
            cfg=cfg,
            masks_3d=eval_masks_3d,
        ).astype(np.float32)
        auc_after_smooth = macro_auc_masked_packed(prob_after_smooth, train_pack.labels, eval_masks_3d)
        smooth_diag = format_masked_diag_metrics(train_pack.labels, prob_after_smooth, eval_masks_3d)
        log_fn(
            f"[OOF TemporalSmooth] Global macro_auc: {auc_after_smooth:.4f} "
            f"(delta={auc_after_smooth-auc_ens:+.4f}) | {smooth_diag}"
        )
        log_fn(
            "[OOF TemporalSmooth] "
            + format_grouped_macro_auc_metrics(
                train_pack.labels,
                prob_after_smooth,
                eval_masks_3d,
                train_class_present=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
            )
        )
    else:
        log_fn("[OOF TemporalSmooth] skipped (use_temporal_prob_smooth=False)")

    if not use_post_mul and ridgecv_log_lines:
        log_ridgecv_fit_lines(ridgecv_log_lines, log_fn)

    # --- Late distilled SED: mel + ONNX only for fuse-after-postprocess (ordering matches inference). ---
    sed_flat_export: np.ndarray | None = None
    sed_oof_probs_3d: np.ndarray | None = None
    prob_stage3_plain: np.ndarray | None = None
    prob_stage3_blend_sed: np.ndarray | None = None
    prob_stage3_blend_cab: np.ndarray | None = None
    # Wide-table ``auc_topn`` source: trunk after ``post_process_mul`` (pre stack fusion).
    prob_auc_topn_3d: np.ndarray | None = None
    # Fused stack outlet before submit-only Gates / sonotype / row-wise (matches ``_run_full_inference`` + rank_power_mul).
    oof_pre_submit_inlet_3d: np.ndarray | None = None
    prob_pre_submit_final_3d: np.ndarray | None = None
    # CAB branch probs fused after topn (prob space, optional axis-1 Gaussian); for SED vs CAB correlation only.
    oof_post_topn_cab_probs_3d_for_corr: np.ndarray | None = None
    auc_cab_post_topn: float | None = None
    cab_probs_3d_for_stack: np.ndarray | None = None
    if cab_oof_2d is not None:
        cab_flat = np.asarray(cab_oof_2d, dtype=np.float32)
        cab_probs_3d = cab_flat.reshape(train_pack.labels.shape).astype(np.float32, copy=False)
        cab_probs_3d_for_stack = np.asarray(cab_probs_3d, dtype=np.float32)
        oof_post_topn_cab_probs_3d_for_corr = np.asarray(cab_probs_3d, dtype=np.float32)
    if use_post_mul:
        # PostProcessMul only here; temporal smooth already applied above when ``use_smooth``.
        p_stage3_in = prob_after_smooth if use_smooth else prob_base
        prob_stage3_plain = apply_post_process_mul_probs_3d(
            p_stage3_in,
            cfg=cfg,
            masks_3d=eval_masks_3d,
        ).astype(np.float32)
        auc_stage3_plain = macro_auc_masked_packed(prob_stage3_plain, train_pack.labels, eval_masks_3d)

        post_plain_diag = format_masked_diag_metrics(train_pack.labels, prob_stage3_plain, eval_masks_3d)
        log_fn(
            f"[OOF PostProcessMul] Global macro_auc: {auc_stage3_plain:.6f} "
            f"(delta={auc_stage3_plain-auc_after_smooth:+.4f}, mode={post_mul_mode}) "
            f"(same baseline as disabling distilled SED ONNX) | {post_plain_diag}"
        )
        log_fn(
            "[OOF PostProcessMul] "
            + format_grouped_macro_auc_metrics(
                train_pack.labels,
                prob_stage3_plain,
                eval_masks_3d,
                train_class_present=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
            )
        )

        if ridgecv_log_lines:
            log_ridgecv_fit_lines(ridgecv_log_lines, log_fn)

        # Corr / topn fusion: Gaussian-smoothed SED (same inlet as inference and ``build_stack_fusion_inlet_probs_3d``).
        sed_3d_fusion: np.ndarray | None = _sed_probs_at_stack_fusion_inlet(sed_3d_main, cfg=cfg)
        if want_sed_oof and sed_3d_fusion is not None:
            sed_flat_export = sed_flat_main
            sed_oof_probs_3d = sed_3d_fusion
            if use_proto_trunk and oof_post_topn_cab_probs_3d_for_corr is not None:
                log_masked_pearson_corr_prob_tensors_3d_one_line(
                    oof_post_topn_cab_probs_3d_for_corr,
                    np.asarray(prob_stage3_plain, dtype=np.float32),
                    eval_masks_3d,
                    class_has_ss_train_label,
                    perch_class_mapped,
                    tag=f"CAB vs {trunk_corr_tag}",
                    log_fn=log_fn,
                )
            if use_proto_trunk:
                log_masked_pearson_corr_prob_tensors_3d_one_line(
                    np.asarray(sed_3d_fusion, dtype=np.float32),
                    np.asarray(prob_stage3_plain, dtype=np.float32),
                    eval_masks_3d,
                    class_has_ss_train_label,
                    perch_class_mapped,
                    tag=f"SED vs {trunk_corr_tag}",
                    log_fn=log_fn,
                )
            if oof_post_topn_cab_probs_3d_for_corr is not None:
                log_masked_pearson_corr_prob_tensors_3d_one_line(
                    np.asarray(sed_3d_fusion, dtype=np.float32),
                    oof_post_topn_cab_probs_3d_for_corr,
                    eval_masks_3d,
                    class_has_ss_train_label,
                    perch_class_mapped,
                    tag="SED vs CAB",
                    log_fn=log_fn,
                )
        elif use_proto_trunk and oof_post_topn_cab_probs_3d_for_corr is not None and prob_stage3_plain is not None:
                log_masked_pearson_corr_prob_tensors_3d_one_line(
                    oof_post_topn_cab_probs_3d_for_corr,
                    np.asarray(prob_stage3_plain, dtype=np.float32),
                    eval_masks_3d,
                    class_has_ss_train_label,
                    perch_class_mapped,
                    tag=f"CAB vs {trunk_corr_tag}",
                    log_fn=log_fn,
                )

        if post_mul_mode == "topn" and prob_stage3_plain is not None:
            stage3_fused_probs, fusion_events = post_topn_fusion_with_events_fn(
                np.asarray(prob_stage3_plain, dtype=np.float32),
                include_trunk=bool(use_proto_trunk),
                cab_probs_3d=np.asarray(cab_probs_3d_for_stack, dtype=np.float32)
                if cab_probs_3d_for_stack is not None
                else None,
                sed_probs_3d=(
                    np.asarray(sed_3d_fusion, dtype=np.float32) if sed_3d_fusion is not None else None
                ),
                w_cab=(
                    np.asarray(cab_mass_per_class, dtype=np.float32)
                    if cab_mass_per_class is not None
                    else np.zeros((int(prob_stage3_plain.shape[-1]),), dtype=np.float32)
                ),
                w_sed=w_sed_by_class,
                rank_eps=float(cfg.stack.rank_eps),
            )
            prob_fused_after_stack = np.asarray(stage3_fused_probs, dtype=np.float32)
            log_fn(
                "[fusion-events] "
                f"post_process_mul=topn "
                f"applied_cab={bool(fusion_events['applied_cab'])} "
                f"applied_sed={bool(fusion_events['applied_sed'])} "
                f"used_fuse_trunk_cab_sed_probs_rank={bool(fusion_events['used_fuse_trunk_cab_sed_probs_rank'])}"
            )
            prob_stage3_blend_cab = (
                np.asarray(fusion_events["cab_fused_probs_3d"], dtype=np.float32)
                if fusion_events["cab_fused_probs_3d"] is not None
                else None
            )
            if bool(fusion_events["applied_cab"]) and prob_stage3_blend_cab is not None:
                auc_cab_post_topn = macro_auc_masked_packed(prob_stage3_blend_cab, train_pack.labels, eval_masks_3d)
                log_fn(
                    f"{cab_diag_tag} Global macro_auc: {auc_cab_post_topn:.6f} "
                    f"(delta_vs_post_process_mul_plain={auc_cab_post_topn-auc_stage3_plain:+.4f}, mode={post_mul_mode})"
                )
                log_fn(
                    f"{cab_diag_tag} "
                    + format_grouped_macro_auc_metrics(
                        train_pack.labels,
                        prob_stage3_blend_cab,
                        eval_masks_3d,
                        train_class_present=class_has_ss_train_label,
                        perch_class_mapped=perch_class_mapped,
                    )
                )
            if bool(fusion_events["applied_sed"]):
                prob_blend_for_log = prob_fused_after_stack
                auc_blend = macro_auc_masked_packed(prob_blend_for_log, train_pack.labels, eval_masks_3d)
                blend_diag = format_masked_diag_metrics(train_pack.labels, prob_blend_for_log, eval_masks_3d)
                if bool(fusion_events["used_fuse_trunk_cab_sed_probs_rank"]):
                    _delta_base = auc_stage3_plain
                    _delta_label = "delta_vs_post_topn_plain"
                else:
                    _delta_base = auc_cab_post_topn if prob_stage3_blend_cab is not None else auc_stage3_plain
                    _delta_label = (
                        "delta_vs_cab_post_topn"
                        if prob_stage3_blend_cab is not None
                        else "delta_vs_post_process_mul_plain"
                    )
                final_fusion_tag = sed_cab_diag_tag if bool(fusion_events["applied_cab"]) else sed_only_diag_tag
                _blend_stage = "after_stack_fusion"
                log_fn(
                    f"{final_fusion_tag} Global macro_auc: {auc_blend:.6f} "
                    f"({_delta_label}={auc_blend-_delta_base:+.4f}, mode={post_mul_mode}, "
                    f"stage={_blend_stage}) | {blend_diag}"
                )
                log_fn(
                    f"{final_fusion_tag} "
                    + format_grouped_macro_auc_metrics(
                        train_pack.labels,
                        prob_blend_for_log,
                        eval_masks_3d,
                        train_class_present=class_has_ss_train_label,
                        perch_class_mapped=perch_class_mapped,
                    )
                )
            if pseudo_iter_fuse_after_stack_fn is not None:
                auc_stack_only = macro_auc_masked_packed(prob_fused_after_stack, train_pack.labels, eval_masks_3d)
                prob_fused_after_stack = np.asarray(
                    pseudo_iter_fuse_after_stack_fn(prob_fused_after_stack), dtype=np.float32
                )
                auc_pseudo_iter = macro_auc_masked_packed(prob_fused_after_stack, train_pack.labels, eval_masks_3d)
                pseudo_diag = format_masked_diag_metrics(train_pack.labels, prob_fused_after_stack, eval_masks_3d)
                log_fn(
                    f"{pseudo_iter_diag_tag} Global macro_auc: {auc_pseudo_iter:.6f} "
                    f"(delta_vs_stack={auc_pseudo_iter - auc_stack_only:+.4f}, mode={post_mul_mode}, "
                    f"stage=after_pseudo_iter_rank_fusion) | {pseudo_diag}"
                )
                log_fn(
                    f"{pseudo_iter_diag_tag} "
                    + format_grouped_macro_auc_metrics(
                        train_pack.labels,
                        prob_fused_after_stack,
                        eval_masks_3d,
                        train_class_present=class_has_ss_train_label,
                        perch_class_mapped=perch_class_mapped,
                    )
                )
            fused_after_power = apply_power_sharpen_probs_3d(
                prob_fused_after_stack, alpha=float(cfg.power_alpha)
            ).astype(np.float32)
            if use_rank_power_mul:
                stage3_fused_probs = _apply_rank_power_mul_oof_stage(
                    fused_after_power,
                    cfg=cfg,
                    train_pack=train_pack,
                    eval_masks_3d=eval_masks_3d,
                    class_has_ss_train_label=class_has_ss_train_label,
                    perch_class_mapped=perch_class_mapped,
                    log_fn=log_fn,
                )
                prob_auc_topn_3d = np.asarray(stage3_fused_probs, dtype=np.float32)
            else:
                stage3_fused_probs = fused_after_power
            oof_pre_submit_inlet_3d = np.asarray(stage3_fused_probs, dtype=np.float32)
            if bool(fusion_events["applied_sed"]):
                prob_stage3_blend_sed = oof_pre_submit_inlet_3d

    else:
        log_fn("[OOF PostProcessMul] skipped (post_process_mul=none)")
        sed_3d_fusion: np.ndarray | None = _sed_probs_at_stack_fusion_inlet(sed_3d_main, cfg=cfg)
        if want_sed_oof and sed_3d_fusion is not None:
            sed_flat_export = sed_flat_main
            sed_oof_probs_3d = sed_3d_fusion
            if use_proto_trunk and oof_post_topn_cab_probs_3d_for_corr is not None:
                log_masked_pearson_corr_prob_tensors_3d_one_line(
                    oof_post_topn_cab_probs_3d_for_corr,
                    np.asarray(prob_base, dtype=np.float32),
                    eval_masks_3d,
                    class_has_ss_train_label,
                    perch_class_mapped,
                    tag=f"CAB vs {trunk_corr_tag}",
                    log_fn=log_fn,
                )
            if use_proto_trunk:
                log_masked_pearson_corr_prob_tensors_3d_one_line(
                    np.asarray(sed_3d_fusion, dtype=np.float32),
                    np.asarray(prob_base, dtype=np.float32),
                    eval_masks_3d,
                    class_has_ss_train_label,
                    perch_class_mapped,
                    tag=f"SED vs {trunk_corr_tag}",
                    log_fn=log_fn,
                )
            if oof_post_topn_cab_probs_3d_for_corr is not None:
                log_masked_pearson_corr_prob_tensors_3d_one_line(
                    np.asarray(sed_3d_fusion, dtype=np.float32),
                    oof_post_topn_cab_probs_3d_for_corr,
                    eval_masks_3d,
                    class_has_ss_train_label,
                    perch_class_mapped,
                    tag="SED vs CAB",
                    log_fn=log_fn,
                )
        stage3_fused_probs_none, fusion_events_none = post_topn_fusion_with_events_fn(
            np.asarray(prob_base, dtype=np.float32),
            include_trunk=bool(use_proto_trunk),
            cab_probs_3d=np.asarray(cab_probs_3d_for_stack, dtype=np.float32) if cab_probs_3d_for_stack is not None else None,
            sed_probs_3d=(
                np.asarray(sed_3d_fusion, dtype=np.float32) if sed_3d_fusion is not None else None
            ),
            w_cab=(
                np.asarray(cab_mass_per_class, dtype=np.float32)
                if cab_mass_per_class is not None
                else np.zeros((int(prob_base.shape[-1]),), dtype=np.float32)
            ),
            w_sed=w_sed_by_class,
            rank_eps=float(cfg.stack.rank_eps),
        )
        prob_fused_none_after_stack = np.asarray(stage3_fused_probs_none, dtype=np.float32)
        log_fn(
            "[fusion-events] "
            f"post_process_mul=none "
            f"applied_cab={bool(fusion_events_none['applied_cab'])} "
            f"applied_sed={bool(fusion_events_none['applied_sed'])} "
            f"used_fuse_trunk_cab_sed_probs_rank={bool(fusion_events_none['used_fuse_trunk_cab_sed_probs_rank'])}"
        )
        prob_stage3_blend_cab = (
            np.asarray(fusion_events_none["cab_fused_probs_3d"], dtype=np.float32)
            if fusion_events_none["cab_fused_probs_3d"] is not None
            else None
        )
        if bool(fusion_events_none["applied_cab"]) and prob_stage3_blend_cab is not None:
            auc_cab_post_topn = macro_auc_masked_packed(prob_stage3_blend_cab, train_pack.labels, eval_masks_3d)
            log_fn(
                f"{cab_diag_tag} Global macro_auc: {auc_cab_post_topn:.6f} "
                "(post_process_mul=none)"
            )
            log_fn(
                f"{cab_diag_tag} "
                + format_grouped_macro_auc_metrics(
                    train_pack.labels,
                    prob_stage3_blend_cab,
                    eval_masks_3d,
                    train_class_present=class_has_ss_train_label,
                    perch_class_mapped=perch_class_mapped,
                )
            )
        if bool(fusion_events_none["applied_sed"]):
            prob_blend_none_for_log = prob_fused_none_after_stack
            auc_blend = macro_auc_masked_packed(prob_blend_none_for_log, train_pack.labels, eval_masks_3d)
            blend_diag = format_masked_diag_metrics(train_pack.labels, prob_blend_none_for_log, eval_masks_3d)
            final_fusion_tag = sed_cab_diag_tag if bool(fusion_events_none["applied_cab"]) else sed_only_diag_tag
            log_fn(
                f"{final_fusion_tag} Global macro_auc: {auc_blend:.6f} "
                f"(stage=after_stack_fusion) | {blend_diag}"
            )
            log_fn(
                f"{final_fusion_tag} "
                + format_grouped_macro_auc_metrics(
                    train_pack.labels,
                    prob_blend_none_for_log,
                    eval_masks_3d,
                    train_class_present=class_has_ss_train_label,
                    perch_class_mapped=perch_class_mapped,
                )
            )
        if pseudo_iter_fuse_after_stack_fn is not None:
            auc_stack_only = macro_auc_masked_packed(prob_fused_none_after_stack, train_pack.labels, eval_masks_3d)
            prob_fused_none_after_stack = np.asarray(
                pseudo_iter_fuse_after_stack_fn(prob_fused_none_after_stack), dtype=np.float32
            )
            auc_pseudo_iter = macro_auc_masked_packed(prob_fused_none_after_stack, train_pack.labels, eval_masks_3d)
            pseudo_diag = format_masked_diag_metrics(train_pack.labels, prob_fused_none_after_stack, eval_masks_3d)
            log_fn(
                f"{pseudo_iter_diag_tag} Global macro_auc: {auc_pseudo_iter:.6f} "
                f"(delta_vs_stack={auc_pseudo_iter - auc_stack_only:+.4f}, post_process_mul=none, "
                f"stage=after_pseudo_iter_rank_fusion) | {pseudo_diag}"
            )
            log_fn(
                f"{pseudo_iter_diag_tag} "
                + format_grouped_macro_auc_metrics(
                    train_pack.labels,
                    prob_fused_none_after_stack,
                    eval_masks_3d,
                    train_class_present=class_has_ss_train_label,
                    perch_class_mapped=perch_class_mapped,
                )
            )
        fused_none_after_power = apply_power_sharpen_probs_3d(
            prob_fused_none_after_stack, alpha=float(cfg.power_alpha)
        ).astype(np.float32)
        if use_rank_power_mul:
            stage3_fused_probs_none = _apply_rank_power_mul_oof_stage(
                fused_none_after_power,
                cfg=cfg,
                train_pack=train_pack,
                eval_masks_3d=eval_masks_3d,
                class_has_ss_train_label=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
                log_fn=log_fn,
            )
        else:
            stage3_fused_probs_none = fused_none_after_power
        oof_pre_submit_inlet_3d = np.asarray(stage3_fused_probs_none, dtype=np.float32)
        if bool(fusion_events_none["applied_sed"]):
            prob_stage3_blend_sed = oof_pre_submit_inlet_3d

    if oof_pre_submit_inlet_3d is not None:
        _gate_csv_name = str(cfg.row_wise_gate_csv).strip()
        _gate_csv_path = (
            (output_dir / _gate_csv_name)
            if _gate_csv_name and row_wise_adaptive_class_gates_enabled(cfg)
            else None
        )
        prob_pre_submit_final_3d = log_oof_pre_submit_postprocess_auc(
            oof_pre_submit_inlet_3d,
            proto_probs_3d=prob_stage3_plain,
            sed_probs_3d=sed_oof_probs_3d,
            row_ids_2d=train_pack.row_ids_2d,
            primary_labels=list(primary_labels),
            cfg=cfg,
            rank_power_mask=rank_power_mask,
            class_meta_catalog=class_meta_catalog,
            train_pack=train_pack,
            eval_masks_3d=eval_masks_3d,
            class_has_ss_train_label=class_has_ss_train_label,
            perch_class_mapped=perch_class_mapped,
            log_fn=log_fn,
            row_wise_gate_csv_path=_gate_csv_path,
            taxonomy_df=taxonomy_df,
        )
        if _gate_csv_path is not None:
            log_fn(f"[OOF PreSubmit] row_wise gate audit CSV: {_gate_csv_path}")

    oof_labels_auc_path = output_dir / "oofcv5_labels_auc.csv"
    oof_lab_shape = train_pack.labels.shape
    oof_n_classes = int(oof_lab_shape[-1])

    def _oof_probs_2d_to_prob_3d(oof_2d: np.ndarray) -> np.ndarray:
        a = np.asarray(oof_2d, dtype=np.float32)
        return a.reshape(oof_lab_shape).astype(np.float32, copy=False)

    auc_prob_rows: list[tuple[str, np.ndarray | None, str]] = []
    proto_prob_3d: np.ndarray | None = None
    if stage1_proto_oof_aligned_2d is not None:
        auc_prob_rows.append(("auc_proto_stage1", _oof_probs_2d_to_prob_3d(stage1_proto_oof_aligned_2d), "auc"))
    if stage2_proto_oof_aligned_2d is not None:
        auc_prob_rows.append(("auc_proto_stage2", _oof_probs_2d_to_prob_3d(stage2_proto_oof_aligned_2d), "auc"))
    if "proto" in model_oof_preds:
        proto_prob_3d = _oof_probs_2d_to_prob_3d(model_oof_preds["proto"][:n_ss_rows_base])
        auc_prob_rows.append(("auc_proto", proto_prob_3d, "auc"))
    # Keep residual row adjacent to proto rows for clearer interpretation:
    # residual is the correction applied on top of proto branch output.
    if res_cfg_enabled:
        # Residual applied on Proto trunk tensor (aligned with ``prob_base`` for Stage 1 diagnostics).
        auc_prob_rows.append(("auc_residual", np.asarray(prob_base, dtype=np.float32), "auc"))
    else:
        auc_prob_rows.append(("auc_residual", None, "blank"))
    if "cab" in model_oof_preds:
        auc_prob_rows.append(("auc_cab", _oof_probs_2d_to_prob_3d(model_oof_preds["cab"][:n_ss_rows_base]), "auc"))
    post_topn_cab_active = post_mul_mode == "topn" and prob_stage3_blend_cab is not None
    has_cab_probe = "cab" in model_oof_preds
    # Wide-table ``auc_fused`` row: CAB·trunk blend when topn diagnostics ran; otherwise reuse Proto trunk to keep column shape stable.
    post_topn_cab_placeholder_3d: np.ndarray | None = None
    if has_cab_probe:
        post_topn_cab_placeholder_3d = (
            np.asarray(prob_stage3_blend_cab, dtype=np.float32)
            if prob_stage3_blend_cab is not None
            else np.asarray(prob_pre_residual, dtype=np.float32)
        )
        if not post_topn_cab_active:
            auc_prob_rows.append(("auc_fused", post_topn_cab_placeholder_3d, "auc"))

    if use_smooth:
        auc_prob_rows.append(("auc_smooth", np.asarray(prob_after_smooth, dtype=np.float32), "auc"))
    else:
        auc_prob_rows.append(("auc_smooth", None, "blank"))

    # Wide AUC CSV: auc_topn (plain Stage3 when ``post_process_mul=topn``), auc_sed, then blend column.
    if post_mul_mode == "topn" and prob_stage3_plain is not None:
        topn_row_3d = (
            np.asarray(prob_auc_topn_3d, dtype=np.float32)
            if prob_auc_topn_3d is not None
            else np.asarray(prob_stage3_plain, dtype=np.float32)
        )
        auc_prob_rows.append(("auc_topn", topn_row_3d, "auc"))
    else:
        auc_prob_rows.append(("auc_topn", None, "blank"))
    if post_topn_cab_active and post_topn_cab_placeholder_3d is not None:
        auc_prob_rows.append(("auc_fused", post_topn_cab_placeholder_3d, "auc"))
    if sed_oof_probs_3d is not None:
        auc_prob_rows.append(("auc_sed", np.asarray(sed_oof_probs_3d, dtype=np.float32), "auc"))
    if prob_stage3_blend_sed is not None:
        auc_prob_rows.append(("auc_stage3_blend_sed", np.asarray(prob_stage3_blend_sed, dtype=np.float32), "auc"))
    if prob_pre_submit_final_3d is not None:
        auc_prob_rows.append(
            ("auc_pre_submit_final", np.asarray(prob_pre_submit_final_3d, dtype=np.float32), "auc")
        )

    write_oofcv5_oof_labels_auc_wide_csv(
        oof_labels_auc_path,
        primary_labels=primary_labels,
        labels_3d=train_pack.labels,
        masks_3d=eval_masks_3d,
        train_class_present=class_has_ss_train_label,
        perch_class_mapped=perch_class_mapped,
        auc_prob_rows=auc_prob_rows,
        class_meta_catalog=class_meta_catalog,
    )
    log_fn(f"[info] OOF wide per-class AUC table saved: {oof_labels_auc_path}")

    return sed_flat_main


def log_probe_fold_auc(
    *,
    compute_diagnostic_auc: bool,
    mode: str,
    fold: int,
    n_splits: int,
    best_iter: int,
    val_idx: np.ndarray,
    y_va: np.ndarray,
    all_masks: np.ndarray,
    oof_probs: np.ndarray,
    fold_aucs: list[float],
    log_fn: Callable[..., None],
) -> None:
    """Log one probe fold AUC under mask-aware evaluation and append to fold_aucs."""
    if not compute_diagnostic_auc:
        return
    eval_mask = all_masks[val_idx] > 0.5
    fold_auc = macro_mask_fast_auc(y_va, oof_probs[val_idx], eval_mask)
    if not np.isnan(fold_auc):
        fold_aucs.append(float(fold_auc))
        log_fn(f"[OOF {mode}] fold={fold+1}/{n_splits} iter={best_iter} auc={fold_auc:.4f}")
    else:
        log_fn(f"[OOF {mode}] fold={fold+1}/{n_splits} iter={best_iter} auc=nan (no valid evaluation samples)")


def log_probe_oof_global_diagnostics(
    *,
    compute_diagnostic_auc: bool,
    out: dict[str, dict[str, Any]],
    all_masks: np.ndarray,
    y: np.ndarray,
    n_ss_rows: int,
    class_group: np.ndarray,
    perch_class_mapped: np.ndarray | None,
    cab_smooth_sigma: float,
    cab_smooth_n_windows: int,
    log_fn: Callable[..., None],
) -> None:
    """Log global/grouped diagnostics for CAB OOF on soundscape rows."""
    if not compute_diagnostic_auc:
        return

    ss_y = y[:n_ss_rows]
    ss_mask = all_masks[:n_ss_rows] > 0.5
    present_g = class_group_has_ss_train_label(class_group)

    for mode in ["cab"]:
        if out.get(mode):
            ss_probs = out[mode]["oof_probs"][:n_ss_rows]
            global_auc = macro_mask_fast_auc(ss_y, ss_probs, ss_mask)
            mean_fold_auc = float(np.mean(out[mode]["fold_aucs"])) if out[mode]["fold_aucs"] else float("nan")
            log_fn(f"[OOF {mode.upper()}] Soundscape Global macro_auc={global_auc:.4f} | Mean Fold AUCs={mean_fold_auc:.4f}")
            if perch_class_mapped is not None:
                group_auc_str = format_grouped_macro_auc_metrics(
                    ss_y,
                    ss_probs,
                    ss_mask.astype(np.float32),
                    train_class_present=present_g,
                    perch_class_mapped=perch_class_mapped,
                )
                log_fn(f"[OOF {mode.upper()}] {group_auc_str}")
            if mode == "cab" and float(cab_smooth_sigma) > 0.0:
                n_windows = int(cab_smooth_n_windows)
                if n_windows > 0 and int(ss_probs.shape[0]) % n_windows == 0:
                    from scipy.ndimage import gaussian_filter1d

                    cab_p3 = np.asarray(ss_probs, dtype=np.float32).reshape(-1, n_windows, ss_probs.shape[1])
                    cab_sm_flat = gaussian_filter1d(
                        cab_p3, sigma=float(cab_smooth_sigma), axis=1, mode="nearest"
                    ).astype(np.float32).reshape(ss_probs.shape[0], ss_probs.shape[1])
                    smooth_auc = macro_mask_fast_auc(ss_y, cab_sm_flat, ss_mask)
                    log_fn(
                        f"[OOF CAB smooth] Soundscape Global macro_auc={smooth_auc:.4f} | "
                        f"sigma={float(cab_smooth_sigma):.4f}"
                    )
                    if perch_class_mapped is not None:
                        smooth_group_auc_str = format_grouped_macro_auc_metrics(
                            ss_y,
                            cab_sm_flat,
                            ss_mask.astype(np.float32),
                            train_class_present=present_g,
                            perch_class_mapped=perch_class_mapped,
                        )
                        log_fn(f"[OOF CAB smooth] {smooth_group_auc_str}")


def log_grouped_value_stats(
    *,
    compute_diagnostic_auc: bool,
    values: np.ndarray,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    prefix: str,
    log_fn: Callable[..., None],
) -> None:
    """Log A/B/C/D grouped min/max/mean statistics for one per-class vector."""
    if not compute_diagnostic_auc:
        return
    present_g = np.asarray(train_class_present, dtype=bool).reshape(-1)
    mapped_g = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    grp_code_g = present_g.astype(np.int8) * 2 + mapped_g.astype(np.int8)  # A=0,B=1,C=2,D=3
    grp_name_g = np.array(["A", "B", "C", "D"], dtype=object)
    v = np.asarray(values, dtype=np.float32).reshape(-1)
    grp_parts: list[str] = []
    for gi, gn in enumerate(grp_name_g):
        sel = grp_code_g == gi
        if not np.any(sel):
            grp_parts.append(f"{gn}[n=0]")
            continue
        vg = v[sel]
        grp_parts.append(
            f"{gn}[n={int(np.sum(sel))}]"
            f"(min={float(np.min(vg)):.4f},max={float(np.max(vg)):.4f},mean={float(np.mean(vg)):.4f})"
        )
    log_fn(prefix + " ".join(grp_parts))
