# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # BirdCLEF 2026 — Iterative pseudo-label training
#
# Train four global ProtoSSM students (Iter 0-3) from a fixed seed pseudo-probability
# matrix. Each student is trained with Clean/Pseudo mixup, selected by pseudo eval BCE,
# then used to refresh predictions for the same fixed no-label row_id pool.

# %% [code] {"jupyter":{"outputs_hidden":false}}
from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


UTILITY_SCRIPTS_DIR = "/kaggle/input/datasets/shane18/bc2026-utility-scripts"
if os.path.exists(UTILITY_SCRIPTS_DIR) and UTILITY_SCRIPTS_DIR not in sys.path:
    sys.path.append(UTILITY_SCRIPTS_DIR)

import env_utils  # type: ignore[import-untyped]
from base_config import BaseCFG, ProtoCFG
from bc2026_utils import PERCH_MODEL_DIR, build_perch_competition_mapping
from fold_data_prep import (
    PackedSet,
    build_global_site_vocab_from_cache_meta,
    load_perch_cache,
    load_perch_cache_for_row_ids,
    pack_by_file,
    resolve_cache_file,
    subset_pack,
)
from metrics_utils import format_masked_diag_metrics, macro_mask_fast_auc
from ssm_models import ProtoSSMv2, _val_macro_auc_masked
from post_process import _map_unit_quantiles_through_sorted_reference
from train_data_prep import (
    apply_manual_slice_overrides,
    build_taxonomy_groups,
    perch_class_mapped_from_mapping,
)


_RUN_IN_LOCAL = "IS_IN_LOCAL" in os.environ
VERBOSE = not env_utils.IS_SUBMITTING


def log_if_verbose(*args, **kwargs) -> None:
    """Print only when not in a quiet Kaggle submit rerun."""
    if VERBOSE:
        getattr(__import__("builtins"), "print")(*args, **kwargs)


BASE = Path("/kaggle/input/competitions/birdclef-2026")
DATA_CACHE_DIR = Path("/kaggle/input/datasets/shane18/birdclef2026-cache")
OUTPUT_DIR = Path("/kaggle/working/pseudo_iter_train")
if _RUN_IN_LOCAL:
    BASE = Path("data")
    DATA_CACHE_DIR = Path("outputs/birdclef2026_cache")
    OUTPUT_DIR = Path("outputs/pseudo_iter_train")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SUBMISSION_CSV = BASE / "sample_submission.csv"
TAXONOMY_CSV = BASE / "taxonomy.csv"
N_WINDOWS = 12
SEED = 42
YEAR_BASE = 2020
YEAR_VOCAB_SIZE = 12
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class IterProtoCFG(ProtoCFG):
    """Base ProtoSSM hyperparameters for iterative pseudo training."""

    n_epochs: int = 35
    lr: float = 1e-3
    weight_decay: float = 2e-4
    patience: int = 5
    es_min_delta: float = 1e-4
    label_smoothing: float = 0.0
    distill_weight: float = 0.0
    use_class_pos_weight: bool = True
    pos_weight_cap: float = 5.0
    focal_gamma: float = 0.0
    mapped_te_fusion_beta: float = 0.0
    unmapped_te_fusion_beta: float = 0.0
    mixup_enabled: bool = False
    use_family_aux: bool = False
    use_perch_family_te_head: bool = False
    use_perch_family_te_distill: bool = False
    swa_enable: bool = False
    stop_neighbor_avg_enable: bool = False
    val_topk_checkpoint_enable: bool = False
    log_every_epoch: bool = True


class IterCFG(BaseCFG):
    """Top-level config for iterative pseudo-label training."""

    train_only: bool = True
    # CRITICAL: MUST keep in sync with inference! Changing this affects meta_proj dimensions.
    use_date_features: bool = False

    class pseudo_iter:
        # CRITICAL: MUST keep in sync with inference!
        # True: species_logits = prototype sim only; perch_logits fusion is skipped in forward.
        disable_perch_logits: bool = False
        seed_probs_relpath: str = "pseudo_pretrain/pseudo_probs.csv"
        # When True, rebuild seed probs from rank + prob-ref CSVs (quantile map) instead of stale pseudo_probs.csv.
        # Local runs also refresh DATA_CACHE_DIR/seed_probs_relpath; Kaggle keeps the mapped matrix in memory only.
        seed_from_rank_quantile_map: bool = True
        seed_rank_csv_relpath: str = "pseudo_pretrain/nolabels_preds_rank_v293.csv"
        seed_prob_ref_csv_relpath: str = "pseudo_pretrain/nolabels_preds_probs_v294.csv"
        seed_rank_rerank_enabled: bool = True
        seed_rank_eps: float = 1e-5
        n_iters: int = 4
        alpha_schedule: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0)
        power_schedule: tuple[float, ...] = (1.0, 1.33, 1.66, 2.0)
        confidence_power_enabled: bool = True
        use_geom_confidence: bool = True
        confidence_hi: float = 0.8
        confidence_lo: float = 0.35
        low_conf_power_delta: float = 0.5
        work_frac: float = 0.60
        eval_frac_in_work: float = 0.20
        top_m: int = 3
        min_weight: float = 0.05
        cap_quantile: float = 0.95
        sampling_gamma: float = 1.0
        high_signal_pool_frac: float = 0.30
        mid_signal_pool_frac: float = 0.50
        work_quota_high: float = 0.50
        work_quota_mid: float = 0.35
        work_quota_low: float = 0.15
        train_file_batch_size: int = 128
        dryrun_n_files: int = 0
        fixed_mix_lambda: bool = False
        iter0_mix_lambda: float = 0.0
        mix_lambda_lo: float = 0.15
        mix_lambda_hi: float = 0.35
        eval_mix_lambda: float = 0.0
        # When > 0, use Beta(mixup_beta, mixup_beta) to sample lam for both train and eval batches,
        # overriding fixed_mix_lambda / iter0_mix_lambda / mix_lambda_lo/hi / eval_mix_lambda.
        mixup_beta: float = 0.0
        # "linear": feature-space interpolation; "temporal_cutmix": random frame-wise splice;
        # "adaptive": per-file, linear for families in adaptive_linear_family_ids, cutmix otherwise.
        mix_feature_mode: str = "adaptive"
        # Fraction of the 12 windows mixed per file in "linear" mode (1.0 = all).
        # Values < 1.0 randomly zero out the remaining windows (pure pseudo there).
        # Has no effect in temporal_cutmix or adaptive mode.
        mix_linear_window_frac: float = 0.5
        # Family name strings (matched against family_names passed to run_one_iter) that should
        # use linear mode in "adaptive" mode.  Typically taxonomic class names such as
        # "Amphibia" or "Insecta"; all other families fall back to temporal_cutmix.
        adaptive_linear_families: list[str] = ["Amphibia", "Insecta"]
        # If non-empty, overrides mix_feature_mode for iter0 only (adaptive mode is also skipped for iter0).
        iter0_mix_feature_mode: str = ""
        # "linear": lam * clean + (1-lam) * pseudo; "max": elementwise max of clean and pseudo targets.
        label_mix_mode: str = "linear"
        # Clean mask==0 means the clean window has no trusted label; keep the pseudo window unchanged there.
        keep_pseudo_when_clean_unmasked: bool = True
        time_mask_enabled: bool = True
        time_mask_max_width: int = 3
        channel_dropout: float = 0.10
        drop_path_rate: float = 0.15
        rank_corr_loss_enabled: bool = True
        rank_corr_weight: float = 1.0
        # False: row-wise class-rank shape loss; True: per-class row-rank loss within the current pseudo batch.
        rank_corr_per_class_rows: bool = True
        # Training space mode:
        #   "rank": existing behaviour — train on rank->prob quantile-mapped targets; rank_corr and Spearman
        #           also use those same targets.
        #   "prob": train directly on the raw probability CSV (seed_prob_ref_csv_relpath); rank_corr_loss
        #           and the final Spearman comparison use the rank CSV (seed_rank_csv_relpath) as reference,
        #           so training stays in probability space while rank regularisation guides the SSM away from
        #           rank-space mapping errors.
        train_space_mode: str = "rank"
        checkpoint_metric: str = "mixed_eval_bce"
        pure_eval_guard_enabled: bool = False
        pure_eval_guard_abs_delta: float = 0.05
        output_weights_template: str = "best_pseudo_train_iter{iter_idx}.pth"
        output_probs_template: str = "pseudo_probs_iter{iter_idx}.csv"
        output_class_spearman_name: str = "pseudo_iter_class_spearman.csv"
        eval_real_soundscapes_after_iter: bool = True
        # CRITICAL: MUST keep in sync with inference!
        # If True during training, site/hour embeddings are optimized.
        # If False during inference, the forward pass will bypass loaded weights with zeros.
        use_site_features: bool = False
        use_hour_features: bool = False
        # Fraction of each mixup batch that uses whitelist focus short-audio instead of 66 clean soundscapes.
        mix_focus_ratio: float = 0.5
        # Whitelist primary_label pool for focus mixup; must be non-empty when mix_focus_ratio > 0.
        focus_train_class: list[str] = [
            "1595929", "74580", "nacnig1", "bunibi1", "strher2", "209233"
        ]

    proto = IterProtoCFG


CFG = IterCFG()


# CRITICAL: Do NOT modify these structures after training!
# Inference reconstructs student models using these exact layer specifications based on iter_idx.
# Any modification here will cause load_state_dict to fail due to architecture mismatch.
ITER_ARCHES: tuple[dict[str, float], ...] = (
    {"n_ssm_layers": 2, "d_model": 128, "d_state": 16, "channel_dropout": 0.05, "drop_path_rate": 0.10},
    {"n_ssm_layers": 2, "d_model": 128, "d_state": 32, "channel_dropout": 0.10, "drop_path_rate": 0.15},
    {"n_ssm_layers": 2, "d_model": 256, "d_state": 32, "channel_dropout": 0.10, "drop_path_rate": 0.15},
    {"n_ssm_layers": 3, "d_model": 256, "d_state": 32, "channel_dropout": 0.15, "drop_path_rate": 0.20},
)


def set_seed(seed: int) -> None:
    """Fix RNG seeds for reproducible iterative training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def iter_seed(iter_idx: int, stream_offset: int = 0) -> int:
    """Derive stable per-iteration RNG seeds from the global seed."""
    return int(SEED + iter_idx * 100_000 + stream_offset)


def make_iter_proto_cfg(iter_idx: int) -> type[IterProtoCFG]:
    """Create an iteration-specific ProtoCFG subclass with progressive capacity."""
    arch = ITER_ARCHES[int(iter_idx)]
    return type(
        f"Iter{int(iter_idx)}ProtoCFG",
        (IterProtoCFG,),
        {
            "n_ssm_layers": int(arch["n_ssm_layers"]),
            "d_model": int(arch["d_model"]),
            "d_state": int(arch["d_state"]),
        },
    )


def iter_channel_dropout(iter_idx: int) -> float:
    """Return per-iteration channel dropout, falling back to the global default."""
    arch = ITER_ARCHES[int(iter_idx)]
    return float(arch["channel_dropout"]) if "channel_dropout" in arch else float(CFG.pseudo_iter.channel_dropout)


def iter_drop_path_rate(iter_idx: int) -> float:
    """Return per-iteration stochastic depth rate, falling back to the global default."""
    arch = ITER_ARCHES[int(iter_idx)]
    return float(arch["drop_path_rate"]) if "drop_path_rate" in arch else float(CFG.pseudo_iter.drop_path_rate)


class IterProtoSSMv2(ProtoSSMv2):
    """ProtoSSMv2 wrapper that adds local stochastic depth without modifying utility scripts."""

    def __init__(self, *args, drop_path_rate: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.drop_path_rate = float(drop_path_rate)

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        """Drop residual branch samples during training."""
        rate = float(self.drop_path_rate)
        if not self.training or rate <= 0.0:
            return x
        keep = 1.0 - rate
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / max(keep, 1e-6)

    def forward(
        self,
        emb: torch.Tensor,
        perch_logits: torch.Tensor,
        site_ids: torch.Tensor,
        hours: torch.Tensor,
        years: torch.Tensor | None = None,
        doy_sin: torch.Tensor | None = None,
        doy_cos: torch.Tensor | None = None,
        family_te_for_fusion: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Forward pass matching ProtoSSMv2, with stochastic depth on SSM residual branches."""
        _, seq_len, _ = emb.shape
        h = self.input_proj(emb) + self.pos_enc[:, :seq_len, :]
        if bool(CFG.pseudo_iter.use_site_features):
            site_meta = self.site_emb(site_ids)
        else:
            site_meta = torch.zeros(emb.size(0), self.cfg_proto.meta_dim, device=emb.device)
        if bool(CFG.pseudo_iter.use_hour_features):
            hour_meta = self.hour_emb(hours)
        else:
            hour_meta = torch.zeros(emb.size(0), self.cfg_proto.meta_dim, device=emb.device)
        meta_parts = [site_meta, hour_meta]

        if self.year_emb is not None:
            if years is not None:
                meta_parts.append(self.year_emb(years))
            else:
                meta_parts.append(torch.zeros(emb.size(0), self.cfg_proto.meta_dim, device=emb.device))

        if self.doy_proj is not None:
            if doy_sin is not None and doy_cos is not None:
                doy_tensor = torch.stack([doy_sin, doy_cos], dim=-1).float()
                meta_parts.append(self.doy_proj(doy_tensor))
            else:
                meta_parts.append(torch.zeros(emb.size(0), self.cfg_proto.meta_dim, device=emb.device))

        meta = self.meta_proj(torch.cat(meta_parts, dim=-1))
        h = h + meta[:, None, :]

        for fwd, bwd, merge, norm in zip(self.ssm_fwd, self.ssm_bwd, self.ssm_merge, self.ssm_norm):
            residual = h
            h_f = fwd(h)
            h_b = bwd(h.flip(1)).flip(1)
            branch = merge(torch.cat([h_f, h_b], dim=-1))
            branch = self._drop_path(self.ssm_drop(branch))
            h = norm(branch + residual)

        sim = (
            torch.matmul(F.normalize(h, dim=-1), F.normalize(self.prototypes, dim=-1).T)
            * F.softplus(self.proto_temp)
            + self.class_bias[None, None, :]
        )
        te_logits = self.perch_family_te_head(h) if self.perch_family_te_head is not None else None

        if bool(CFG.pseudo_iter.disable_perch_logits):
            species_logits = sim
        else:
            alpha = torch.sigmoid(self.fusion_alpha)[None, None, :]
            if self.cfg_proto.unmapped_force_proto_alpha:
                unmapped = ~self._perch_class_mapped
                if bool(unmapped.any()):
                    alpha = alpha.clone()
                    alpha[..., unmapped] = 1.0

            beta_te_mapped = float(self.cfg_proto.mapped_te_fusion_beta)
            beta_te_unmapped = float(self.cfg_proto.unmapped_te_fusion_beta)
            species_logits = alpha * sim + (1.0 - alpha) * perch_logits

            fam_idx = self.class_to_family.to(device=h.device, dtype=torch.long)
            te_fam = family_te_for_fusion
            if te_fam is not None:
                if te_fam.shape[-1] != self.n_families:
                    raise ValueError(
                        f"family_te_for_fusion last dim must be n_families={self.n_families}, "
                        f"got {te_fam.shape[-1]}"
                    )
                te_cls = te_fam.index_select(dim=-1, index=fam_idx)
            elif te_logits is not None:
                te_cls = te_logits.index_select(dim=-1, index=fam_idx)
            else:
                te_cls = None

            if te_cls is not None and (beta_te_mapped > 0.0 or beta_te_unmapped > 0.0):
                beta_te = torch.full_like(te_cls, fill_value=beta_te_mapped)
                unmapped = (~self._perch_class_mapped).to(device=te_cls.device, dtype=torch.bool)
                if bool(unmapped.any()):
                    beta_te[..., unmapped] = beta_te_unmapped
                species_logits = species_logits + (1.0 - alpha) * beta_te * te_cls

        family_logits = None
        if self.family_head is not None:
            h_pool = h.mean(dim=1)
            family_logits = self.family_head(h_pool)
        return species_logits, family_logits, te_logits


def save_pseudo_probs_csv(
    output_path: Path,
    row_ids: pd.Series | list[str] | np.ndarray,
    probs: np.ndarray,
    primary_labels: list[str],
) -> Path:
    """Write pseudo probabilities as row_id plus one column per competition class."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prob_arr = np.asarray(probs, dtype=np.float32)
    if prob_arr.ndim != 2 or int(prob_arr.shape[1]) != len(primary_labels):
        raise ValueError(f"probs shape {prob_arr.shape} incompatible with n_classes={len(primary_labels)}")
    rid = pd.Series(row_ids, dtype=str).astype(str).reset_index(drop=True)
    if int(rid.shape[0]) != int(prob_arr.shape[0]):
        raise ValueError(f"row_ids length {rid.shape[0]} != probs rows {prob_arr.shape[0]}")
    out_df = pd.DataFrame(prob_arr, columns=primary_labels)
    out_df.insert(0, "row_id", rid.to_numpy())
    out_df.to_csv(out_path, index=False)
    log_if_verbose(f"[iter] saved pseudo probs -> {out_path} ({len(out_df)} rows)")
    return out_path


def rank_columns_2d(probs: np.ndarray) -> np.ndarray:
    """Return per-class average ranks for a 2D probability matrix."""
    arr = np.asarray(probs, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    for c in range(arr.shape[1]):
        out[:, c] = pd.Series(arr[:, c]).rank(method="average").to_numpy(dtype=np.float64)
    return out


def average_rank_columns_multi(*probs_list: np.ndarray) -> np.ndarray:
    """Average N prediction matrices in rank space: mean of per-class ranks."""
    if len(probs_list) == 0:
        raise ValueError("average_rank_columns_multi requires at least one probability matrix")
    ref_shape = np.asarray(probs_list[0], dtype=np.float64).shape
    ranks = []
    for probs in probs_list:
        arr = np.asarray(probs, dtype=np.float64)
        if arr.shape != ref_shape:
            raise ValueError(
                f"rank-average shape mismatch: expected {ref_shape}, got {arr.shape}"
            )
        ranks.append(rank_columns_2d(arr))
    return np.mean(np.stack(ranks, axis=0), axis=0)


def geometric_mean_rank_columns_2d(probs_a: np.ndarray, probs_b: np.ndarray) -> np.ndarray:
    """Geometric mean of two prediction matrices in rank space: sqrt(rank_a * rank_b) per class column."""
    rank_a = rank_columns_2d(probs_a)
    rank_b = rank_columns_2d(probs_b)
    if rank_a.shape != rank_b.shape:
        raise ValueError(f"rank-geometric shape mismatch: {rank_a.shape} vs {rank_b.shape}")
    return np.sqrt(rank_a * rank_b)


def spearman_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation for two 1D arrays using average ranks for ties."""
    a_rank = pd.Series(np.asarray(a, dtype=np.float64).reshape(-1)).rank(method="average").to_numpy(dtype=np.float64)
    b_rank = pd.Series(np.asarray(b, dtype=np.float64).reshape(-1)).rank(method="average").to_numpy(dtype=np.float64)
    a_rank = a_rank - a_rank.mean()
    b_rank = b_rank - b_rank.mean()
    denom = float(np.linalg.norm(a_rank) * np.linalg.norm(b_rank))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(a_rank, b_rank) / denom)


def _log_iter_spearman_vs_seed(
    *,
    label: str,
    seed_arr: np.ndarray,
    arr: np.ndarray,
    primary_labels: list[str],
    path: Path | None = None,
) -> np.ndarray:
    """Compute per-class Spearman vs seed, print summary, and return the per-class vector."""
    global_corr = spearman_corr_1d(seed_arr, arr)
    per_class = np.asarray(
        [spearman_corr_1d(seed_arr[:, c], arr[:, c]) for c in range(seed_arr.shape[1])],
        dtype=np.float64,
    )
    path_note = f" path={path}" if path is not None else ""
    finite = per_class[np.isfinite(per_class)]
    if finite.size == 0:
        log_if_verbose(f"[iter][spearman] {label} global={global_corr:.5f} per_class=nan{path_note}")
        return per_class
    min_idx = int(np.nanargmin(per_class))
    log_if_verbose(
        f"[iter][spearman] {label} global={global_corr:.5f} "
        f"class_mean={float(np.nanmean(per_class)):.5f} "
        f"class_median={float(np.nanmedian(per_class)):.5f} "
        f"class_min={float(np.nanmin(per_class)):.5f} "
        f"class_min_label={primary_labels[min_idx]}{path_note}"
    )
    return per_class


def log_seed_spearman_summary(
    seed_probs: np.ndarray,
    iter_outputs: list[tuple[int, np.ndarray, Path]],
    primary_labels: list[str],
) -> None:
    """Print and save Spearman rank drift from each iteration output back to the seed probabilities."""
    seed_arr = np.asarray(seed_probs, dtype=np.float32)
    rows: list[tuple[str, np.ndarray]] = []
    iter_probs_by_idx: dict[int, np.ndarray] = {}
    log_if_verbose("[iter][spearman] rank correlation against seed pseudo probs:")
    for iter_idx, probs, path in iter_outputs:
        arr = np.asarray(probs, dtype=np.float32)
        if arr.shape != seed_arr.shape:
            log_if_verbose(
                f"[iter][spearman][warn] iter={iter_idx} shape mismatch seed={seed_arr.shape} "
                f"probs={arr.shape}; skip {path}"
            )
            continue
        iter_probs_by_idx[int(iter_idx)] = arr
        label = f"iter{iter_idx}"
        per_class = _log_iter_spearman_vs_seed(
            label=label,
            seed_arr=seed_arr,
            arr=arr,
            primary_labels=primary_labels,
            path=path,
        )
        rows.append((label, per_class))

    rank_avg_specs: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("iter0_1_rank_avg", (0, 1)),
        ("iter2_3_rank_avg", (2, 3)),
        ("iter0_1_2_3_rank_avg", (0, 1, 2, 3)),
    )
    for label, iter_indices in rank_avg_specs:
        probs_list = [iter_probs_by_idx.get(i) for i in iter_indices]
        if any(p is None for p in probs_list):
            continue
        rank_avg = average_rank_columns_multi(*probs_list)
        per_class = _log_iter_spearman_vs_seed(
            label=label,
            seed_arr=seed_arr,
            arr=rank_avg.astype(np.float32),
            primary_labels=primary_labels,
        )
        rows.append((label, per_class))

    iter0 = iter_probs_by_idx.get(0)
    iter1 = iter_probs_by_idx.get(1)
    if iter0 is not None and iter1 is not None:
        rank_geom = geometric_mean_rank_columns_2d(iter0, iter1)
        per_class = _log_iter_spearman_vs_seed(
            label="iter0_1_rank_geom_avg",
            seed_arr=seed_arr,
            arr=rank_geom.astype(np.float32),
            primary_labels=primary_labels,
        )
        rows.append(("iter0_1_rank_geom_avg", per_class))

    if rows:
        out_path = OUTPUT_DIR / str(CFG.pseudo_iter.output_class_spearman_name)
        out_df = pd.DataFrame(
            [row for _label, row in rows],
            index=[label for label, _row in rows],
            columns=primary_labels,
        )
        out_df.to_csv(out_path, index_label="iter")
        log_if_verbose(f"[iter][spearman] saved per-class Spearman CSV -> {out_path}")


def rerank_soft_targets(probs: np.ndarray, *, rank_eps: float) -> np.ndarray:
    """Per-class percentile rank in (0, 1) across all rows (in-memory re-rank)."""
    flat = np.asarray(probs, dtype=np.float32).reshape(-1, probs.shape[-1])
    eps_v = float(np.clip(rank_eps, 1e-7, 0.49))
    ranked = (
        pd.DataFrame(flat)
        .rank(axis=0, method="average", pct=True)
        .to_numpy(dtype=np.float32)
    )
    return np.clip(ranked, eps_v, 1.0 - eps_v).astype(np.float32)


def map_rank_matrix_to_prob_reference(
    rank_probs: np.ndarray,
    ref_probs: np.ndarray,
) -> np.ndarray:
    """Per-class quantile map: rank subset -> empirical CDF of reference probability columns."""
    rank_flat = np.asarray(rank_probs, dtype=np.float32).reshape(-1, rank_probs.shape[-1])
    ref_flat = np.asarray(ref_probs, dtype=np.float32).reshape(-1, ref_probs.shape[-1])
    if rank_flat.shape != ref_flat.shape:
        raise ValueError(
            f"rank_probs and ref_probs shape mismatch: rank={rank_flat.shape}, ref={ref_flat.shape}"
        )
    n_classes = int(rank_flat.shape[1])
    out = np.empty_like(rank_flat, dtype=np.float32)
    for c in range(n_classes):
        ref_sorted = np.sort(ref_flat[:, c])
        out[:, c] = _map_unit_quantiles_through_sorted_reference(ref_sorted, rank_flat[:, c])
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def resolve_seed_rank_csv_paths(data_cache_dir: Path) -> tuple[Path, Path]:
    """Resolve rank subset CSV and matching probability-reference CSV under DATA_CACHE_DIR."""
    rank_path = resolve_cache_file(
        [Path(data_cache_dir) / CFG.pseudo_iter.seed_rank_csv_relpath],
        "pseudo iter seed rank csv",
        log_fn=log_if_verbose,
    )
    ref_path = resolve_cache_file(
        [Path(data_cache_dir) / CFG.pseudo_iter.seed_prob_ref_csv_relpath],
        "pseudo iter seed prob reference csv",
        log_fn=log_if_verbose,
    )
    return rank_path, ref_path


def load_seed_probs_from_rank_quantile_map(primary_labels: list[str]) -> tuple[pd.Series, np.ndarray, Path]:
    """
    Build seed pseudo probs from rank + prob-ref CSVs via per-class quantile mapping.

    Local runs refresh ``DATA_CACHE_DIR / seed_probs_relpath``; Kaggle uses the mapped matrix in memory.
    """
    rank_path, ref_path = resolve_seed_rank_csv_paths(DATA_CACHE_DIR)
    rank_df = pd.read_csv(rank_path)
    ref_df = pd.read_csv(ref_path)
    if "row_id" not in rank_df.columns:
        raise ValueError(f"seed rank csv missing row_id column: {rank_path}")
    if "row_id" not in ref_df.columns:
        raise ValueError(f"seed prob reference csv missing row_id column: {ref_path}")

    missing_rank = [c for c in primary_labels if c not in rank_df.columns]
    if missing_rank:
        rank_df = pd.concat(
            [rank_df, pd.DataFrame(0.0, index=rank_df.index, columns=missing_rank, dtype=np.float32)],
            axis=1,
        )
    missing_ref = [c for c in primary_labels if c not in ref_df.columns]
    if missing_ref:
        ref_df = pd.concat(
            [ref_df, pd.DataFrame(0.0, index=ref_df.index, columns=missing_ref, dtype=np.float32)],
            axis=1,
        )

    use_cols = ["row_id"] + primary_labels
    rank_df = rank_df[use_cols].copy().drop_duplicates(subset=["row_id"], keep="first")
    ref_aligned = ref_df.set_index("row_id")[primary_labels].reindex(rank_df["row_id"].astype(str))
    if int(ref_aligned.isna().any(axis=None)):
        n_miss = int(ref_aligned.isna().any(axis=1).sum())
        raise ValueError(
            f"{n_miss} row_id values in rank CSV missing from prob reference ({ref_path.name})"
        )
    ref_aligned = ref_aligned.reset_index(drop=True)

    rank_arr = rank_df[primary_labels].to_numpy(dtype=np.float32)
    ref_arr = ref_aligned.to_numpy(dtype=np.float32)
    if CFG.pseudo_iter.seed_rank_rerank_enabled:
        rank_arr = rerank_soft_targets(rank_arr, rank_eps=float(CFG.pseudo_iter.seed_rank_eps))
    probs = map_rank_matrix_to_prob_reference(rank_arr, ref_arr)
    row_ids = rank_df["row_id"].astype(str)

    seed_probs_path = DATA_CACHE_DIR / CFG.pseudo_iter.seed_probs_relpath
    if _RUN_IN_LOCAL:
        save_pseudo_probs_csv(seed_probs_path, row_ids, probs, primary_labels)
        log_if_verbose(
            f"[iter] seed rank map rank={rank_path.name} ref={ref_path.name} "
            f"rerank={CFG.pseudo_iter.seed_rank_rerank_enabled} rows={len(probs)} "
            f"-> refreshed {seed_probs_path}"
        )
        return row_ids, np.clip(probs, 0.0, 1.0).astype(np.float32), seed_probs_path

    log_if_verbose(
        f"[iter] seed rank map in-memory rank={rank_path.name} ref={ref_path.name} "
        f"rerank={CFG.pseudo_iter.seed_rank_rerank_enabled} rows={len(probs)} "
        f"(Kaggle dataset pseudo_probs.csv unchanged)"
    )
    return row_ids, np.clip(probs, 0.0, 1.0).astype(np.float32), rank_path


def load_seed_probs_from_prob_ref(primary_labels: list[str]) -> tuple[pd.Series, np.ndarray, Path]:
    """
    Load seed pseudo probs directly from the raw probability reference CSV
    (seed_prob_ref_csv_relpath).  Used in "prob" train_space_mode to train on
    original probabilities instead of the rank->prob quantile-mapped matrix.
    """
    rank_path, ref_path = resolve_seed_rank_csv_paths(DATA_CACHE_DIR)
    ref_df = pd.read_csv(ref_path)
    if "row_id" not in ref_df.columns:
        raise ValueError(f"seed prob reference csv missing row_id column: {ref_path}")
    missing_ref = [c for c in primary_labels if c not in ref_df.columns]
    if missing_ref:
        ref_df = pd.concat(
            [ref_df, pd.DataFrame(0.0, index=ref_df.index, columns=missing_ref, dtype=np.float32)],
            axis=1,
        )
    use_cols = ["row_id"] + primary_labels
    ref_df = ref_df[use_cols].copy().drop_duplicates(subset=["row_id"], keep="first")
    probs = ref_df[primary_labels].to_numpy(dtype=np.float32)
    row_ids = ref_df["row_id"].astype(str)
    log_if_verbose(
        f"[iter] prob-mode seed: direct prob ref={ref_path.name} rows={len(probs)}"
    )
    return row_ids, np.clip(probs, 0.0, 1.0).astype(np.float32), ref_path


def load_rank_anchor_probs(primary_labels: list[str], ref_row_ids: pd.Series) -> np.ndarray:
    """
    Load the rank CSV (seed_rank_csv_relpath) aligned to ref_row_ids order.

    Used in "prob" train_space_mode as the rank reference for rank_corr_loss and
    the final Spearman comparison, so the model's outputs are regularised against
    the best rank ordering without distorting the probability-space training signal.
    Returns a 2D float32 array of shape (n_rows, n_classes) with per-column
    percentile ranks in (0, 1).
    """
    rank_path, _ = resolve_seed_rank_csv_paths(DATA_CACHE_DIR)
    rank_df = pd.read_csv(rank_path)
    if "row_id" not in rank_df.columns:
        raise ValueError(f"seed rank csv missing row_id column: {rank_path}")
    missing_rank = [c for c in primary_labels if c not in rank_df.columns]
    if missing_rank:
        rank_df = pd.concat(
            [rank_df, pd.DataFrame(0.0, index=rank_df.index, columns=missing_rank, dtype=np.float32)],
            axis=1,
        )
    use_cols = ["row_id"] + primary_labels
    rank_df = rank_df[use_cols].copy().drop_duplicates(subset=["row_id"], keep="first")
    aligned = rank_df.set_index("row_id")[primary_labels].reindex(ref_row_ids.astype(str))
    if int(aligned.isna().any(axis=None)):
        n_miss = int(aligned.isna().any(axis=1).sum())
        raise ValueError(
            f"{n_miss} row_id values from prob-ref CSV missing in rank CSV ({rank_path.name})"
        )
    rank_arr = aligned.reset_index(drop=True).to_numpy(dtype=np.float32)
    # Re-rank to uniform (0,1) percentile space so it is comparable across iterations.
    if CFG.pseudo_iter.seed_rank_rerank_enabled:
        rank_arr = rerank_soft_targets(rank_arr, rank_eps=float(CFG.pseudo_iter.seed_rank_eps))
    log_if_verbose(
        f"[iter] prob-mode rank anchor: rank={rank_path.name} rows={len(rank_arr)} "
        f"rerank={CFG.pseudo_iter.seed_rank_rerank_enabled}"
    )
    return np.clip(rank_arr, 0.0, 1.0).astype(np.float32)


def load_seed_probs(primary_labels: list[str]) -> tuple[pd.Series, np.ndarray, Path]:
    """Load the fixed seed pseudo probability matrix."""
    if str(CFG.pseudo_iter.train_space_mode).strip().lower() == "prob":
        # In prob mode, training labels come from the raw prob-ref CSV directly.
        return load_seed_probs_from_prob_ref(primary_labels)

    if CFG.pseudo_iter.seed_from_rank_quantile_map:
        return load_seed_probs_from_rank_quantile_map(primary_labels)

    seed_path = resolve_cache_file(
        [
            DATA_CACHE_DIR / CFG.pseudo_iter.seed_probs_relpath,
            OUTPUT_DIR / "pseudo_probs.csv",
            Path("outputs/pseudo_pretrain/pseudo_probs.csv"),
        ],
        "seed pseudo probs csv",
        log_fn=log_if_verbose,
    )
    seed_df = pd.read_csv(seed_path)
    if "row_id" not in seed_df.columns:
        raise ValueError(f"seed pseudo probs missing row_id column: {seed_path}")
    missing = [c for c in primary_labels if c not in seed_df.columns]
    if missing:
        seed_df = pd.concat(
            [seed_df, pd.DataFrame(0.0, index=seed_df.index, columns=missing, dtype=np.float32)],
            axis=1,
        )
    probs = seed_df[primary_labels].to_numpy(dtype=np.float32)
    return seed_df["row_id"].astype(str), np.clip(probs, 0.0, 1.0).astype(np.float32), seed_path


def build_nolabel_pack_from_probs(
    *,
    row_ids: pd.Series,
    probs: np.ndarray,
    primary_labels: list[str],
    site_vocab: list[str],
) -> PackedSet:
    """Load Perch features for seed row_id order and pack them into complete files."""
    nl_meta_path = resolve_cache_file([DATA_CACHE_DIR / "nolabels_soundscapes_meta.parquet"], "nolabels meta parquet")
    nl_npz_path = resolve_cache_file([DATA_CACHE_DIR / "nolabels_soundscapes_perch_cache.npz"], "nolabels perch cache npz")
    nl_meta, nl_emb, nl_logits, _nl_y, _nl_m = load_perch_cache_for_row_ids(
        nl_meta_path,
        nl_npz_path,
        row_ids,
        log_fn=log_if_verbose,
    )
    masks = np.ones((len(probs), 1), dtype=np.float32)
    pack = pack_by_file(
        nl_meta.reset_index(drop=True),
        nl_emb.astype(np.float32),
        nl_logits.astype(np.float32),
        np.asarray(probs, dtype=np.float32),
        masks,
        n_windows=N_WINDOWS,
        year_base=YEAR_BASE,
        year_vocab_size=YEAR_VOCAB_SIZE,
        site_vocab=site_vocab,
    )
    log_if_verbose(f"[iter] nolabel pack files={len(pack.filenames)} rows={pack.emb.shape[0] * N_WINDOWS}")
    return pack


def build_real_pack(
    *,
    primary_labels: list[str],
    site_vocab: list[str],
    cfg: IterCFG,
) -> PackedSet:
    """Pack the 66 clean labeled soundscape files for mixup anchors and diagnostics."""
    tr_meta_path = resolve_cache_file([DATA_CACHE_DIR / "soundscapes_meta.parquet"], "train meta parquet")
    tr_npz_path = resolve_cache_file([DATA_CACHE_DIR / "soundscapes_perch_cache.npz"], "train perch cache npz")
    tr_meta, tr_emb, tr_logits, tr_labels, tr_masks = load_perch_cache(tr_meta_path, tr_npz_path)
    tr_labels, tr_masks = apply_manual_slice_overrides(
        tr_meta,
        tr_labels,
        tr_masks,
        primary_labels,
        cfg.revised_slice_overrides,
        update_y=bool(cfg.revised_slice_update_y),
        diagnostic=False,
        log_fn=log_if_verbose,
    )
    pack = pack_by_file(
        tr_meta,
        tr_emb,
        tr_logits,
        tr_labels,
        tr_masks,
        n_windows=N_WINDOWS,
        year_base=YEAR_BASE,
        year_vocab_size=YEAR_VOCAB_SIZE,
        site_vocab=site_vocab,
    )
    log_if_verbose(f"[iter] clean pack files={len(pack.filenames)}")
    return pack


# Pantanal recorder deployment bounding box (aligned with train_data_prep focus cap logic).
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


@dataclass
class FocusMixPool:
    """Whitelist focus short-audio rows for mixup (single 5s Perch embedding per row)."""

    emb: np.ndarray
    logits: np.ndarray
    row_class_idx: np.ndarray
    class_to_rows: dict[int, list[int]]
    all_row_indices: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.emb.shape[0])


def _focus_keep_indices_by_class_cap_local(
    *,
    cfg: IterCFG,
    fc_meta: pd.DataFrame,
    fc_valid_idx: list[int],
    fc_y_list: list[int],
    ss_y: np.ndarray,
    is_trainable_ss: np.ndarray,
    n_classes: int,
    log_fn=log_if_verbose,
) -> np.ndarray:
    """Pick focus rows under per-class cap; priority: no secondary_labels, then geo distance."""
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
        rows_sorted = sorted(rows, key=lambda idx: (not bool(sec_empty[idx]), float(dist[idx]), int(idx)))
        keep[np.asarray(rows_sorted[:room], dtype=np.int64)] = True
        dropped_total += len(rows) - room

    keep_idx = np.where(keep)[0]
    return keep_idx.astype(np.int64, copy=False)


def build_focus_mix_pool(
    *,
    cfg: IterCFG,
    data_cache_dir: Path,
    train_csv_path: Path,
    primary_labels: list[str],
    clean_pack: PackedSet,
    n_classes: int,
    log_fn=log_if_verbose,
) -> FocusMixPool | None:
    """Load whitelist focus short-audio cache for mixup; None when focus mix is disabled or empty."""
    ratio = float(cfg.pseudo_iter.mix_focus_ratio)
    whitelist = [str(x) for x in cfg.pseudo_iter.focus_train_class]
    if ratio <= 0.0 or len(whitelist) == 0:
        return None

    whitelist_set = set(whitelist)
    fc_perch_npz = resolve_cache_file([data_cache_dir / "all_train_perch_cache.npz"], "all-train perch npz")
    fc_meta = pd.read_csv(train_csv_path)
    fc_arr = np.load(fc_perch_npz)
    fc_emb = fc_arr["embeddings"].astype(np.float32)
    fc_logits = (
        fc_arr["scores"].astype(np.float32)
        if "scores" in fc_arr
        else np.full((fc_emb.shape[0], clean_pack.logits.shape[-1]), np.nan, dtype=np.float32)
    )
    if int(fc_meta.shape[0]) != int(fc_emb.shape[0]):
        raise ValueError(
            f"all-train metadata rows {fc_meta.shape[0]} != perch rows {fc_emb.shape[0]}; "
            "all_train_perch_cache.npz must align with train.csv."
        )

    label_to_idx = {lab: i for i, lab in enumerate(primary_labels)}
    fc_y_list: list[int] = []
    fc_valid_idx: list[int] = []
    for i, pl in enumerate(fc_meta["primary_label"].astype(str)):
        if pl in label_to_idx and pl in whitelist_set:
            fc_y_list.append(label_to_idx[pl])
            fc_valid_idx.append(i)
    if len(fc_valid_idx) == 0:
        if log_fn is not None:
            log_fn("[iter focus mix] whitelist matched 0 train.csv rows; focus mix disabled.")
        return None

    ss_y = clean_pack.labels.reshape(-1, n_classes).astype(np.float32)
    is_trainable_ss = (clean_pack.masks.reshape(-1) > 0.0).astype(bool)
    keep_local = _focus_keep_indices_by_class_cap_local(
        cfg=cfg,
        fc_meta=fc_meta,
        fc_valid_idx=fc_valid_idx,
        fc_y_list=fc_y_list,
        ss_y=ss_y,
        is_trainable_ss=is_trainable_ss,
        n_classes=n_classes,
        log_fn=None,
    )
    fc_valid_idx = [fc_valid_idx[k] for k in keep_local.tolist()]
    fc_y_list = [fc_y_list[k] for k in keep_local.tolist()]
    if len(fc_valid_idx) == 0:
        if log_fn is not None:
            log_fn("[iter focus mix] cap left 0 whitelist rows; focus mix disabled.")
        return None

    pool_emb = fc_emb[fc_valid_idx].astype(np.float32)
    pool_logits = fc_logits[fc_valid_idx].astype(np.float32)
    row_class_idx = np.asarray(fc_y_list, dtype=np.int64)
    class_to_rows: dict[int, list[int]] = {}
    for row_i, cls_idx in enumerate(row_class_idx.tolist()):
        class_to_rows.setdefault(int(cls_idx), []).append(int(row_i))
    all_row_indices = np.arange(len(fc_valid_idx), dtype=np.int64)
    if log_fn is not None:
        log_fn(
            f"[iter focus mix] whitelist_labels={len(whitelist)} pool_rows={len(fc_valid_idx)} "
            f"pool_classes={len(class_to_rows)} mix_focus_ratio={ratio:.3f} "
            f"cap_per_class={int(cfg.cab.max_samples_per_class)}"
        )
    return FocusMixPool(
        emb=pool_emb,
        logits=pool_logits,
        row_class_idx=row_class_idx,
        class_to_rows=class_to_rows,
        all_row_indices=all_row_indices,
    )


def select_focus_mix_window(labels_12_c: np.ndarray, top_m: int, rng: np.random.Generator) -> int:
    """Pick one window from the top-m strongest pseudo-label slices at random."""
    max_per_window = np.max(np.asarray(labels_12_c, dtype=np.float32), axis=-1)
    n_windows = int(max_per_window.shape[0])
    m = max(1, min(int(top_m), n_windows))
    if m >= n_windows:
        top_windows = np.arange(n_windows, dtype=np.int64)
    else:
        top_windows = np.argpartition(-max_per_window, m - 1)[:m]
    return int(rng.choice(top_windows))


def resolve_focus_row(class_idx: int, pool: FocusMixPool, rng: np.random.Generator) -> int:
    """Resolve a pool row index; class match first, else random from the whitelist pool."""
    rows = pool.class_to_rows.get(int(class_idx), [])
    if rows:
        return int(rng.choice(rows))
    return int(rng.choice(pool.all_row_indices))


def inject_focus_clean_slot(
    clean: dict[str, torch.Tensor],
    pos: int,
    pseudo: dict[str, torch.Tensor],
    pool: FocusMixPool,
    pool_row: int,
    win_idx: int,
    class_idx: int,
) -> None:
    """Replace one clean batch slot with pseudo base + single-window focus injection."""
    for key in ("emb", "logits", "labels", "masks", "site", "hour", "year", "doy_sin", "doy_cos"):
        clean[key][pos] = pseudo[key][pos].clone()
    clean["emb"][pos, win_idx] = torch.as_tensor(
        pool.emb[pool_row], dtype=clean["emb"].dtype, device=clean["emb"].device
    )
    clean["logits"][pos, win_idx] = torch.as_tensor(
        pool.logits[pool_row], dtype=clean["logits"].dtype, device=clean["logits"].device
    )
    clean["masks"][pos] = 0.0
    clean["masks"][pos, win_idx] = 1.0
    clean["labels"][pos] = 0.0
    clean["labels"][pos, win_idx, int(class_idx)] = 1.0


def assign_batch_focus_mix_slots(
    clean: dict[str, torch.Tensor],
    pseudo: dict[str, torch.Tensor],
    *,
    pool: FocusMixPool | None,
    rng: np.random.Generator,
) -> int:
    """Overwrite a subset of clean mix anchors with single-window focus short-audio rows."""
    if pool is None or pool.n_rows <= 0:
        return 0
    ratio = float(CFG.pseudo_iter.mix_focus_ratio)
    if ratio <= 0.0:
        return 0
    batch_n = int(pseudo["emb"].shape[0])
    focus_k = int(round(batch_n * ratio))
    if focus_k <= 0:
        return 0
    focus_k = min(focus_k, batch_n)
    focus_positions = rng.choice(batch_n, size=focus_k, replace=False)
    top_m = int(CFG.pseudo_iter.top_m)
    for pos in focus_positions.tolist():
        labels_np = pseudo["labels"][pos].detach().cpu().numpy()
        win_idx = select_focus_mix_window(labels_np, top_m, rng)
        cls_idx = int(labels_np[win_idx].argmax())
        pool_row = resolve_focus_row(cls_idx, pool, rng)
        actual_cls = int(pool.row_class_idx[pool_row])
        inject_focus_clean_slot(clean, pos, pseudo, pool, pool_row, win_idx, actual_cls)
    return int(focus_k)


def format_focus_mix_stats(focus_n: int, mix_n: int) -> str:
    """Format focus short-audio mix counts as ``focus_mix=<n>/<total> (<pct>%)``."""
    if mix_n <= 0:
        return "focus_mix=0/0 (0.0%)"
    pct = 100.0 * float(focus_n) / float(mix_n)
    return f"focus_mix={int(focus_n)}/{int(mix_n)} ({pct:.1f}%)"


def log_focus_mix_iter_summary(
    *,
    iter_idx: int,
    train_focus: int,
    train_slots: int,
    eval_focus: int,
    eval_slots: int,
    n_epochs: int,
    pool: FocusMixPool | None,
) -> None:
    """Log one per-iteration summary when focus short-audio mixup was active."""
    if pool is None or float(CFG.pseudo_iter.mix_focus_ratio) <= 0.0:
        return
    log_if_verbose(
        f"[iter {iter_idx}][focus mix] summary epochs={int(n_epochs)} "
        f"train_{format_focus_mix_stats(train_focus, train_slots)} "
        f"eval_{format_focus_mix_stats(eval_focus, eval_slots)}"
    )


def replace_pack_labels(pack: PackedSet, labels: np.ndarray) -> PackedSet:
    """Return a PackedSet with the same features and new labels."""
    return PackedSet(
        emb=pack.emb,
        logits=pack.logits,
        labels=np.asarray(labels, dtype=np.float32),
        masks=pack.masks,
        site_ids=pack.site_ids,
        hour_ids=pack.hour_ids,
        year_ids=pack.year_ids,
        doy_sin=pack.doy_sin,
        doy_cos=pack.doy_cos,
        groups=pack.groups,
        row_ids_2d=pack.row_ids_2d,
        filenames=pack.filenames,
        family_max_te=pack.family_max_te,
        family_mean_te=pack.family_mean_te,
        sed_precomputed_probs_3d=pack.sed_precomputed_probs_3d,
    )


def apply_confidence_power(probs: np.ndarray, base_power: float) -> np.ndarray:
    """Apply row-relative or geometric-mean confidence-aware power sharpening."""
    arr = np.clip(np.asarray(probs, dtype=np.float32), 0.0, 1.0)
    if not bool(CFG.pseudo_iter.confidence_power_enabled):
        return np.power(arr, float(base_power), dtype=np.float32).astype(np.float32)
    row_max = np.max(arr, axis=1, keepdims=True)
    conf_row = arr / (row_max + 1e-6)
    if bool(getattr(CFG.pseudo_iter, "use_geom_confidence", False)):
        col_max = np.max(arr, axis=0, keepdims=True)
        conf_col = arr / (col_max + 1e-6)
        confidence = np.sqrt(conf_row * conf_col)
    else:
        confidence = conf_row
    power = np.full_like(arr, fill_value=float(base_power), dtype=np.float32)
    hi = confidence >= float(CFG.pseudo_iter.confidence_hi)
    lo = confidence < float(CFG.pseudo_iter.confidence_lo)
    power[hi] = min(float(base_power), 1.0)
    power[lo] = float(base_power) + float(CFG.pseudo_iter.low_conf_power_delta)
    return np.power(arr, power, dtype=np.float32).astype(np.float32)


def make_iter_targets(seed_probs_2d: np.ndarray, prev_probs_2d: np.ndarray | None, iter_idx: int) -> np.ndarray:
    """Blend seed and previous iteration probabilities, then apply power sharpening."""
    alpha = float(CFG.pseudo_iter.alpha_schedule[int(iter_idx)])
    if iter_idx == 0 or prev_probs_2d is None:
        target = np.asarray(seed_probs_2d, dtype=np.float32)
    else:
        target = (1.0 - alpha) * np.asarray(prev_probs_2d, dtype=np.float32) + alpha * np.asarray(seed_probs_2d, dtype=np.float32)
    power = float(CFG.pseudo_iter.power_schedule[int(iter_idx)])
    return apply_confidence_power(target, power)


def file_signal_scores(labels_3d: np.ndarray) -> np.ndarray:
    """Compute file-level signal scores from top-m max window responses."""
    max_per_window = np.asarray(labels_3d, dtype=np.float32).max(axis=2)
    top_m = max(1, min(int(CFG.pseudo_iter.top_m), max_per_window.shape[1]))
    part = np.partition(max_per_window, kth=max_per_window.shape[1] - top_m, axis=1)[:, -top_m:]
    return part.mean(axis=1).astype(np.float32)


def compute_sampling_weights(file_signal: np.ndarray, prev_exposure: np.ndarray) -> np.ndarray:
    """Compute capped file weights with cross-iteration exposure penalty."""
    signal = np.asarray(file_signal, dtype=np.float32)
    cap = float(np.quantile(signal, float(CFG.pseudo_iter.cap_quantile)))
    capped = np.minimum(signal, cap)
    base = np.maximum(float(CFG.pseudo_iter.min_weight), capped) ** float(CFG.pseudo_iter.sampling_gamma)
    weights = base / np.sqrt(1.0 + np.asarray(prev_exposure, dtype=np.float32))
    return np.maximum(weights, 1e-8).astype(np.float64)


def signal_bucket_indices(file_signal: np.ndarray) -> dict[str, np.ndarray]:
    """Split files into high/mid/low signal buckets by rank."""
    n_files = int(len(file_signal))
    order = np.argsort(np.asarray(file_signal, dtype=np.float32))[::-1]
    n_high = int(round(n_files * float(CFG.pseudo_iter.high_signal_pool_frac)))
    n_mid = int(round(n_files * float(CFG.pseudo_iter.mid_signal_pool_frac)))
    n_high = min(max(n_high, 0), n_files)
    n_mid = min(max(n_mid, 0), n_files - n_high)
    return {
        "high": np.sort(order[:n_high]),
        "mid": np.sort(order[n_high : n_high + n_mid]),
        "low": np.sort(order[n_high + n_mid :]),
    }


def weighted_choice_without_replacement(
    candidates: np.ndarray,
    weights: np.ndarray,
    n_pick: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Weighted file sampling without replacement for one candidate bucket."""
    cand = np.asarray(candidates, dtype=np.int64)
    if n_pick <= 0 or cand.size == 0:
        return np.empty(0, dtype=np.int64)
    n_take = min(int(n_pick), int(cand.size))
    w = np.asarray(weights[cand], dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    return np.asarray(rng.choice(cand, size=n_take, replace=False, p=w), dtype=np.int64)


def sample_work_indices(file_signal: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample the 60% weighted work set using fixed high/mid/low quotas."""
    n_files = int(len(file_signal))
    n_work = max(1, int(round(n_files * float(CFG.pseudo_iter.work_frac))))
    buckets = signal_bucket_indices(file_signal)
    quotas = {
        "high": int(round(n_work * float(CFG.pseudo_iter.work_quota_high))),
        "mid": int(round(n_work * float(CFG.pseudo_iter.work_quota_mid))),
    }
    quotas["low"] = max(0, n_work - quotas["high"] - quotas["mid"])

    selected_parts: list[np.ndarray] = []
    for name in ("high", "mid", "low"):
        selected_parts.append(weighted_choice_without_replacement(buckets[name], weights, quotas[name], rng))
    selected = np.unique(np.concatenate(selected_parts)).astype(np.int64)
    if selected.shape[0] < n_work:
        remaining = np.setdiff1d(np.arange(n_files, dtype=np.int64), selected, assume_unique=False)
        fill = weighted_choice_without_replacement(remaining, weights, n_work - selected.shape[0], rng)
        selected = np.unique(np.concatenate([selected, fill])).astype(np.int64)
    return np.sort(selected[:n_work])


def split_work_train_eval(
    work_idx: np.ndarray,
    file_signal: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, Path]:
    """Split work set into stratified pseudo train/eval subsets."""
    work = np.asarray(work_idx, dtype=np.int64)
    n_eval = max(1, int(round(work.shape[0] * float(CFG.pseudo_iter.eval_frac_in_work))))
    buckets = signal_bucket_indices(file_signal)
    eval_parts: list[np.ndarray] = []
    for name in ("high", "mid", "low"):
        b_work = np.intersect1d(work, buckets[name], assume_unique=False)
        n_b_eval = int(round(n_eval * b_work.shape[0] / max(work.shape[0], 1)))
        if b_work.shape[0] > 1 and n_b_eval > 0:
            n_b_eval = min(n_b_eval, b_work.shape[0] - 1)
        rng.shuffle(b_work)
        eval_parts.append(b_work[:n_b_eval])
    eval_idx = np.unique(np.concatenate(eval_parts)).astype(np.int64) if eval_parts else np.empty(0, dtype=np.int64)
    if eval_idx.shape[0] < n_eval:
        remaining = np.setdiff1d(work, eval_idx, assume_unique=False)
        rng.shuffle(remaining)
        eval_idx = np.unique(np.concatenate([eval_idx, remaining[: n_eval - eval_idx.shape[0]]])).astype(np.int64)
    train_idx = np.setdiff1d(work, eval_idx, assume_unique=False).astype(np.int64)
    return np.sort(train_idx), np.sort(eval_idx)


def log_split_stats(name: str, idx: np.ndarray, file_signal: np.ndarray) -> None:
    """Log basic signal distribution stats for a file subset."""
    vals = np.asarray(file_signal, dtype=np.float32)[np.asarray(idx, dtype=np.int64)]
    if vals.size == 0:
        log_if_verbose(f"[iter split] {name}: empty")
        return
    log_if_verbose(
        f"[iter split] {name}: n={vals.size} min={float(vals.min()):.4f} "
        f"mean={float(vals.mean()):.4f} p50={float(np.quantile(vals, 0.50)):.4f} "
        f"p90={float(np.quantile(vals, 0.90)):.4f} max={float(vals.max()):.4f}"
    )


def clamp_site_ids_tensor(site_ids: torch.Tensor, n_sites: int) -> torch.Tensor:
    """Clamp site ids to the model embedding range."""
    return site_ids.clamp(0, int(n_sites) - 1)


def build_iter_model(
    *,
    pack_tr: PackedSet,
    n_classes: int,
    n_sites: int,
    n_families: int,
    class_to_family: list[int],
    perch_class_mapped: np.ndarray,
    cfg: IterCFG,
    iter_idx: int,
    device: torch.device,
) -> IterProtoSSMv2:
    """Instantiate one iteration-specific student model and seed prototypes."""
    cfg.proto = make_iter_proto_cfg(iter_idx)
    _, _, d_input = pack_tr.emb.shape
    model = IterProtoSSMv2(
        d_input=d_input,
        n_classes=n_classes,
        n_sites=n_sites,
        cfg_proto=cfg.proto,
        n_windows=N_WINDOWS,
        use_date_features=cfg.use_date_features,
        year_vocab_size=YEAR_VOCAB_SIZE,
        perch_class_mapped=perch_class_mapped,
        drop_path_rate=iter_drop_path_rate(iter_idx),
    ).to(device)
    if n_families > 0 and len(class_to_family) == n_classes:
        model.init_class_to_family_map(n_families, class_to_family)
    model.init_prototypes_from_data(
        torch.tensor(pack_tr.emb.reshape(-1, d_input), dtype=torch.float32, device=device),
        torch.tensor(pack_tr.labels.reshape(-1, n_classes), dtype=torch.float32, device=device),
    )
    return model


def resolve_n_sites(site_vocab: list[str], pack: PackedSet) -> int:
    """Use enough site embedding rows for all packed ids."""
    n_vocab = max(len(site_vocab), 2)
    pack_max = int(np.max(pack.site_ids)) + 1 if pack.site_ids.size > 0 else 2
    return max(n_vocab, pack_max)


def compute_pos_weight(labels: np.ndarray, masks: np.ndarray, cfg_proto: type[IterProtoCFG], device: torch.device) -> torch.Tensor:
    """Compute capped BCE pos_weight from soft pseudo-label mass."""
    n_cls = int(labels.shape[-1])
    if not bool(cfg_proto.use_class_pos_weight):
        return torch.ones(n_cls, device=device, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    m = torch.tensor(masks, dtype=torch.float32, device=device)
    pos = (y * m).sum(dim=(0, 1))
    total = m.sum() * y.shape[-1]
    return ((total - pos) / (pos + 1.0)).clamp(max=float(cfg_proto.pos_weight_cap))


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    """Masked BCEWithLogits loss for soft targets."""
    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=pos_weight[None, None, :],
    )
    return (bce * masks).sum() / (masks.sum() * logits.shape[-1] + 1e-9)


def rank_corr_loss(logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Differentiable row-wise Pearson rank-shape loss on probabilities."""
    probs = torch.sigmoid(logits)
    mask = masks.expand_as(probs)
    p = probs[mask > 0.0].view(-1, probs.shape[-1])
    y = targets[mask > 0.0].view(-1, targets.shape[-1])
    if p.shape[0] == 0:
        return logits.new_zeros(())
    p = p - p.mean(dim=1, keepdim=True)
    y = y - y.mean(dim=1, keepdim=True)
    corr = (p * y).sum(dim=1) / (p.norm(dim=1) * y.norm(dim=1) + 1e-9)
    return 1.0 - corr.mean()


def rank_corr_per_class_row_loss(logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Batch-local per-class row-rank shape loss, closer to final per-class Spearman diagnostics."""
    probs = torch.sigmoid(logits).reshape(-1, logits.shape[-1])
    y = targets.reshape(-1, targets.shape[-1])
    m = masks.reshape(-1, 1).expand_as(probs)
    valid_counts = m.sum(dim=0)
    active = valid_counts > 1.0
    if not bool(active.any()):
        return logits.new_zeros(())
    p = probs[:, active]
    y = y[:, active]
    m = m[:, active]
    p_sum = (p * m).sum(dim=0, keepdim=True)
    y_sum = (y * m).sum(dim=0, keepdim=True)
    denom = valid_counts[active].view(1, -1).clamp_min(1.0)
    p = (p - p_sum / denom) * m
    y = (y - y_sum / denom) * m
    corr = (p * y).sum(dim=0) / (p.norm(dim=0) * y.norm(dim=0) + 1e-9)
    return 1.0 - corr.mean()


def pseudo_rank_corr_loss(logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Dispatch pseudo-anchor rank loss according to the configured correlation axis."""
    if bool(CFG.pseudo_iter.rank_corr_per_class_rows):
        return rank_corr_per_class_row_loss(logits, targets, masks)
    return rank_corr_loss(logits, targets, masks)


def total_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    """BCE primary loss for the mixed Clean/Pseudo objective."""
    return masked_bce_loss(logits, targets, masks, pos_weight)


def tensor_batch(pack: PackedSet, idx: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    """Materialize a PackedSet mini-batch on device."""
    return {
        "emb": torch.tensor(pack.emb[idx], dtype=torch.float32, device=device),
        "logits": torch.tensor(pack.logits[idx], dtype=torch.float32, device=device),
        "labels": torch.tensor(pack.labels[idx], dtype=torch.float32, device=device),
        "masks": torch.tensor(pack.masks[idx], dtype=torch.float32, device=device),
        "site": torch.tensor(pack.site_ids[idx], dtype=torch.long, device=device),
        "hour": torch.tensor(pack.hour_ids[idx], dtype=torch.long, device=device),
        "year": torch.tensor(pack.year_ids[idx], dtype=torch.long, device=device),
        "doy_sin": torch.tensor(pack.doy_sin[idx], dtype=torch.float32, device=device),
        "doy_cos": torch.tensor(pack.doy_cos[idx], dtype=torch.float32, device=device),
    }


def sample_mix_lambda(iter_idx: int, rng: np.random.Generator) -> float:
    """Sample the Clean/Pseudo mix coefficient for one batch.

    When mixup_beta > 0, lam ~ Beta(mixup_beta, mixup_beta), overriding all fixed-lambda settings.
    """
    if int(iter_idx) == 0:
        return float(CFG.pseudo_iter.iter0_mix_lambda)
        
    if float(CFG.pseudo_iter.mixup_beta) > 0.0:
        return float(rng.beta(float(CFG.pseudo_iter.mixup_beta), float(CFG.pseudo_iter.mixup_beta)))
    if int(iter_idx) == 0 or bool(CFG.pseudo_iter.fixed_mix_lambda):
        return float(CFG.pseudo_iter.iter0_mix_lambda)
    return float(rng.uniform(float(CFG.pseudo_iter.mix_lambda_lo), float(CFG.pseudo_iter.mix_lambda_hi)))


def _resolve_mix_feature_mode(iter_idx: int) -> str:
    """Return effective mix_feature_mode string, applying iter0 override when applicable."""
    if int(iter_idx) == 0:
        override = str(CFG.pseudo_iter.iter0_mix_feature_mode).strip().lower()
        if override:
            return override
    return str(CFG.pseudo_iter.mix_feature_mode).strip().lower()


def _build_adaptive_lam_seq(
    clean_emb: torch.Tensor,
    pseudo_labels: torch.Tensor,
    lam_v: float,
    rng: np.random.Generator,
    class_to_family: list[int] | None,
    family_names: list[str] | None,
) -> tuple[torch.Tensor, int, int]:
    """Per-file lam_seq for adaptive mode: linear for linear-family files, cutmix for others.

    Linear families are matched by name via CFG.pseudo_iter.adaptive_linear_families against
    family_names[class_to_family[top_class]].  Falls back to cutmix when mapping is unavailable.
    Returns (lam_seq, n_linear, n_cutmix).
    """
    B, nw, _ = clean_emb.shape
    linear_fnames = set(str(x).strip() for x in CFG.pseudo_iter.adaptive_linear_families)
    # File-level top class: average across windows, argmax across classes.
    file_probs = pseudo_labels.float().mean(dim=1)  # [B, n_classes]
    top_class = file_probs.argmax(dim=-1).cpu().tolist()  # [B]
    lam_np = np.zeros((B, nw, 1), dtype=np.float32)
    n_linear = 0
    n_cutmix = 0
    for b in range(B):
        tc = int(top_class[b])
        use_linear = False
        if class_to_family is not None and family_names is not None:
            fam_idx = int(class_to_family[tc])
            if fam_idx < len(family_names):
                use_linear = family_names[fam_idx] in linear_fnames
        if use_linear:
            lam_np[b, :, 0] = lam_v
            n_linear += 1
        else:
            lam_np[b, :, 0] = (rng.random(nw) < lam_v).astype(np.float32)
            n_cutmix += 1
    return torch.tensor(lam_np, dtype=clean_emb.dtype, device=clean_emb.device), n_linear, n_cutmix


def mix_clean_pseudo_batch(
    clean: dict[str, torch.Tensor],
    pseudo: dict[str, torch.Tensor],
    lam: float,
    rng: np.random.Generator,
    *,
    iter_idx: int = -1,
    class_to_family: list[int] | None = None,
    family_names: list[str] | None = None,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Mix clean hard-label files and pseudo soft-label files one-to-one.

    Returns (mixed_batch, adaptive_linear_count, adaptive_cutmix_count).
    Counts are 0 for non-adaptive modes.
    """
    lam_v = float(lam)
    feature_mode = _resolve_mix_feature_mode(iter_idx)
    adapt_linear = 0
    adapt_cutmix = 0
    if feature_mode == "linear":
        B, nw = clean["emb"].shape[0], clean["emb"].shape[1]
        wfrac = float(CFG.pseudo_iter.mix_linear_window_frac)
        if wfrac >= 1.0:
            lam_seq = clean["emb"].new_full((B, nw, 1), lam_v)
        else:
            # Randomly select a fraction of windows per file to receive the clean signal.
            n_keep = max(1, int(round(wfrac * nw)))
            keep_np = np.zeros((B, nw, 1), dtype=np.float32)
            for b in range(B):
                kept = rng.choice(nw, size=n_keep, replace=False)
                keep_np[b, kept, 0] = lam_v
            lam_seq = torch.tensor(keep_np, dtype=clean["emb"].dtype, device=clean["emb"].device)
    elif feature_mode == "temporal_cutmix":
        clean_keep_np = (rng.random((clean["emb"].shape[0], clean["emb"].shape[1], 1)) < lam_v).astype(np.float32)
        lam_seq = torch.tensor(clean_keep_np, dtype=clean["emb"].dtype, device=clean["emb"].device)
    elif feature_mode == "adaptive":
        lam_seq, adapt_linear, adapt_cutmix = _build_adaptive_lam_seq(
            clean["emb"], pseudo["labels"], lam_v, rng, class_to_family, family_names
        )
    else:
        raise ValueError(
            f"Unsupported mix_feature_mode={feature_mode!r}; "
            "expected 'linear', 'temporal_cutmix', or 'adaptive'."
        )
    if bool(CFG.pseudo_iter.keep_pseudo_when_clean_unmasked):
        lam_seq = lam_seq * clean["masks"].clamp(0.0, 1.0)
    clean_labels = clean["labels"] * clean["masks"]
    linear_labels = lam_seq * clean_labels + (1.0 - lam_seq) * pseudo["labels"]
    label_mode = str(CFG.pseudo_iter.label_mix_mode).strip().lower()
    if label_mode == "linear":
        mixed_labels = linear_labels
    elif label_mode == "max":
        # Only overlay clean label max if clean mixup ratio (lam_seq) is >= 0.5.
        # If clean ratio is < 0.5, we fallback to linear_labels to match the feature contribution ratio.
        mixed_labels = torch.where(lam_seq >= 0.5, torch.maximum(clean_labels, pseudo["labels"]), linear_labels)
    else:
        raise ValueError(f"Unsupported label_mix_mode={CFG.pseudo_iter.label_mix_mode!r}; expected 'linear' or 'max'.")
    mixed = {
        "emb": lam_seq * clean["emb"] + (1.0 - lam_seq) * pseudo["emb"],
        "logits": lam_seq * clean["logits"] + (1.0 - lam_seq) * pseudo["logits"],
        "labels": mixed_labels,
        "masks": pseudo["masks"],
    }
    lam_file = lam_seq.mean(dim=(1, 2))
    mixed["doy_sin"] = (lam_file * clean["doy_sin"] + (1.0 - lam_file) * pseudo["doy_sin"]).to(clean["doy_sin"].dtype)
    mixed["doy_cos"] = (lam_file * clean["doy_cos"] + (1.0 - lam_file) * pseudo["doy_cos"]).to(clean["doy_cos"].dtype)
    pick_clean = lam_file >= 0.5
    mixed["site"] = torch.where(pick_clean, clean["site"], pseudo["site"])
    mixed["hour"] = torch.where(pick_clean, clean["hour"], pseudo["hour"])
    mixed["year"] = torch.where(pick_clean, clean["year"], pseudo["year"])
    return mixed, adapt_linear, adapt_cutmix


def apply_feature_noise(batch: dict[str, torch.Tensor], rng: np.random.Generator, iter_idx: int) -> dict[str, torch.Tensor]:
    """Apply time-step masking and channel dropout to mixed embeddings."""
    emb = batch["emb"]
    if bool(CFG.pseudo_iter.time_mask_enabled) and emb.shape[1] > 1:
        width = int(rng.integers(1, max(2, int(CFG.pseudo_iter.time_mask_max_width) + 1)))
        width = min(width, emb.shape[1])
        starts = rng.integers(0, emb.shape[1] - width + 1, size=emb.shape[0])
        emb = emb.clone()
        for i, st in enumerate(starts.tolist()):
            emb[i, st : st + width, :] = 0.0
    drop = iter_channel_dropout(iter_idx)
    if drop > 0.0:
        keep = 1.0 - drop
        mask = torch.empty((emb.shape[0], 1, emb.shape[2]), dtype=emb.dtype, device=emb.device).bernoulli_(keep)
        emb = emb * mask / max(keep, 1e-6)
    out = dict(batch)
    out["emb"] = emb
    return out


def epoch_pseudo_order(train_global_idx: np.ndarray, weights: np.ndarray, epoch_idx: int, iter_idx: int) -> np.ndarray:
    """Weighted no-replacement pseudo file order for one epoch."""
    rng = np.random.default_rng(iter_seed(iter_idx, 20_000 + epoch_idx))
    local_weights = np.asarray(weights[train_global_idx], dtype=np.float64)
    local_weights = local_weights / max(float(local_weights.sum()), 1e-12)
    return np.asarray(
        rng.choice(train_global_idx, size=len(train_global_idx), replace=False, p=local_weights),
        dtype=np.int64,
    )


def train_one_epoch(
    model: IterProtoSSMv2,
    pack_all: PackedSet,
    clean_pack: PackedSet,
    train_global_idx: np.ndarray,
    weights: np.ndarray,
    optimizer: torch.optim.Optimizer,
    *,
    iter_idx: int,
    epoch_idx: int,
    pos_weight: torch.Tensor,
    device: torch.device,
    focus_pool: FocusMixPool | None = None,
    class_to_family: list[int] | None = None,
    family_names: list[str] | None = None,
    rank_pack_all: PackedSet | None = None,
) -> tuple[float, float | None, int, int]:
    """Train one mixed Clean/Pseudo epoch and optionally report rank-correlation loss.

    When rank_pack_all is provided ("prob" train_space_mode), the rank-correlation
    loss is computed against the rank-space labels from rank_pack_all instead of
    the probability-space labels in pack_all.  The main BCE training loss still
    uses pack_all (probability-space targets).
    """
    model.train()
    batch_size = max(1, int(CFG.pseudo_iter.train_file_batch_size))
    order = epoch_pseudo_order(train_global_idx, weights, epoch_idx, iter_idx)
    rng_np = np.random.default_rng(iter_seed(iter_idx, 30_000 + epoch_idx))
    clean_n = int(clean_pack.emb.shape[0])
    losses: list[float] = []
    rank_losses: list[float] = []
    focus_mix_total = 0
    mix_slot_total = 0
    adapt_linear_total = 0
    adapt_cutmix_total = 0
    for start in range(0, len(order), batch_size):
        pseudo_idx = order[start : start + batch_size]
        clean_idx = rng_np.integers(0, clean_n, size=len(pseudo_idx), endpoint=False)
        pseudo = tensor_batch(pack_all, pseudo_idx, device)
        clean = tensor_batch(clean_pack, clean_idx, device)
        mix_slot_total += int(len(pseudo_idx))
        focus_mix_total += assign_batch_focus_mix_slots(clean, pseudo, pool=focus_pool, rng=rng_np)
        lam = sample_mix_lambda(iter_idx, rng_np)
        batch, al, ac = mix_clean_pseudo_batch(clean, pseudo, lam, rng_np, iter_idx=iter_idx, class_to_family=class_to_family, family_names=family_names)
        adapt_linear_total += al
        adapt_cutmix_total += ac
        batch = apply_feature_noise(batch, rng_np, iter_idx)
        batch["site"] = clamp_site_ids_tensor(batch["site"], int(model.site_emb.num_embeddings))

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
        loss = total_loss(logits, batch["labels"], batch["masks"], pos_weight)
        if bool(CFG.pseudo_iter.rank_corr_loss_enabled) and float(CFG.pseudo_iter.rank_corr_weight) > 0.0:
            pseudo_site = clamp_site_ids_tensor(pseudo["site"], int(model.site_emb.num_embeddings))
            pseudo_logits_out, _, _ = model(
                pseudo["emb"],
                pseudo["logits"],
                pseudo_site,
                pseudo["hour"],
                pseudo["year"],
                pseudo["doy_sin"],
                pseudo["doy_cos"],
                None,
            )
            # In "prob" mode, use the rank-anchor labels for the rank-correlation
            # regularisation so training stays in prob space while rank order is
            # still guided by the best known rank reference.
            if rank_pack_all is not None:
                rank_batch = tensor_batch(rank_pack_all, pseudo_idx, device)
                rank_targets = rank_batch["labels"]
                rank_masks = rank_batch["masks"]
            else:
                rank_targets = pseudo["labels"]
                rank_masks = pseudo["masks"]
            rank_loss = pseudo_rank_corr_loss(pseudo_logits_out, rank_targets, rank_masks)
            loss = loss + float(CFG.pseudo_iter.rank_corr_weight) * rank_loss
            rank_losses.append(float(rank_loss.detach().item()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
    train_loss = float(np.mean(losses)) if losses else float("nan")
    rank_loss_mean = float(np.mean(rank_losses)) if rank_losses else None
    return train_loss, rank_loss_mean, focus_mix_total, mix_slot_total, adapt_linear_total, adapt_cutmix_total


@torch.no_grad()
def eval_pseudo_bce(
    model: IterProtoSSMv2,
    pack_eval: PackedSet,
    pos_weight: torch.Tensor,
    device: torch.device,
) -> float:
    """Pure pseudo eval BCE without mixup or feature noise."""
    model.eval()
    batch_size = max(1, int(CFG.pseudo_iter.train_file_batch_size))
    losses: list[float] = []
    for start in range(0, int(pack_eval.emb.shape[0]), batch_size):
        idx = np.arange(start, min(start + batch_size, int(pack_eval.emb.shape[0])), dtype=np.int64)
        batch = tensor_batch(pack_eval, idx, device)
        batch["site"] = clamp_site_ids_tensor(batch["site"], int(model.site_emb.num_embeddings))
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
        losses.append(float(masked_bce_loss(logits, batch["labels"], batch["masks"], pos_weight).item()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def eval_mixed_pseudo_bce(
    model: IterProtoSSMv2,
    pack_eval: PackedSet,
    pos_weight: torch.Tensor,
    *,
    iter_idx: int,
    epoch_idx: int,
    device: torch.device,
) -> tuple[float, int, int]:
    """Evaluate held-out pseudo files on pure (unmixed) pseudo labels.

    No clean-audio mixup is applied so that the checkpoint metric reflects
    how well the model fits the pseudo-label distribution itself.
    Returns (loss, 0, 0) — the two trailing zeros are kept for call-site
    compatibility with the focus-mix accounting accumulators.
    """
    model.eval()
    batch_size = max(1, int(CFG.pseudo_iter.train_file_batch_size))
    losses: list[float] = []
    for start in range(0, int(pack_eval.emb.shape[0]), batch_size):
        idx = np.arange(start, min(start + batch_size, int(pack_eval.emb.shape[0])), dtype=np.int64)
        batch = tensor_batch(pack_eval, idx, device)
        batch["site"] = clamp_site_ids_tensor(batch["site"], int(model.site_emb.num_embeddings))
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
        losses.append(float(masked_bce_loss(logits, batch["labels"], batch["masks"], pos_weight).item()))
    ev_loss = float(np.mean(losses)) if losses else float("nan")
    return ev_loss, 0, 0


@torch.no_grad()
def predict_pack_probs(model: IterProtoSSMv2, pack: PackedSet, device: torch.device) -> np.ndarray:
    """Run full-pack inference and return row-aligned probabilities."""
    model.eval()
    batch_size = max(1, int(CFG.pseudo_iter.train_file_batch_size))
    out_parts: list[np.ndarray] = []
    for start in range(0, int(pack.emb.shape[0]), batch_size):
        idx = np.arange(start, min(start + batch_size, int(pack.emb.shape[0])), dtype=np.int64)
        batch = tensor_batch(pack, idx, device)
        batch["site"] = clamp_site_ids_tensor(batch["site"], int(model.site_emb.num_embeddings))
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
        out_parts.append(torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out_parts, axis=0).reshape(-1, pack.labels.shape[-1]).astype(np.float32)


@torch.no_grad()
def eval_real_diagnostic(model: IterProtoSSMv2, clean_pack: PackedSet, device: torch.device) -> float:
    """Report real66 diagnostic AUC only; never used for checkpoint selection."""
    model.eval()
    batch = tensor_batch(clean_pack, np.arange(clean_pack.emb.shape[0], dtype=np.int64), device)
    batch["site"] = clamp_site_ids_tensor(batch["site"], int(model.site_emb.num_embeddings))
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
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    auc = _val_macro_auc_masked(logits, batch["labels"], batch["masks"], macro_mask_fast_auc_fn=macro_mask_fast_auc)
    diag = format_masked_diag_metrics(clean_pack.labels, probs, clean_pack.masks)
    log_if_verbose(f"[iter][real66] macro_auc={float(auc):.4f} {diag}")
    return float(auc)


def unwrap_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    """Save a pure CPU state_dict."""
    core = model.module if hasattr(model, "module") else model
    return {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}


def iter_model_meta_path(weights_path: Path) -> Path:
    """Derive the companion JSON meta path for a checkpoint file.

    Example: best_pseudo_train_iter0.pth -> best_pseudo_train_iter0.meta.json
    The .pth file is kept as-is; this returns a separate companion path.
    """
    p = Path(weights_path)
    return p.with_name(p.stem + ".meta.json")


def save_iter_model_meta(weights_path: Path, iter_idx: int, cfg: IterCFG) -> None:
    """Save a critical-config snapshot alongside the checkpoint for version-safe inference.

    The saved JSON records the fields that affect forward-pass behaviour and model
    architecture so that inference can reconstruct the exact model regardless of
    what the current CFG contains.
    """
    arch = ITER_ARCHES[int(iter_idx)]
    meta: dict = {
        "iter_idx": int(iter_idx),
        "arch": {k: arch[k] for k in ("n_ssm_layers", "d_model", "d_state")},
        "use_date_features": bool(cfg.use_date_features),
        "pseudo_iter": {
            "disable_perch_logits": bool(cfg.pseudo_iter.disable_perch_logits),
            "use_site_features": bool(cfg.pseudo_iter.use_site_features),
            "use_hour_features": bool(cfg.pseudo_iter.use_hour_features),
        },
    }
    meta_path = iter_model_meta_path(weights_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_state_into_iter_model(
    weights_path: Path,
    *,
    pack_tr: PackedSet,
    n_classes: int,
    n_sites: int,
    n_families: int,
    class_to_family: list[int],
    perch_class_mapped: np.ndarray,
    cfg: IterCFG,
    iter_idx: int,
    device: torch.device,
) -> IterProtoSSMv2:
    """Rebuild the iteration model and load saved best weights."""
    model = build_iter_model(
        pack_tr=pack_tr,
        n_classes=n_classes,
        n_sites=n_sites,
        n_families=n_families,
        class_to_family=class_to_family,
        perch_class_mapped=perch_class_mapped,
        cfg=cfg,
        iter_idx=iter_idx,
        device=device,
    )
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=False)
    return model


def run_one_iter(
    *,
    iter_idx: int,
    pack_all: PackedSet,
    clean_pack: PackedSet,
    weights: np.ndarray,
    prev_exposure: np.ndarray,
    n_classes: int,
    n_sites: int,
    n_families: int,
    class_to_family: list[int],
    perch_class_mapped: np.ndarray,
    primary_labels: list[str],
    row_ids_flat: np.ndarray,
    cfg: IterCFG,
    device: torch.device,
    focus_pool: FocusMixPool | None = None,
    family_names: list[str] | None = None,
    rank_pack_all: PackedSet | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train one iteration and refresh full pseudo probabilities.

    rank_pack_all: when train_space_mode=="prob", a PackedSet whose labels contain
        the rank-anchor targets (from seed_rank_csv_relpath).  Passed through to
        train_one_epoch so rank_corr_loss is computed against rank-space targets
        rather than the probability-space training labels.
    """
    rng = np.random.default_rng(iter_seed(iter_idx, 1_000))
    file_signal = file_signal_scores(pack_all.labels)
    work_idx = sample_work_indices(file_signal, weights, rng)
    train_idx, eval_idx = split_work_train_eval(work_idx, file_signal, rng)
    if int(CFG.pseudo_iter.dryrun_n_files) > 0:
        train_idx = train_idx[: int(CFG.pseudo_iter.dryrun_n_files)]
        eval_idx = eval_idx[: max(1, min(len(eval_idx), int(CFG.pseudo_iter.dryrun_n_files) // 5))]
    log_if_verbose(
        f"[iter {iter_idx}] work={len(work_idx)} train={len(train_idx)} eval={len(eval_idx)} "
        f"all={pack_all.emb.shape[0]}"
    )
    log_split_stats(f"iter{iter_idx}/train", train_idx, file_signal)
    log_split_stats(f"iter{iter_idx}/eval", eval_idx, file_signal)

    pack_tr = subset_pack(pack_all, train_idx)
    pack_ev = subset_pack(pack_all, eval_idx)
    model = build_iter_model(
        pack_tr=pack_tr,
        n_classes=n_classes,
        n_sites=n_sites,
        n_families=n_families,
        class_to_family=class_to_family,
        perch_class_mapped=perch_class_mapped,
        cfg=cfg,
        iter_idx=iter_idx,
        device=device,
    )

    pos_weight = compute_pos_weight(pack_tr.labels, pack_tr.masks, cfg.proto, device=device).detach()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.proto.lr),
        weight_decay=float(cfg.proto.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(cfg.proto.lr),
        epochs=int(cfg.proto.n_epochs),
        steps_per_epoch=1,
        pct_start=0.1,
        anneal_strategy="cos",
    )

    best_loss = float("inf")
    best_pure_loss = float("inf")
    best_epoch = 0
    wait = 0
    n_epochs_run = 0
    train_focus_mix_sum = 0
    train_mix_slot_sum = 0
    eval_focus_mix_sum = 0
    eval_mix_slot_sum = 0
    adapt_linear_sum = 0
    adapt_cutmix_sum = 0
    weights_path = OUTPUT_DIR / str(CFG.pseudo_iter.output_weights_template).format(iter_idx=iter_idx)
    for epoch_idx in range(int(cfg.proto.n_epochs)):
        n_epochs_run += 1
        tr_loss, tr_rank_loss, tr_focus_mix, tr_mix_slots, tr_al, tr_ac = train_one_epoch(
            model,
            pack_all,
            clean_pack,
            train_idx,
            weights,
            optimizer,
            iter_idx=iter_idx,
            epoch_idx=epoch_idx,
            pos_weight=pos_weight,
            device=device,
            focus_pool=focus_pool,
            class_to_family=class_to_family,
            family_names=family_names,
            rank_pack_all=rank_pack_all,
        )
        train_focus_mix_sum += int(tr_focus_mix)
        train_mix_slot_sum += int(tr_mix_slots)
        adapt_linear_sum += int(tr_al)
        adapt_cutmix_sum += int(tr_ac)
        mixed_ev_loss, ev_focus_mix, ev_mix_slots = eval_mixed_pseudo_bce(
            model,
            pack_ev,
            pos_weight,
            iter_idx=iter_idx,
            epoch_idx=epoch_idx,
            device=device,
        )
        eval_focus_mix_sum += int(ev_focus_mix)
        eval_mix_slot_sum += int(ev_mix_slots)
        if bool(CFG.pseudo_iter.pure_eval_guard_enabled):
            pure_ev_loss = eval_pseudo_bce(model, pack_ev, pos_weight, device)
        else:
            pure_ev_loss = float("nan")
        scheduler.step()
        if np.isfinite(pure_ev_loss):
            best_pure_loss = min(best_pure_loss, float(pure_ev_loss))
        metric_loss = mixed_ev_loss
        pure_guard_ok = True
        if bool(CFG.pseudo_iter.pure_eval_guard_enabled) and np.isfinite(best_pure_loss) and np.isfinite(pure_ev_loss):
            pure_guard_ok = pure_ev_loss <= best_pure_loss + float(CFG.pseudo_iter.pure_eval_guard_abs_delta)
        improved = (
            np.isfinite(metric_loss)
            and (metric_loss < best_loss - float(cfg.proto.es_min_delta))
            and pure_guard_ok
        )
        if improved:
            best_loss = float(metric_loss)
            best_epoch = int(epoch_idx) + 1
            wait = 0
            torch.save(unwrap_state_dict_cpu(model), weights_path)
            save_iter_model_meta(weights_path, iter_idx, cfg)
        else:
            wait += 1
        if bool(CFG.pseudo_iter.pure_eval_guard_enabled):
            rank_log = f" train_rank_corr_loss={tr_rank_loss:.6f}" if tr_rank_loss is not None else ""
            log_if_verbose(
                f"[iter {iter_idx}] epoch={epoch_idx + 1}/{cfg.proto.n_epochs} "
                f"train_loss={tr_loss:.6f}{rank_log} mixed_eval_bce={mixed_ev_loss:.6f} "
                f"pure_eval_bce={pure_ev_loss:.6f} best_mixed={best_loss:.6f} "
                f"pure_guard={pure_guard_ok} wait={wait}/{cfg.proto.patience}"
            )
        else:
            rank_log = f" train_rank_corr_loss={tr_rank_loss:.6f}" if tr_rank_loss is not None else ""
            log_if_verbose(
                f"[iter {iter_idx}] epoch={epoch_idx + 1}/{cfg.proto.n_epochs} "
                f"train_loss={tr_loss:.6f}{rank_log} mixed_eval_bce={mixed_ev_loss:.6f} "
                f"best_mixed={best_loss:.6f} wait={wait}/{cfg.proto.patience}"
            )
        if wait >= int(cfg.proto.patience):
            log_if_verbose(f"[iter {iter_idx}] early stop at epoch={epoch_idx + 1}")
            break

    log_focus_mix_iter_summary(
        iter_idx=iter_idx,
        train_focus=train_focus_mix_sum,
        train_slots=train_mix_slot_sum,
        eval_focus=eval_focus_mix_sum,
        eval_slots=eval_mix_slot_sum,
        n_epochs=n_epochs_run,
        pool=focus_pool,
    )
    if adapt_linear_sum + adapt_cutmix_sum > 0:
        total_adapt = adapt_linear_sum + adapt_cutmix_sum
        log_if_verbose(
            f"[iter {iter_idx}] adaptive mixup over {n_epochs_run} epochs: "
            f"linear={adapt_linear_sum} ({100*adapt_linear_sum/total_adapt:.1f}%) "
            f"cutmix={adapt_cutmix_sum} ({100*adapt_cutmix_sum/total_adapt:.1f}%)"
        )

    if not weights_path.exists():
        torch.save(unwrap_state_dict_cpu(model), weights_path)
        save_iter_model_meta(weights_path, iter_idx, cfg)
        best_epoch = int(cfg.proto.n_epochs)
        log_if_verbose(f"[iter {iter_idx}][warn] no improvement saved; wrote last state")

    best_model = load_state_into_iter_model(
        weights_path,
        pack_tr=pack_tr,
        n_classes=n_classes,
        n_sites=n_sites,
        n_families=n_families,
        class_to_family=class_to_family,
        perch_class_mapped=perch_class_mapped,
        cfg=cfg,
        iter_idx=iter_idx,
        device=device,
    )
    if bool(CFG.pseudo_iter.eval_real_soundscapes_after_iter):
        eval_real_diagnostic(best_model, clean_pack, device)
    probs = predict_pack_probs(best_model, pack_all, device)
    probs_path = OUTPUT_DIR / str(CFG.pseudo_iter.output_probs_template).format(iter_idx=iter_idx)
    save_pseudo_probs_csv(probs_path, row_ids_flat, probs, primary_labels)
    prev_exposure_new = np.zeros_like(prev_exposure, dtype=np.float32)
    prev_exposure_new[train_idx] = 1.0
    log_if_verbose(f"[iter {iter_idx}] saved weights={weights_path} best_epoch={best_epoch} best_mixed_eval_bce={best_loss:.6f}")
    return probs, prev_exposure_new, probs_path


def run_main() -> None:
    """End-to-end multi-iteration pseudo-label training."""
    t0 = time.time()
    set_seed(SEED)
    log_if_verbose(
        f"[iter] env IS_KAGGLE={env_utils.IS_KAGGLE} IS_IN_LOCAL={_RUN_IN_LOCAL} "
        f"DEVICE={DEVICE} OUTPUT_DIR={OUTPUT_DIR}"
    )

    sample_sub = pd.read_csv(SAMPLE_SUBMISSION_CSV)
    taxonomy_df = pd.read_csv(TAXONOMY_CSV)
    n_classes = len(sample_sub.columns) - 1
    primary_labels = sample_sub.columns[1:].tolist()
    n_families, class_to_family, grp_to_idx = build_taxonomy_groups(taxonomy_df, primary_labels)
    if n_families <= 0 or len(class_to_family) != n_classes:
        raise ValueError(
            f"Invalid taxonomy groups: n_families={n_families}, "
            f"class_to_family_len={len(class_to_family)}, n_classes={n_classes}"
        )
    # Build index-ordered family name list for adaptive mixup mode.
    family_names: list[str] = [""] * n_families
    for _grp_name, _grp_idx in grp_to_idx.items():
        family_names[int(_grp_idx)] = str(_grp_name)
    log_if_verbose(
        f"[taxonomy] n_families={n_families}; "
        f"sample names: {family_names[:8]} ..."
    )
    perch_mapping = build_perch_competition_mapping(Path(PERCH_MODEL_DIR), taxonomy_df, primary_labels)
    perch_class_mapped = perch_class_mapped_from_mapping(perch_mapping)
    site_vocab = build_global_site_vocab_from_cache_meta(
        DATA_CACHE_DIR / "soundscapes_meta.parquet",
        DATA_CACHE_DIR / "nolabels_soundscapes_meta.parquet",
        log_fn=log_if_verbose,
    )

    seed_row_ids, seed_probs_2d, seed_path = load_seed_probs(primary_labels)
    pack_base = build_nolabel_pack_from_probs(
        row_ids=seed_row_ids,
        probs=seed_probs_2d,
        primary_labels=primary_labels,
        site_vocab=site_vocab,
    )
    if pack_base.row_ids_2d is None:
        raise ValueError("Packed no-label set must include row_ids_2d for full re-inference export.")
    row_ids_flat = np.asarray(pack_base.row_ids_2d).reshape(-1).astype(str)
    clean_pack = build_real_pack(primary_labels=primary_labels, site_vocab=site_vocab, cfg=CFG)
    focus_pool = build_focus_mix_pool(
        cfg=CFG,
        data_cache_dir=DATA_CACHE_DIR,
        train_csv_path=BASE / "train.csv",
        primary_labels=primary_labels,
        clean_pack=clean_pack,
        n_classes=n_classes,
        log_fn=log_if_verbose,
    )
    n_sites = resolve_n_sites(site_vocab, pack_base)

    # In "prob" mode, load the rank-anchor matrix (rank CSV) separately.
    # It is used as the target for rank_corr_loss and as the Spearman reference,
    # while training BCE uses the raw probability labels loaded above.
    _is_prob_mode = str(CFG.pseudo_iter.train_space_mode).strip().lower() == "prob"
    if _is_prob_mode:
        rank_anchor_2d = load_rank_anchor_probs(primary_labels, seed_row_ids)
        rank_anchor_3d = rank_anchor_2d.reshape(pack_base.emb.shape[0], N_WINDOWS, n_classes)
        rank_pack_base: PackedSet | None = replace_pack_labels(pack_base, rank_anchor_3d)
        # Spearman summary compares outputs against rank-space reference in prob mode.
        spearman_ref_2d = rank_anchor_2d
    else:
        rank_pack_base = None
        # Spearman summary compares against the probability-space seed (existing behaviour).
        spearman_ref_2d = seed_probs_2d

    log_if_verbose(
        f"[iter] seed_probs={seed_path} n_sites={n_sites} "
        f"nolabel_files={pack_base.emb.shape[0]} clean_files={clean_pack.emb.shape[0]} "
        f"train_space_mode={CFG.pseudo_iter.train_space_mode}"
    )
    prev_probs = None
    prev_exposure = np.zeros(pack_base.emb.shape[0], dtype=np.float32)
    seed_probs_file = seed_probs_2d.reshape(pack_base.emb.shape[0], N_WINDOWS, n_classes)
    iter_outputs: list[tuple[int, np.ndarray, Path]] = []

    for iter_idx in range(int(CFG.pseudo_iter.n_iters)):
        target_2d = make_iter_targets(seed_probs_2d, prev_probs, iter_idx)
        target_3d = target_2d.reshape(pack_base.emb.shape[0], N_WINDOWS, n_classes)
        pack_iter = replace_pack_labels(pack_base, target_3d)
        file_signal = file_signal_scores(pack_iter.labels)
        weights = compute_sampling_weights(file_signal, prev_exposure)
        log_if_verbose(
            f"[iter {iter_idx}] alpha={CFG.pseudo_iter.alpha_schedule[iter_idx]} "
            f"power={CFG.pseudo_iter.power_schedule[iter_idx]} "
            f"channel_dropout={iter_channel_dropout(iter_idx):.3f} "
            f"drop_path_rate={iter_drop_path_rate(iter_idx):.3f} "
            f"signal_mean={float(file_signal.mean()):.4f}"
        )
        # rank_pack_iter mirrors the training pack but carries rank-anchor labels.
        # The features (emb, logits, site, …) are shared; only labels differ.
        rank_pack_iter: PackedSet | None = None
        if rank_pack_base is not None:
            # Apply same power schedule in rank space for iteration consistency.
            rank_target_2d = make_iter_targets(rank_anchor_2d, prev_probs, iter_idx)
            rank_target_3d = rank_target_2d.reshape(pack_base.emb.shape[0], N_WINDOWS, n_classes)
            rank_pack_iter = replace_pack_labels(pack_base, rank_target_3d)
        prev_probs, prev_exposure, probs_path = run_one_iter(
            iter_idx=iter_idx,
            pack_all=pack_iter,
            clean_pack=clean_pack,
            weights=weights,
            prev_exposure=prev_exposure,
            n_classes=n_classes,
            n_sites=n_sites,
            n_families=n_families,
            class_to_family=class_to_family,
            perch_class_mapped=perch_class_mapped,
            primary_labels=primary_labels,
            row_ids_flat=row_ids_flat,
            cfg=CFG,
            device=DEVICE,
            focus_pool=focus_pool,
            family_names=family_names,
            rank_pack_all=rank_pack_iter,
        )
        iter_outputs.append((iter_idx, prev_probs, probs_path))

    log_seed_spearman_summary(spearman_ref_2d, iter_outputs, primary_labels)
    elapsed = time.time() - t0
    log_if_verbose(f"[iter] done in {elapsed:.1f}s seed_rows={len(seed_probs_2d)}")


if __name__ == "__main__":
    run_main()
