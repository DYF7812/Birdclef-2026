# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-11T08:16:59.733477Z","iopub.execute_input":"2026-06-11T08:16:59.734625Z","iopub.status.idle":"2026-06-11T08:16:59.739758Z","shell.execute_reply.started":"2026-06-11T08:16:59.734571Z","shell.execute_reply":"2026-06-11T08:16:59.738648Z"}}
# BirdCLEF 2026 — train / infer 

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Setup

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-11T08:16:59.741353Z","iopub.execute_input":"2026-06-11T08:16:59.741793Z","iopub.status.idle":"2026-06-11T08:16:59.763321Z","shell.execute_reply.started":"2026-06-11T08:16:59.741761Z","shell.execute_reply":"2026-06-11T08:16:59.762248Z"}}
# Record notebook start time as early as possible; the 90-min Kaggle limit
import time as _time_module

NOTEBOOK_START_TIME = _time_module.time()

import sys
import os
import copy

UTILITY_SCRIPTS_DIR = "/kaggle/input/datasets/shane18/bc2026-utility-scripts"
if os.path.exists(UTILITY_SCRIPTS_DIR):
    sys.path.append(UTILITY_SCRIPTS_DIR)

# Check and set the running environment (env_utils.py lives at repo root; add root to PYTHONPATH on Kaggle if needed)
import env_utils  # type: ignore[import-not-found]

# Console / optional AUC diagnostics for this kernel only (env_utils stays minimal).
VERBOSE = (not env_utils.IS_SUBMITTING) 
COMPUTE_DIAGNOSTIC_AUC = VERBOSE

def log_if_verbose(*args, **kwargs) -> None:
    """Emit stdout only when VERBOSE (quiet on competition rerun / non-Interactive Batch on Kaggle)."""

    if VERBOSE:
        getattr(__import__("builtins"), "print")(*args, **kwargs)


log_if_verbose(
    f"Environment: IS_KAGGLE: {env_utils.IS_KAGGLE}, IS_SUBMITTING: {env_utils.IS_SUBMITTING}, "
    f"VERBOSE: {VERBOSE}"
)
log_if_verbose(
    f"Run type: IS_INTERACTIVE: {env_utils.IS_RUN_INTERACTIVE}, IS_BATCH: {env_utils.IS_RUN_BATCH}"
)

_RUN_IN_LOCAL = "IS_IN_LOCAL" in os.environ

if env_utils.IS_KAGGLE:
    _ORT_WHEELS = [
        "/kaggle/input/datasets/shane18/ortwheel/wheel/onnxruntime-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
    ]
    env_utils.check_and_install_wheels(_ORT_WHEELS)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Imports

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-11T08:16:59.765063Z","iopub.execute_input":"2026-06-11T08:16:59.765442Z","iopub.status.idle":"2026-06-11T08:16:59.775085Z","shell.execute_reply.started":"2026-06-11T08:16:59.765410Z","shell.execute_reply":"2026-06-11T08:16:59.774282Z"}}
import random
import time
from pathlib import Path
from typing import Any, Callable
import joblib

import numpy as np
import pandas as pd
import torch

# Import shared utilities (audio I/O, model loading, Perch extraction); modules at repo root.
from metrics_utils import (
    compute_class_auc_vector,
    format_grouped_macro_auc_metrics,
    macro_mask_fast_auc,
)
from diag_utils import (
    log_file_level_top1_change_ratio,
    log_grouped_value_stats,
    log_probe_fold_auc,
    log_probe_oof_global_diagnostics,
    log_proto_group_sim_alpha_means,
    log_residual_fold_metrics,
    run_oof_diagnostic_pipeline,
)
from eval_sed_oof import build_sed_oof_probs_flat_for_train_pack
from stack_ridgecv import build_stack_fusion_inlet_probs_3d, fit_ridgecv_sed_mass_ssm_sed

from bc2026_utils import *
from ssm_models import (
    ProtoSSMv2,
    ResidualSSM,
    SelectiveSSM,
    apply_residual_ssm_probs_inference as proto_apply_residual_ssm_probs_inference,
    apply_residual_ssm_probs_oof as proto_apply_residual_ssm_probs_oof,
    run_oof_5fold as proto_run_oof_5fold,
    train_residual_ssm_models as proto_train_residual_ssm_models,
)
from fold_data_prep import (
    PackedSet,
    build_global_site_vocab_from_cache_meta,
    list_group_oof_splits,
    load_perch_cache,
    load_perch_cache_for_row_ids,
    pack_by_file,
    resolve_aug_cache_dir,
    resolve_cache_file,
    subset_pack,
)
from train_data_prep import (
    apply_manual_slice_overrides,
    build_aug_labels_masks_from_csv,
    build_original_train_row_mask,
    build_packed_perch_family_te_teacher,
    class_group_has_ss_train_label,
    init_class_meta_catalog_at_startup,
    probe_use_perch_logits_effective,
    filter_aug_rows_by_source_trace,
    normalize_aug_target_classes,
    build_file_family_multi_hot,
    build_perch_teacher_cab_targets,
    prepare_flat_data_soundscape,
    prepare_train_flat_data,
    prepare_probe_features,
    flat_probe_non_emb_dims,
    build_taxonomy_groups,
)
from post_process import (
    apply_tax_hierarchical_smoothing_probs_3d,
    apply_cfg_tax_smoothing_probs_3d,
    apply_cfg_temporal_prob_smooth_3d,
    apply_final_postprocess,
    apply_per_taxon_temperature_probs_3d,
    apply_post_process_mul_probs_3d,
    apply_power_sharpen_probs_3d,
    apply_rank_power_mul_probs_3d,
    apply_submit_postprocess_chain,
    build_per_taxon_temperature_vector,
    build_stack_trunk_stage3_plain_3d,
    row_wise_adaptive_class_gates_enabled,
)
from pseudo_labels_prep import build_pseudo_training_rows, log_pseudo_merge_diagnostics
from pseudo_iter_infer import (
    build_pseudo_iter_class_weight_matrix,
    fuse_stack_with_pseudo_iter_rank,
    infer_pseudo_iter_probs_3d_list,
    pseudo_iter_fusion_enabled,
    resolve_pseudo_iter_n_sites,
)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # configuration

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-11T08:17:00.028149Z","iopub.execute_input":"2026-06-11T08:17:00.028696Z","iopub.status.idle":"2026-06-11T08:17:01.764687Z","shell.execute_reply.started":"2026-06-11T08:17:00.028661Z","shell.execute_reply":"2026-06-11T08:17:01.763674Z"}}
BASE = Path("/kaggle/input/competitions/birdclef-2026")
DATA_CACHE_DIR = Path("/kaggle/input/datasets/shane18/birdclef2026-cache")
SWAP_AUG_CACHE_DIR = Path("/kaggle/input/datasets/shane18/swap-aug")
SED_ONNX_DIR = Path("/kaggle/input/datasets/tuckerarrants/bc2026-distilled-sed-public")
PSEUDO_ITER_TRAIN_DIR = Path("/kaggle/input/notebooks/shane18/bc2026-pseudo-train/pseudo_iter_train")
OUTPUT_DIR = Path("/kaggle/working")
if _RUN_IN_LOCAL:
    BASE = Path("data")
    DATA_CACHE_DIR = Path("outputs/birdclef2026_cache")
    SWAP_AUG_CACHE_DIR = Path("outputs/swap-aug")
    SED_ONNX_DIR = Path("outputs/sed-onnx")
    OUTPUT_DIR = Path("outputs/vnew")
    PSEUDO_ITER_TRAIN_DIR = Path("outputs/pseudo_iter_train")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SUBMISSION_CSV = BASE / "sample_submission.csv"
TAXONOMY_CSV = BASE / "taxonomy.csv"
N_WINDOWS = 12
SEED = 42
DEVICE = torch.device("cpu")
YEAR_BASE = 2020          # year_idx = year - YEAR_BASE; idx 0 = unknown/out-of-range
YEAR_VOCAB_SIZE = 12      # covers 2020..2031 (idx 1..11) + unknown (idx 0)

# Fixed probability-space fusion for DRYRUN_NOLABELS_CACHE pseudo-label export (no TopN / per-class stack weights).
NOLABELS_PSEUDO_PROTO_WEIGHT: float = 0.65
NOLABELS_PSEUDO_SED_WEIGHT: float = 0.35

DRYRUN_NOLABELS_CACHE: bool = False
_NOLABELS_OUTPUT_MODE: str = "rank"  # "prob" | "rank"

os.environ["DRYRUN_NOLABELS_CACHE"] = "1" if DRYRUN_NOLABELS_CACHE else "0"

def _configure_cpu_threads() -> None:
    """Configure PyTorch CPU threading to use up to 4 cores."""
    n_cpu = int(os.cpu_count() or 1)
    n_threads = max(1, min(4, n_cpu))
    try:
        torch.set_num_threads(n_threads)
    except Exception:
        pass
    try:
        # Keep inter-op modest to avoid oversubscription in constrained runtimes.
        torch.set_num_interop_threads(max(1, min(2, n_threads)))
    except Exception:
        pass

from base_config import BaseCFG, ProtoCFG

# Frozen before CFG: 66 train_soundscapes class metadata (group/family/ss counts/train_files/id_site).
CLASS_META_CATALOG, PERCH_CLASS_MAPPED = init_class_meta_catalog_at_startup(
    base_dir=BASE,
    data_cache_dir=DATA_CACHE_DIR,
    sample_submission_csv=SAMPLE_SUBMISSION_CSV,
    taxonomy_csv=TAXONOMY_CSV,
    perch_model_dir=Path(PERCH_MODEL_DIR),
    revised_slice_overrides=BaseCFG.revised_slice_overrides,
    revised_slice_update_y=bool(BaseCFG.revised_slice_update_y),
    log_fn=log_if_verbose,
)
CLASS_GROUP_SS_BASE = np.asarray(CLASS_META_CATALOG.class_group, dtype=object)
CLASS_HAS_SS_TRAIN_LABEL = class_group_has_ss_train_label(CLASS_GROUP_SS_BASE)

# Per-class Perch logit diagnostics from labeled + nolabels soundscape caches (startup only).
_PERCH_LOGITS_CLASS_NAMES = [
    str(c) for c in pd.read_csv(SAMPLE_SUBMISSION_CSV, nrows=0).columns if str(c) != "row_id"
]
# if VERBOSE:
#     _labeled_perch_npz = resolve_cache_file(
#         [DATA_CACHE_DIR / "soundscapes_perch_cache.npz"],
#         "labeled soundscapes perch cache npz",
#     )
#     _nolabels_perch_npz = resolve_cache_file(
#         [DATA_CACHE_DIR / "nolabels_soundscapes_perch_cache.npz"],
#         "nolabels soundscapes perch cache npz",
#     )
#     analyze_soundscapes_perch_logits(
#         labeled_npz_path=_labeled_perch_npz,
#         nolabels_npz_path=_nolabels_perch_npz,
#         class_names=_PERCH_LOGITS_CLASS_NAMES,
#         logits_thr_lo=-3.0,
#         logits_thr_hi=-2.0,
#         log_fn=log_if_verbose,
#     )

# Max perch logits < -3.0
_POOR_PERCH_CLASSES = ["23150", "23154", "476521"]
# Max perch logits < 0 and fs files < 10 in B Group
_LOW_PERCH_CLASSES = [
    # "25214", "23724", "555123", "64898", "760266", "738183"
]

# Submit-only: reset listed A/B/C/D train x Perch groups to neutral 0.5 (empty disables).
# _SUBMIT_GROUP_RESET: tuple[str, ...] = ("A", "C", "B", "D")
_SUBMIT_GROUP_RESET: tuple[str, ...] = (
    # "C", "B", "D"
)


def row_wise_postprocess_extra_kwargs(cfg: BaseCFG, *, write_gate_csv: bool) -> dict[str, object]:
    """Catalog + optional gate audit path for ``apply_submit_postprocess_chain``."""
    gate_name = str(cfg.row_wise_gate_csv).strip()
    gate_path: Path | None = (
        OUTPUT_DIR / gate_name
        if write_gate_csv and gate_name and row_wise_adaptive_class_gates_enabled(cfg)
        else None
    )
    return {
        "class_group": CLASS_META_CATALOG.class_group,
        "ss_positive_windows": CLASS_META_CATALOG.ss_positive_windows,
        "train_files": CLASS_META_CATALOG.train_files,
        "row_wise_gate_csv_path": gate_path,
    }


class ProtoCFGStage1(ProtoCFG):
    # Stage1 ProtoSSM override defaults.
    # swa_enable: bool = True
    # stop_neighbor_avg_enable: bool = True
    # val_topk_checkpoint_enable: bool = True
    # patience: int = 15 #15
    # Stage1-only: load Phase 1 weights from DATA_CACHE_DIR/pseudo_pretrain/best_pretrain.pth.
    pseudo_pretrain_enable: bool = False
    pass

class CFG(BaseCFG):
    """
    Kaggle LB Submission Overrides.
    """
    dryrun_nolabels_cache: bool = False

    # Override top-level parameters here.
    # use_temporal_prob_smooth: bool = False
    # post_process_mul: str = "none"
    # post_process_mul_topn: int = 2
    post_process_mul_power: float = 0.75
    noise_suppression: bool = True
    submit_proto_cont_enabled: bool = True
    sed_spike_preserve: bool = True

    # row-wise: C1/E1 from row_wise_gate_lo/hi and row_wise_enhance_gate_lo/hi (see BaseCFG comments)
    row_wise_suppression: bool = True
    row_wise_gate_lo: float = 0.40
    row_wise_gate_hi: float = 0.40
    row_wise_row_perc: float = 0.5 #0.15
    row_wise_gap_thresh: float = 0.25
    row_wise_beta: float = 5.0

    row_wise_enhancement: bool = False
    row_wise_enhance_gate_lo: float = 0.05
    row_wise_enhance_gate_hi: float = 0.05
    row_wise_enhance_row_perc: float = 0.05
    row_wise_enhance_gap: float = 0.25
    row_wise_enhance_delta: float = 1.0
    row_wise_enhance_gamma_max: float = 1.15
    row_wise_enhance_row_signal_max: float = 0.20

    tax_smoothing_enable: bool = False
    tax_smoothing_mode: str = "rank"
    ssm_tax_smoothing: bool = True
    sed_tax_smoothing: bool = False

    power_alpha: float = 1.0  # only effective for rank_power_mul_topn > 1
    # rank_power_mul: str = "topn"
    rank_power_mul_topn: int = 1
    rank_power_mul_power: float = 1.2

    per_taxon_temperatures: bool = True

    # Temporal smooth
    smooth_linear_boundary_align_interior: bool = True
    # use_confidence_adaptive_event: bool = True
    # use_confidence_adaptive_linear: bool = True
    # confidence_adaptive_linear_invert_gate: bool = True
    smooth_family_event: tuple[str, ...] = ("Aves", "Reptilia", "Mammalia", "Unknown")

    train_only: bool = False
    # dryrun_n_files: int = 60

    use_proto: bool = True

    class proto(ProtoCFGStage1):
        pass

    class aug(BaseCFG.aug):
        pass

    class pseudo(BaseCFG.pseudo):
        enabled: bool = False
        group_alpha: dict[str, float] = {
            "A": 0.0,
            "B": 0.4,
            "C": 0.0,
            "D": 0.0,
        }
        class_alpha: dict[str, float] = {
            "nacnig1": 0.5,
            "rufhor2": 0.5,
            "strher2": 0.5,

            "326272": 0.4,
            "65377": 0.4,
            "67107": 0.4,
            "hyamac1": 0.4,
            # "47158son13": 0.4,
        }
        two_stage_blend_space: str = "logit" # prob, logit
        two_stage_logit_rms_align: bool = True
        use_for_cab: bool = False
        probe_override_enabled: bool = False
        probe_pseudo_max_rows: int = 1608
        # Full proto config class for pseudo mixed stage (stage2).
        class proto_override(ProtoCFGStage1):
            pseudo_pretrain_enable: bool = False
            mixup_enabled: bool = False
            use_family_aux: bool = False
            swa_enable: bool = False
            stop_neighbor_avg_enable: bool = False
            val_topk_checkpoint_enable: bool = False
            # patience: int = 15 #15
            log_every_epoch: bool = False
            # use_perch_family_te_head: bool = False
            # use_perch_family_te_distill: bool = False
            # unmapped_force_proto_alpha: bool = True

    class cab(BaseCFG.cab):
        use_focus_data: bool = False #True  # Globally enable/disable focus-audio data for CAB training.
        use_perch_logits: bool = False
        use_perch_family_te: bool = True #False
        fallback_within_fold: bool = True
        max_samples_per_class: int = 30 #120
        pca_dim: int = 128
        oof_fold_mode: str = "group" #"group ""combined_kfold"
        enabled: bool = False
        use_perch_teacher_targets: bool = True #False
        perch_teacher_eps: float = 0.02
        load_model: bool = True
        sample_weight_focus: float = 0.2 #0.04
        mixup_focus_ss_enabled: bool = True #False
        mixup_focus_ss_ratio: float = 0.25
        params: dict = {
            **BaseCFG.cab.params,
            "iterations": 150,
            "learning_rate": 0.1,
            "task_type": "CPU"
            # "depth": 4,
            # "border_count": 31,
        }
        use_geo_distance_feature: bool = True

    class stack(BaseCFG.stack):
        sed_enable: bool = False
        rank_power_weight_direct: bool = True
        
        # D group: enough ss files and ss+focus samples for stable RidgeCV SSM vs SED fit.
        ridgecv_class: list[str] = [
            *CLASS_META_CATALOG.select_primary_labels(
                group="D",
                ss_positive_files_gt=1,
                # ss_fc_samples_gt=36,
            ),
        ]
        ridgecv_w_sed_max: float = 0.50

        w_sed: float = 0.4
        w_sed_group: dict[str, float] = {
            "A": 0.6,
            "B": 0.3,
            "C": 0.25,
            "D": 0.5,
        }
        w_sed_class: dict[str, float] = {
            # less positive classes (< 12) and low AUC (< 0.85) in ProtoSSM,
            # more positive classes (> 12) and high AUC (> 0.95) in SED
            "bunibi1": 0.65,  # 0.576 vs 1.0
            "redjun": 0.65,   # 0.494 vs 0.992
            # SSM AUC < SED AUC
            "compot1": 0.6,   # 0.95 vs 0.99
            "plcjay1": 0.6,   # 0.954 vs 1.0
            "purjay1": 0.6,   # 0.921 vs 0.981
            "rutjac1": 0.6,   # 0.917 vs 0.968

            # rare SED train files in D group (train_files < 16) similar to B group
            **{
                lab: 0.4
                for lab in CLASS_META_CATALOG.select_primary_labels(
                    group="D",
                    ss_positive_files_gt=1,
                    train_files_lt=16,
                )
            },

            # Exceptoins: high AUC in ProtoSSM and low AUC in SED
            # "47144": 0.45, # from HC
            # "orwpar": 0.38, # from HC
            # "whtdov": 0.41, # from HC
            # "bufpar": 0.17, # from HC
            # "chvcon1": 0.15, # from HC
            
            "74113": 0.15, #0.4, SED AUC < 0.5
            "hyamac1": 0.4, # SED AUC 0.97, SSM AUC 0.99
            "fusfly1": 0.30, # SED AUC = 0.87, SSM AUC=0.99
            "nacnig1": 0.15, #0.6, #? SED AUC = 0.55, SSM AUC=0.82
            "strher2": 0.15, #0.6, SED AUC = 0.07, SSM AUC=0.74, Maybe error lables
            # rare classes in B group (train_files between and 6 and 14)
            **{
                lab: 0.25
                for lab in CLASS_META_CATALOG.select_primary_labels(
                    group="B",
                    train_files_lt=16,
                    train_files_gt=5,
                )
            },
            # rare classes in B group (train_files < 6)
            **{
                lab: 0.2
                for lab in CLASS_META_CATALOG.select_primary_labels(
                    group="B",
                    train_files_lt=6,
                )
            },
            **{lab: 0.6 for lab in _POOR_PERCH_CLASSES},
            **{lab: 0.5 for lab in _LOW_PERCH_CLASSES},

        }
        w_sed_family: dict[str, float] = {}
        # cab_single_fold_mode: str = "class_mean"
        w_cab_group: dict[str, float] = {
            "A": 0.3,
            "B": 0.0,
            "C": 0.0,
            "D": 0.0,
        }
        w_cab_family: dict[str, float] = {}
        w_cab_class: dict[str, float] = {
            **{lab: 0.3 for lab in _POOR_PERCH_CLASSES},
            # **{lab: 0.1 for lab in _LOW_PERCH_CLASSES},
            # rare classes in B group (train_files < 3)
            # **{
            #     lab: 0.1
            #     for lab in CLASS_META_CATALOG.select_primary_labels(
            #         group="B",
            #         train_files_lt=3,
            #     )
            # },
        }
        rank_power_classes: list[str] = [
            'A',
            'C',
            *_POOR_PERCH_CLASSES,
            # *_LOW_PERCH_CLASSES,
        ]
        pass

    class residual_ssm(BaseCFG.residual_ssm):
        # correction_weight: float = 0.5
        enabled: bool = True
        pass
    
    pairs_topk_mean: int = 3
    MIRROR_PAIRS: tuple = (
        ("47158son15", "47158son16"),
        ("47158son09", "47158son12"),
        ("47158son02", "47158son14"),
        (1.0, ("47158son19", "47158son20")),
        # ("47158son13", "47158son21", "47158son22", "47158son23")
        # ("47158son21", "47158son22", "47158son23"), # 22 -> 24 -> 24 in two same files
    )

def _validate_cfg_no_new_attrs(derived_cls: type, base_cls: type, scope: str) -> None:
    """Ensure derived config class only overrides attrs that already exist on base."""
    for name, value in vars(derived_cls).items():
        if name.startswith("_"):
            continue
        if isinstance(value, (staticmethod, classmethod)):
            continue
        # Keep methods out of config-schema validation.
        if not isinstance(value, type) and callable(value):
            continue
        if not hasattr(base_cls, name):
            raise AttributeError(
                f"{scope}.{name} is a new config attr; only overriding attrs defined in base_config.py is allowed"
            )
        base_value = getattr(base_cls, name)
        if isinstance(value, type) and isinstance(base_value, type):
            _validate_cfg_no_new_attrs(value, base_value, f"{scope}.{name}")

_validate_cfg_no_new_attrs(CFG, BaseCFG, "CFG")

# Per-class sigmas for two-stage Proto logit RMS alignment, filled during OOF when enabled.
# Same-process inference reads these; no disk artifact is written for sigmas.
_TWO_STAGE_LOGIT_RMS_SIGMA_STAGE1: np.ndarray | None = None
_TWO_STAGE_LOGIT_RMS_SIGMA_STAGE2: np.ndarray | None = None


def resolve_pseudo_pretrain_state_dict(
    data_cache_dir: Path,
    cfg_proto: type[ProtoCFG],
) -> dict[str, torch.Tensor] | None:
    """Resolve Phase 1 checkpoint under DATA_CACHE_DIR/pseudo_pretrain for Proto OOF init."""
    if not bool(cfg_proto.pseudo_pretrain_enable):
        return None
    subdir = Path(data_cache_dir) / str(cfg_proto.pseudo_pretrain_dir)
    candidates: list[Path] = [subdir / str(cfg_proto.pseudo_pretrain_weights_name)]
    if subdir.is_dir():
        candidates.extend(sorted(subdir.glob("*.pth")))
    weights_path = resolve_cache_file(candidates, "pseudo pretrain weights")
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"pseudo pretrain checkpoint must be a pure state_dict: {weights_path}")
    log_if_verbose(f"[proto] pseudo pretrain weights: {weights_path}")
    return state


def _build_cfg_for_mixed_pseudo_proto(cfg: CFG) -> type:
    """
    Build a CFG variant for ProtoSSM models trained with mixed pseudo rows.

    Rules:
    - only used for mixed pseudo ProtoSSM branch.
    - use pseudo.proto_override class directly as stage2 proto config.
    """
    pseudo_cfg = cfg.pseudo
    if not (bool(pseudo_cfg.enabled) and bool(pseudo_cfg.use_for_proto)):
        return cfg

    override_cls = pseudo_cfg.proto_override
    return type("CFGMixedPseudoProto", (cfg,), {"proto": override_cls})


def load_family_te_from_merged_perch_cache(
    merged_perch_npz: Path,
    *,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load family_max_te / family_mean_te from merged soundscapes (or aug) perch_cache.npz.
    """
    z_m = np.load(merged_perch_npz)
    fmax = z_m["family_max_te"].astype(np.float32)
    fmean = z_m["family_mean_te"].astype(np.float32)
    log_if_verbose(f"[family_te] {label}: merged perch npz ({Path(merged_perch_npz).name})")
    return fmax, fmean


def log_cfg() -> None:
    """Pretty-print all CFG fields (including nested inner classes) via log_if_verbose."""
    def _is_inner_class(obj: object) -> bool:
        return isinstance(obj, type) and not obj.__name__.startswith("_")

    def _public_attrs(cls: type) -> list[tuple[str, object]]:
        # Include inherited attributes so CFG(BaseCFG) and nested inherited classes print complete values.
        merged: dict[str, object] = {}
        for base in reversed(cls.__mro__):
            if base is object:
                continue
            for k, v in vars(base).items():
                if k.startswith("_"):
                    continue
                if isinstance(v, (staticmethod, classmethod)):
                    continue
                # Allow inner classes (which are callable) to pass through.
                if not isinstance(v, type) and callable(v):
                    continue
                merged[k] = v
        return list(merged.items())

    def _emit_class_lines(cls: type, *, indent: int, lines: list[str]) -> None:
        for name, val in _public_attrs(cls):
            prefix = " " * indent
            if _is_inner_class(val):
                lines.append(f"[CFG]{prefix}{name}:")
                _emit_class_lines(val, indent=indent + 2, lines=lines)
            else:
                lines.append(f"[CFG]{prefix}{name} = {val!r}")

    lines: list[str] = ["[CFG] ===== Configuration ====="]
    _emit_class_lines(CFG, indent=3, lines=lines)
    lines.append("[CFG] ==============================")
    for line in lines:
        log_if_verbose(line)


PERCH_BATCH_FILES = 16  # runtime-tunable; keep outside utility script.

def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducible OOF runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def capture_rng_state():
    return {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }

def restore_rng_state(st):
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch_cpu"])
    if st["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["torch_cuda"])

seed_everything(SEED)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Helper Functions for Stage 2

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-11T08:17:01.766817Z","iopub.execute_input":"2026-06-11T08:17:01.767257Z","iopub.status.idle":"2026-06-11T08:17:01.821432Z","shell.execute_reply.started":"2026-06-11T08:17:01.767223Z","shell.execute_reply":"2026-06-11T08:17:01.820294Z"}}


def _apply_family_baseline_fallback_logits(
    baseline_z: np.ndarray,
    family_mean_row: np.ndarray | None,
    *,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    class_to_family: list[int],
) -> np.ndarray:
    """
    Baseline-only fallback:
    - If class has training positives: keep baseline as-is.
    - Else if class has Perch mapping: keep Perch baseline as-is.
    - Else (no_train & no_perch): fallback to taxonomy family mean logits.
    """
    if family_mean_row is None:
        return baseline_z
    out = np.asarray(baseline_z, dtype=np.float32).copy()
    fam = np.asarray(family_mean_row, dtype=np.float32)
    present = np.asarray(train_class_present, dtype=bool).reshape(-1)
    mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    n_classes = int(out.shape[1])
    for c in range(min(n_classes, present.shape[0], mapped.shape[0], len(class_to_family))):
        if present[c] or mapped[c]:
            continue
        fam_i = int(class_to_family[c])
        if 0 <= fam_i < fam.shape[1]:
            out[:, c] = fam[:, fam_i]
    return out


def _apply_submit_group_reset(
    probs_3d: np.ndarray,
    *,
    group_keys: tuple[str, ...] | list[str],
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    neutral_prob: float = 0.5,
) -> tuple[np.ndarray, dict[str, int]]:
    """Submit path: neutralize selected A/B/C/D group columns to a fixed probability.

    Group definitions match ``build_train_perch_class_groups`` in ``bc2026_utils``.
    """
    groups = build_train_perch_class_groups(train_class_present, perch_class_mapped)
    valid_keys = ("A", "B", "C", "D")
    counts: dict[str, int] = {k: 0 for k in valid_keys}
    idx_parts: list[np.ndarray] = []
    seen_keys: set[str] = set()
    for raw_key in group_keys:
        key = str(raw_key).strip().upper()
        if key not in valid_keys or key in seen_keys:
            continue
        seen_keys.add(key)
        idx = np.asarray(groups[key], dtype=np.int32).reshape(-1)
        counts[key] = int(idx.size)
        if idx.size > 0:
            idx_parts.append(idx)
    if not idx_parts:
        return np.asarray(probs_3d, dtype=np.float32, copy=False), counts
    col_idx = np.concatenate(idx_parts).astype(np.int32, copy=False)
    out = np.asarray(probs_3d, dtype=np.float32).copy()
    out[:, :, col_idx] = float(neutral_prob)
    return out, counts


def _build_two_stage_class_weights(
    *,
    cfg: CFG,
    primary_labels: list[str],
    oof_probs_3d: np.ndarray,
    labels_3d: np.ndarray,
    masks_3d: np.ndarray,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
    diag_style: str = "stage1",
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build class-level pseudo weights from OOF probs using A/B/C/D proxy + AUC recipe.

    Same math for any OOF tensor; ``diag_style`` only selects exported column names
    (``stage1`` vs ``stage2``) for merged CSV diagnostics.
    """
    n_classes = int(len(primary_labels))
    auc_vec = compute_class_auc_vector(y_true_3d=labels_3d, y_prob_3d=oof_probs_3d, masks_3d=masks_3d)
    p = np.asarray(oof_probs_3d, dtype=np.float32).reshape(-1, n_classes)
    m = np.asarray(masks_3d, dtype=np.float32).reshape(-1) > 0.5
    if np.any(m):
        mean_prob = p[m].mean(axis=0).astype(np.float32)
    else:
        mean_prob = np.zeros((n_classes,), dtype=np.float32)
    # Robust normalize proxy to [0, 1].
    q_lo, q_hi = np.quantile(mean_prob, [0.05, 0.95]).tolist()
    denom = max(float(q_hi - q_lo), 1e-6)
    proxy01 = np.clip((mean_prob - float(q_lo)) / denom, 0.0, 1.0).astype(np.float32)
    proxy01 = np.power(proxy01, float(max(cfg.pseudo.ab_proxy_power, 0.0))).astype(np.float32)

    present = np.asarray(train_class_present, dtype=bool).reshape(-1)
    mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    grp_code = present.astype(np.int8) * 2 + mapped.astype(np.int8)  # A=0, B=1, C=2, D=3
    grp_name = np.array(["A", "B", "C", "D"], dtype=object)
    group = grp_name[grp_code]

    # Normalize AUC from [0.5, 1.0] to [0, 1], fallback to proxy when AUC is NaN.
    auc01 = np.clip((auc_vec - 0.5) / 0.5, 0.0, 1.0).astype(np.float32)
    cd_blend = float(np.clip(cfg.pseudo.cd_auc_blend, 0.0, 1.0))
    score = np.zeros((n_classes,), dtype=np.float32)
    for c in range(n_classes):
        g = group[c]
        if g in ("C", "D"):
            a = auc01[c] if np.isfinite(auc01[c]) else proxy01[c]
            score[c] = cd_blend * float(a) + (1.0 - cd_blend) * float(proxy01[c])
        else: # A or B
            score[c] = float(proxy01[c]) * float(max(cfg.pseudo.b_boost, 0.0))

    score = np.clip(score, 0.0, 1.0).astype(np.float32)

    w_min = float(cfg.pseudo.weight_min)
    w_max = float(cfg.pseudo.weight_max)
    class_w = (w_min + (w_max - w_min) * score).astype(np.float32)
    class_w = np.clip(class_w, w_min, w_max).astype(np.float32)

    _style = str(diag_style).strip().lower()
    if _style == "stage2":
        metric_keys = {
            "auc": "stage2_auc",
            "mean_prob": "mean_prob2",
            "proxy": "proxy02",
            "score": "score02",
            "class_weight": "class_weight2",
        }
    else:
        metric_keys = {
            "auc": "stage1_auc",
            "mean_prob": "mean_prob",
            "proxy": "proxy01",
            "score": "score01",
            "class_weight": "class_weight",
        }
    diag_df = pd.DataFrame(
        {
            "class_idx": np.arange(n_classes, dtype=np.int32),
            "primary_label": pd.Series(primary_labels, dtype=object),
            "group": pd.Series(group, dtype=object),
            metric_keys["auc"]: auc_vec.astype(np.float32),
            metric_keys["mean_prob"]: mean_prob.astype(np.float32),
            metric_keys["proxy"]: proxy01.astype(np.float32),
            metric_keys["score"]: score.astype(np.float32),
            metric_keys["class_weight"]: class_w.astype(np.float32),
        }
    )
    return class_w, diag_df


def _build_group_alpha_vector(
    *,
    cfg: CFG,
    n_classes: int,
    primary_labels: list[str],
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
) -> np.ndarray:
    """Build per-class stage2 alpha from A/B/C/D group dict with optional ``class_alpha`` overrides."""
    present = np.asarray(train_class_present, dtype=bool).reshape(-1)
    mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    grp_code = present.astype(np.int8) * 2 + mapped.astype(np.int8)
    grp_name = np.array(["A", "B", "C", "D"], dtype=object)
    names = grp_name[grp_code]
    alpha_cfg = dict(cfg.pseudo.group_alpha)
    default_alpha = float(np.clip(alpha_cfg.get("D", 0.5), 0.0, 1.0))
    out = np.full((n_classes,), default_alpha, dtype=np.float32)
    for g in ("A", "B", "C", "D"):
        g_alpha = float(np.clip(alpha_cfg.get(g, default_alpha), 0.0, 1.0))
        out[names == g] = g_alpha
    if cfg.pseudo.class_alpha:
        for i, lab in enumerate(primary_labels):
            lab_s = str(lab).strip()
            if lab_s in cfg.pseudo.class_alpha:
                out[i] = float(np.clip(float(cfg.pseudo.class_alpha[lab_s]), 0.0, 1.0))
    return out


def _two_stage_logit_rms_sigma_per_class(z: np.ndarray, *, eps: float) -> np.ndarray:
    """Population std along rows per class for logit RMS/std alignment."""

    zz = np.asarray(z, dtype=np.float64)
    if zz.ndim != 2:
        raise ValueError(f"expected logit tensor 2D (n_samples, n_classes); got {zz.shape}")
    s = zz.std(axis=0, ddof=0).astype(np.float32)
    return np.maximum(s, float(eps))


def _two_stage_apply_logit_rms_post_rescale(
    blend_normalized: np.ndarray,
    *,
    sigma_stage1: np.ndarray,
    sigma_stage2: np.ndarray,
    rescale_ref: str,
) -> np.ndarray:
    """Multiply sigma-normalized fused logits back to interpretable scale (per CFG)."""

    r = str(rescale_ref).strip().lower()
    s1 = np.asarray(sigma_stage1, dtype=np.float32).reshape(1, -1)
    s2 = np.asarray(sigma_stage2, dtype=np.float32).reshape(1, -1)
    if r == "geom":
        sigma_ref = np.sqrt(np.clip(s1 * s2, 1e-30, None)).astype(np.float32)
    elif r == "mean":
        sigma_ref = (0.5 * (s1 + s2)).astype(np.float32)
    elif r == "stage1":
        sigma_ref = s1.astype(np.float32)
    elif r == "stage2":
        sigma_ref = s2.astype(np.float32)
    elif r == "none":
        return np.asarray(blend_normalized, dtype=np.float32)
    else:
        raise ValueError(f"unsupported two_stage_logit_rms_rescale_ref={rescale_ref!r}")
    return (np.asarray(blend_normalized, dtype=np.float32) * sigma_ref).astype(np.float32)


def _proto_pseudo_two_stage_blend_rows_to_sigmoid_probs(
    *,
    cfg: type[BaseCFG],
    blend_a: np.ndarray,
    blend_b: np.ndarray,
    stage1_aligned_for_initial_prob_core: np.ndarray,
    two_stage_space: str,
    logit_rms_active: bool,
    sigma_logit_rms_s1: np.ndarray | None,
    sigma_logit_rms_s2: np.ndarray | None,
    pseudo_stage2_class_weights: np.ndarray | None,
    stage2_group_alpha_base: np.ndarray | None,
    stage1_class_weights: np.ndarray | None,
    stage2_alpha_by_class: np.ndarray,
    class_has_ss_train_label: np.ndarray,
    perch_class_mapped: np.ndarray,
    compute_ratio_group_logs: bool,
    log_if_verbose_fn: Callable[[str], None],
) -> tuple[np.ndarray, np.ndarray, str, np.ndarray]:
    """Blend aligned stage1/stage2 rows into Proto probabilities (pseudo two-stage helper)."""

    pseudo_ensemble_mode = str(cfg.pseudo.pseudo_ensemble_mode).strip().lower()
    if two_stage_space == "prob":
        blend_core = np.clip(stage1_aligned_for_initial_prob_core, 1e-7, 1.0 - 1e-7).astype(np.float32)
    else:
        blend_core = blend_a.astype(np.float32, copy=False)
    if pseudo_ensemble_mode == "ratio":
        ratio_power = float(max(cfg.pseudo.pseudo_ensemble_ratio_power, 0.0))
        if pseudo_stage2_class_weights is None or stage2_group_alpha_base is None:
            log_if_verbose_fn(
                "[pseudo two-stage] ratio blend requested but required weights/alpha are missing; fallback to alpha mode"
            )
            pseudo_ensemble_mode = "alpha"
        else:
            stage1_w = np.asarray(stage1_class_weights, dtype=np.float32).reshape(1, -1)
            stage2_w = np.asarray(pseudo_stage2_class_weights, dtype=np.float32).reshape(1, -1)
            alpha_den = np.asarray(stage2_group_alpha_base, dtype=np.float32).reshape(1, -1)
            den = (alpha_den * stage2_w).astype(np.float32)
            stage2_share = np.zeros_like(den, dtype=np.float32)
            valid_den = den > 0.0
            if np.any(valid_den):
                ratio_raw = np.zeros_like(den, dtype=np.float32)
                ratio_raw[valid_den] = stage1_w[valid_den] / den[valid_den]
                ratio_raw = np.maximum(ratio_raw, 1e-8).astype(np.float32)
                r = np.power(ratio_raw, ratio_power).astype(np.float32)
                stage2_share[valid_den] = (1.0 / (1.0 + r[valid_den])).astype(np.float32)
            stage2_share = np.clip(stage2_share, 0.0, 1.0).astype(np.float32)
            stage2_share_by_class = stage2_share.reshape(-1).astype(np.float32, copy=True)
            blend_core = (1.0 - stage2_share) * blend_a + stage2_share * blend_b
            if two_stage_space == "prob":
                blend_core = np.clip(blend_core, 1e-7, 1.0 - 1e-7).astype(np.float32)
            else:
                blend_core = np.clip(blend_core.astype(np.float32), -50.0, 50.0)
            log_if_verbose_fn(
                f"[pseudo two-stage] blended proto OOF by ratio mode ({two_stage_space}) "
                f"(ratio_power={ratio_power:.3f}, stage2_share_mean={float(np.mean(stage2_share)):.4f})"
            )
            if compute_ratio_group_logs:
                present_g = np.asarray(class_has_ss_train_label, dtype=bool).reshape(-1)
                mapped_g = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
                grp_code_g = present_g.astype(np.int8) * 2 + mapped_g.astype(np.int8)  # A=0,B=1,C=2,D=3
                grp_name_g = np.array(["A", "B", "C", "D"], dtype=object)
                share_g = stage2_share.reshape(-1)
                grp_parts: list[str] = []
                for gi, gn in enumerate(grp_name_g):
                    sel = grp_code_g == gi
                    if not np.any(sel):
                        grp_parts.append(f"{gn}[n=0]")
                        continue
                    s_g = share_g[sel]
                    grp_parts.append(
                        f"{gn}[n={int(np.sum(sel))}]"
                        f"(min={float(np.min(s_g)):.4f},max={float(np.max(s_g)):.4f},mean={float(np.mean(s_g)):.4f})"
                    )
                log_if_verbose_fn("[pseudo two-stage] ratio mode stage2_share by group: " + " ".join(grp_parts))
    if pseudo_ensemble_mode != "ratio":
        alpha2 = np.asarray(stage2_alpha_by_class, dtype=np.float32).reshape(1, -1)
        stage2_share_by_class = np.asarray(stage2_alpha_by_class, dtype=np.float32).reshape(-1).astype(np.float32, copy=True)
        blend_core = (1.0 - alpha2) * blend_a + alpha2 * blend_b
        if two_stage_space == "prob":
            blend_core = np.clip(blend_core, 1e-7, 1.0 - 1e-7).astype(np.float32)
        else:
            blend_core = np.clip(blend_core.astype(np.float32), -50.0, 50.0)
        log_if_verbose_fn(
            f"[pseudo two-stage] blended proto OOF by group alpha ({two_stage_space}) "
            f"(stage2_share_mean={float(np.mean(stage2_alpha_by_class)):.4f})"
        )
    if logit_rms_active and sigma_logit_rms_s1 is not None and sigma_logit_rms_s2 is not None:
        blend_core = _two_stage_apply_logit_rms_post_rescale(
            blend_core,
            sigma_stage1=sigma_logit_rms_s1,
            sigma_stage2=sigma_logit_rms_s2,
            rescale_ref=str(cfg.pseudo.two_stage_logit_rms_rescale_ref),
        )
        blend_core = np.clip(np.asarray(blend_core, dtype=np.float32), -50.0, 50.0)
    if two_stage_space == "prob":
        proto_ss = blend_core.astype(np.float32, copy=False)
    else:
        proto_ss = (1.0 / (1.0 + np.exp(-np.clip(blend_core, -50.0, 50.0)))).astype(np.float32)
    return proto_ss, stage2_share_by_class, pseudo_ensemble_mode, blend_core


def _restore_rank_probs_to_stage1_proto_scale(
    probs_3d: np.ndarray,
    *,
    sigma_stage1: np.ndarray | None,
    rank_eps: float,
    log_fn: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Map dry-run pseudo-label ranks back to the stage-1 ProtoSSM probability scale."""

    p = np.asarray(probs_3d, dtype=np.float32)
    if p.ndim != 3:
        raise ValueError(f"expected probability tensor 3D (n_files, n_windows, n_classes); got {p.shape}")
    n_files, n_windows, n_classes = p.shape
    sig = None if sigma_stage1 is None else np.asarray(sigma_stage1, dtype=np.float32).reshape(-1)
    if sig is None:
        if log_fn is not None:
            log_fn(
                "[pseudo nolabels] stage1 sigma cache is missing; keep raw no-label probabilities "
                "instead of rank-to-stage1 Proto scale."
            )
        return np.clip(p, 0.0, 1.0).astype(np.float32)
    if int(sig.size) != int(n_classes):
        if log_fn is not None:
            log_fn(
                f"[pseudo nolabels] stage1 sigma length mismatch "
                f"(sigma={sig.size}, n_classes={n_classes}); keep raw no-label probabilities."
            )
        return np.clip(p, 0.0, 1.0).astype(np.float32)

    eps_v = float(np.clip(float(rank_eps), 1e-7, 0.49))
    flat = np.clip(p.reshape(-1, n_classes), eps_v, 1.0 - eps_v).astype(np.float32)
    rank_flat = pd.DataFrame(flat).rank(axis=0, method="average", pct=True).to_numpy(dtype=np.float32)
    rank_flat = np.clip(rank_flat, eps_v, 1.0 - eps_v).astype(np.float32)
    rank_logits = (np.log(rank_flat) - np.log(1.0 - rank_flat)).astype(np.float32)
    scaled_logits = _two_stage_apply_logit_rms_post_rescale(
        rank_logits,
        sigma_stage1=sig,
        sigma_stage2=sig,
        rescale_ref="stage1",
    )
    out = (1.0 / (1.0 + np.exp(-np.clip(scaled_logits, -50.0, 50.0)))).astype(np.float32)
    if log_fn is not None:
        log_fn(
            "[pseudo nolabels] converted no-label predictions to rank space and restored "
            "stage1 ProtoSSM probability scale."
        )
    return np.clip(out.reshape(n_files, n_windows, n_classes), 1e-7, 1.0 - 1e-7).astype(np.float32)


def _stack_sed_weight_upper_bound() -> float:
    """Return config-level upper bound of SED fusion mass to gate ONNX/session loading."""

    return stack_sed_fusion_mass_upper_bound(CFG)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # OOF training and inference

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-11T08:17:01.823104Z","iopub.execute_input":"2026-06-11T08:17:01.823966Z","iopub.status.idle":"2026-06-11T08:17:01.913505Z","shell.execute_reply.started":"2026-06-11T08:17:01.823916Z","shell.execute_reply":"2026-06-11T08:17:01.912316Z"}}
# [obsolete] Removed CAB C/D AUC-ratio scaling branch; retained as note for historical experiment tracking.


def _perch_class_mapped_mask(perch_mapping: dict) -> np.ndarray:
    """True where competition class index maps to Perch labels.csv (non-sentinel bc_index)."""
    no_label_index = int(perch_mapping["no_label_index"])
    bc_indices = np.asarray(perch_mapping["bc_indices"], dtype=np.int32)
    return (bc_indices != no_label_index).astype(bool)


def run_flat_probes_oof(
    X,
    y,
    folds,
    is_trainable,
    all_masks,
    n_ss_rows,
    n_classes,
    perch_logits_aligned,
    family_mean_aligned: np.ndarray | None = None,
    perch_class_mapped: np.ndarray | None = None,
    class_to_family: list[int] | None = None,
    n_families: int = 5,
    *,
    pseudo_flat_mask: np.ndarray | None = None,
    class_group_ss_base: np.ndarray | None = None,
):
    """OOF CV for the CatBoost CAB probe branch.

    PCA fits on supervised soundscape rows only (not focus rows). CAB may optionally add
    soundscape rows with annotation mask inactive as Perch-distill-only rows when CFG enables teacher targets +
    ``train_teacher_only_on_mask_off_soundscape``. Pseudo probe rows reuse the same CAB sample-weight multiplier as
    mask-off teacher rows (``mask_off_teacher_sample_weight_mult``), not per-row pseudo-mask weights. All splits still
    predict every validation fold index for OOF alignment.
    """
    n_splits = CFG.oof_n_splits
    run_cab = CFG.cab.enabled

    if not run_cab:
        return {}

    # Initialize with Perch baseline (derived from X input columns if available, or just neutral 0.5)
    # Ideally use the raw perch prob as the base filler
    # In prepare_flat_data_with_focus, perch is passed in as part of X at indices after embedding.
    # But to be safe and compatible with the reshape, let's assume we want a neutral or perch-based start.
    # Let's pass the baseline in or derive it.
    use_perch_logits = probe_use_perch_logits_effective(CFG)
    use_fallback_perch = CFG.cab.fallback_perch_logits
    use_fallback_family = CFG.cab.fallback_perch_family_te
    use_fam_te = bool(CFG.cab.use_perch_family_te)
    n_fam_cols = int(n_families) if use_fam_te else 0
    # Layout matches prepare_train_flat_data: [emb][perch?][family_te?][meta 5][geo_dist?].
    d_input = X.shape[1] - flat_probe_non_emb_dims(
        CFG,
        n_classes,
        use_perch_logits,
        perch_class_mapped,
        n_families,
    )
    if d_input < 0:
        d_input = 0
    log_if_verbose(f"[probe feat] train_raw_X={X.shape}, emb_input_dim={d_input}, n_classes={n_classes}")

    n_tot_flat = int(X.shape[0])
    if pseudo_flat_mask is None:
        pseudo_flat_mask_arr = np.zeros(n_tot_flat, dtype=bool)
    else:
        pseudo_flat_mask_arr = np.asarray(pseudo_flat_mask, dtype=bool).reshape(-1)
        if int(pseudo_flat_mask_arr.shape[0]) != n_tot_flat:
            raise ValueError(f"pseudo_flat_mask length mismatch vs X: {pseudo_flat_mask_arr.shape[0]} vs {n_tot_flat}")

    cab_pseudo_probe_tail = (
        bool(run_cab)
        and bool(CFG.pseudo.enabled)
        and bool(CFG.pseudo.use_for_cab)
        and bool(np.any(pseudo_flat_mask_arr))
    )
    use_cab_soft_targets = bool(run_cab) and (
        bool(CFG.cab.use_perch_teacher_targets) or cab_pseudo_probe_tail
    )
    if bool(CFG.cab.use_perch_teacher_targets) and bool(CFG.cab.use_perch_logits):
        log_if_verbose(
            "[cab] use_perch_teacher_targets=True: forcing CAB feature path to ignore Perch-logit columns "
            "(effective use_perch_logits=False)."
        )
    if use_cab_soft_targets:
        y_cab_fit = build_perch_teacher_cab_targets(
            perch_logits_aligned,
            y,
            all_masks,
            n_classes=int(n_classes),
            cfg=CFG,
            perch_class_mapped=perch_class_mapped,
            pseudo_row_mask=pseudo_flat_mask_arr if cab_pseudo_probe_tail else None,
        )
    else:
        y_cab_fit = np.asarray(y, dtype=np.float32)

    # Baseline for classes/windows not modeled by probe heads.
    baseline_z = (
        np.asarray(perch_logits_aligned, dtype=np.float32).copy()
        if use_fallback_perch
        else np.zeros((X.shape[0], n_classes), dtype=np.float32)
    )
    perch_has_signal = (np.abs(np.asarray(perch_logits_aligned, dtype=np.float32)).max(axis=0) > 1e-12).astype(bool)
    if class_group_ss_base is None:
        raise ValueError(
            "run_flat_probes_oof requires class_group_ss_base "
            "(freeze_class_group_from_ss_base on 66 train_soundscapes labels/masks)."
        )
    class_group_g = np.asarray(class_group_ss_base).reshape(-1)
    present_g = class_group_has_ss_train_label(class_group_g)
    if present_g.shape[0] != n_classes:
        raise ValueError(
            f"train_class_present length {present_g.shape[0]} != n_classes {n_classes}"
        )
    if (
        use_fallback_family
        and family_mean_aligned is not None
        and perch_class_mapped is not None
        and class_to_family is not None
    ):
        baseline_z = _apply_family_baseline_fallback_logits(
            baseline_z,
            family_mean_aligned,
            train_class_present=present_g,
            perch_class_mapped=perch_class_mapped,
            class_to_family=class_to_family,
        )
    baseline_probs = 1.0 / (1.0 + np.exp(-np.clip(baseline_z, -50.0, 50.0)))
    def _apply_fold_level_baseline_fallback(mode: str, val_idx: np.ndarray, y_tr_local: np.ndarray) -> None:
        """Optional OOF-only fold-local fallback, strictly aligned to unavailable OOF slots."""
        if not bool(CFG.cab.fallback_within_fold):
            return
        if perch_class_mapped is None:
            return
        mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
        signal = np.asarray(perch_has_signal, dtype=bool).reshape(-1)
        if mapped.shape[0] != n_classes:
            return
        fam_val = np.asarray(family_mean_aligned[val_idx], dtype=np.float32) if family_mean_aligned is not None else None
        max_cls = n_classes if class_to_family is None else min(n_classes, len(class_to_family))
        for c in range(max_cls):
            unavailable_mask = ~out[mode]["oof_available"][val_idx, c]
            if not bool(np.any(unavailable_mask)):
                continue
            # Priority for unavailable slots:
            # mapped+signal classes keep Perch/neutral baseline (already initialized), no overwrite needed.
            # mapped-but-no-signal is treated as no effective Perch and can fallback to family.
            if bool(mapped[c]) and bool(signal[c]):
                continue
            # unmapped + fallback_perch_family_te -> overwrite unavailable rows with family baseline.
            if (
                use_fallback_family
                and fam_val is not None
                and class_to_family is not None
            ):
                fam_i = int(class_to_family[c])
                if 0 <= fam_i < fam_val.shape[1]:
                    z = fam_val[:, fam_i].astype(np.float32, copy=False)
                    p = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
                    oof_col = out[mode]["oof_probs"][val_idx, c]
                    oof_col[unavailable_mask] = p[unavailable_mask]
                    out[mode]["oof_probs"][val_idx, c] = oof_col
    out = {}
    cab_model_dir = OUTPUT_DIR / "catboost"
    cab_preloaded = False
    cab_train_total_sec = 0.0
    if run_cab:
        out["cab"] = {
            "models": [],
            "oof_probs": baseline_probs.copy(),
            "oof_available": np.zeros((X.shape[0], n_classes), dtype=bool),
            "fold_aucs": [],
        }
        from catboost import CatBoostClassifier
        cb_params = CFG.cab.params
        log_if_verbose(f"[cab] use_meta={CFG.cab.use_meta}")
        if (
            CFG.cab.drop_unmapped_perch_logits
            and use_perch_logits
            and perch_class_mapped is not None
        ):
            mc = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
            if mc.shape[0] == n_classes:
                n_um = int((~mc).sum())
                if n_um > 0:
                    log_if_verbose(
                        f"[cab] cab_drop_unmapped_perch_logits: omit {n_um} zero Perch logit cols from CAB joint features"
                    )
        if CFG.cab.load_model:
            load_dirs = [OUTPUT_DIR / "catboost", DATA_CACHE_DIR / "catboost"]
            for load_dir in load_dirs:
                cbm_paths = [load_dir / f"cab_fold{i}.cbm" for i in range(n_splits)]
                meta_paths = [load_dir / f"cab_fold{i}_meta.joblib" for i in range(n_splits)]
                if not (all(fp.exists() for fp in cbm_paths) and all(fp.exists() for fp in meta_paths)):
                    continue
                try:
                    loaded_models: list[tuple] = []
                    for fold_i in range(n_splits):
                        meta_obj = joblib.load(load_dir / f"cab_fold{fold_i}_meta.joblib")
                        clf_loaded = CatBoostClassifier()
                        clf_loaded.load_model(str(load_dir / f"cab_fold{fold_i}.cbm"), format="cbm")
                        loaded_models.append(
                            (
                                meta_obj["sc_emb"],
                                meta_obj["pca"],
                                clf_loaded,
                                np.asarray(meta_obj["active_cols"], dtype=np.int32),
                            )
                        )
                    out["cab"]["models"] = loaded_models
                    cab_preloaded = True
                    log_if_verbose(f"[cab] loaded {len(loaded_models)} fold models from: {load_dir}")
                    break
                except Exception as exc:
                    log_if_verbose(f"[cab] load failed from {load_dir}: {exc}")
            if not cab_preloaded:
                log_if_verbose("[cab] CFG.cab.load_model=True but no valid fold models found; fallback to training")
    from sklearn.decomposition import PCA
    import warnings, time
    pca_dim = CFG.cab.pca_dim

    def _build_cab_focus_ss_mixup_aug(
        X_in: np.ndarray,
        y_in: np.ndarray,
        sample_weight_in: np.ndarray,
        row_idx_in: np.ndarray,
        *,
        n_ss_rows_local: int,
        alpha: float,
        ratio: float,
        focus_min_lambda: float,
        mixup_mode: str,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Cross-domain mixup for CAB: focus rows mixed with soundscape rows only."""
        X_np = np.asarray(X_in, dtype=np.float32)
        y_np = np.asarray(y_in, dtype=np.float32)
        sw_np = np.asarray(sample_weight_in, dtype=np.float32).reshape(-1)
        ridx = np.asarray(row_idx_in, dtype=np.int64).reshape(-1)
        if X_np.shape[0] == 0:
            return X_np, y_np, sw_np, 0
        if y_np.shape[0] != X_np.shape[0] or sw_np.shape[0] != X_np.shape[0] or ridx.shape[0] != X_np.shape[0]:
            raise ValueError("CAB mixup inputs must have identical row counts.")

        safe_ratio = max(float(ratio), 0.0)
        if safe_ratio <= 0.0:
            return X_np, y_np, sw_np, 0

        focus_idx = np.where(ridx >= int(n_ss_rows_local))[0]
        ss_idx = np.where(ridx < int(n_ss_rows_local))[0]
        if focus_idx.size == 0 or ss_idx.size == 0:
            return X_np, y_np, sw_np, 0

        n_mix = int(np.ceil(float(focus_idx.size) * safe_ratio))
        n_mix = min(n_mix, int(focus_idx.size))
        if n_mix <= 0:
            return X_np, y_np, sw_np, 0

        rng = np.random.default_rng(seed)
        src_focus = rng.choice(focus_idx, size=n_mix, replace=False)
        src_ss = rng.choice(ss_idx, size=n_mix, replace=True)

        beta_alpha = max(float(alpha), 1e-3)
        lam = rng.beta(beta_alpha, beta_alpha, size=n_mix).astype(np.float32).reshape(-1, 1)
        lam = np.maximum(lam, 1.0 - lam)
        lam_floor = float(np.clip(focus_min_lambda, 0.5, 1.0))
        lam = np.clip(np.maximum(lam, lam_floor), 0.0, 1.0)

        X_mix = (lam * X_np[src_focus] + (1.0 - lam) * X_np[src_ss]).astype(np.float32)
        y_mix = (lam * y_np[src_focus] + (1.0 - lam) * y_np[src_ss]).astype(np.float32)
        sw_mix = (
            lam.reshape(-1) * sw_np[src_focus] + (1.0 - lam.reshape(-1)) * sw_np[src_ss]
        ).astype(np.float32)
        mode = str(mixup_mode).strip().lower()
        if mode == "augment":
            return (
                np.concatenate([X_np, X_mix], axis=0).astype(np.float32),
                np.concatenate([y_np, y_mix], axis=0).astype(np.float32),
                np.concatenate([sw_np, sw_mix], axis=0).astype(np.float32),
                int(n_mix),
            )
        if mode != "inplace":
            raise ValueError(f"Unsupported CFG.cab.mixup_focus_ss_mode={mixup_mode!r}; expected inplace|augment")
        X_out = X_np.copy()
        y_out = y_np.copy()
        sw_out = sw_np.copy()
        X_out[src_focus] = X_mix
        y_out[src_focus] = y_mix
        sw_out[src_focus] = sw_mix
        return X_out.astype(np.float32), y_out.astype(np.float32), sw_out.astype(np.float32), int(n_mix)

    def _print_fold_auc(mode, fold, best_iter, val_idx, y_va):
        log_probe_fold_auc(
            compute_diagnostic_auc=COMPUTE_DIAGNOSTIC_AUC,
            mode=mode,
            fold=fold,
            n_splits=n_splits,
            best_iter=best_iter,
            val_idx=val_idx,
            y_va=y_va,
            all_masks=all_masks,
            oof_probs=out[mode]["oof_probs"],
            fold_aucs=out[mode]["fold_aucs"],
            log_fn=log_if_verbose,
        )

    def _predict_cab_with_artifact(x_all: np.ndarray, sc_emb, pca, clf) -> np.ndarray:
        """Build CAB feature frame with stored preprocessors and predict probabilities."""
        d_pca = int(pca.n_components_)
        x_emb_s = sc_emb.transform(np.nan_to_num(x_all[:, :d_input], nan=0.0)).astype(np.float32)
        x_pca_emb = pca.transform(x_emb_s).astype(np.float32)
        x_full_pca = np.concatenate([x_pca_emb, x_all[:, d_input:].astype(np.float32)], axis=1)
        x_feat_cab = prepare_probe_features(
            x_full_pca,
            d_pca=d_pca,
            n_classes=n_classes,
            cfg=CFG,
            perch_class_mapped=perch_class_mapped,
            n_families=n_families,
        )
        x_feat_cab_pd = pd.DataFrame(np.nan_to_num(x_feat_cab, nan=0.0)).fillna(0)
        cab_use_meta_inf = CFG.cab.use_meta
        n_cab_pl_inf = (
            x_feat_cab.shape[1]
            - d_pca
            - n_fam_cols
            - (5 if cab_use_meta_inf else 0)
            - (1 if CFG.cab.use_geo_distance_feature else 0)
        )
        n_cab_pl_inf = max(0, int(n_cab_pl_inf))
        meta_start = d_pca + n_cab_pl_inf + n_fam_cols
        cat_indices_inf = [meta_start + 0, meta_start + 1, meta_start + 2] if cab_use_meta_inf else []
        for idx in cat_indices_inf:
            x_feat_cab_pd[idx] = x_feat_cab_pd[idx].round().astype(np.int32)
        probs = clf.predict(x_feat_cab_pd, prediction_type="Probability")
        if probs.ndim == 1:
            probs = probs.reshape(-1, 1)
        return np.asarray(probs, dtype=np.float32).clip(1e-7, 1 - 1e-7)

    if cab_preloaded and "cab" in out and out["cab"]["models"]:
        log_if_verbose(
            "[cab] preloaded models enabled: build OOF by fold-local val prediction (no full-data averaging)"
        )

    n_flat_rows = int(X.shape[0])
    probe_row_ix = np.arange(n_flat_rows, dtype=np.int64)
    eligible_mask_off_distill_rows = (
        (probe_row_ix < int(n_ss_rows))
        & (np.asarray(all_masks, dtype=np.float32).reshape(-1) <= 0.5)
    )
    cab_include_mask_off_distill = (
        bool(CFG.cab.use_perch_teacher_targets)
        and bool(CFG.cab.train_teacher_only_on_mask_off_soundscape)
    )
    if cab_include_mask_off_distill:
        log_if_verbose(
            "[cab] Perch-distill-only rows (mask<=0 on soundscapes) enabled for CAB fits; PCA stays supervised-only "
            f"eligible_rows={int(np.sum(eligible_mask_off_distill_rows))}/{n_flat_rows}"
        )

    for fold in range(n_splits):
        train_supervised = (folds != fold) & (is_trainable)
        # CAB fold training: supervised rows, optional mask-off Perch-only soundscape rows, and pseudo probe tail rows.
        cab_train_fold = (
            train_supervised
            | (cab_include_mask_off_distill & ((folds != fold) & eligible_mask_off_distill_rows))
            | ((folds != fold) & pseudo_flat_mask_arr)
        )
        val_idx = np.where(folds == fold)[0]

        X_tr, y_tr = X[train_supervised], y[train_supervised]
        cab_idx = np.flatnonzero(cab_train_fold)
        X_va, y_va = X[val_idx], y[val_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # PCA doesn't accept NaNs (from focus meta). Replace with neutral float.
            X_tr_cl = np.nan_to_num(X_tr, nan=0.0).astype(np.float32)
            X_va_cl = np.nan_to_num(X_va, nan=0.0).astype(np.float32)

            from sklearn.preprocessing import RobustScaler
            # Layout derives from prepare_flat_data_with_focus to preserve train/infer alignment.
            nc = n_classes

            # Isolate EMBEDDINGS for PCA
            X_tr_emb = X_tr_cl[:, :d_input]
            X_va_emb = X_va_cl[:, :d_input]

            # Step 1: Scale embeddings before PCA (Cast to float32 for efficiency)
            sc_emb = RobustScaler()
            X_tr_emb_s = sc_emb.fit_transform(X_tr_emb).astype(np.float32)
            X_va_emb_s = sc_emb.transform(X_va_emb).astype(np.float32)

            # Fit/Transform PCA ONLY on the scaled embeddings
            pca = PCA(n_components=pca_dim, whiten=True, random_state=42)
            X_tr_pca_emb = pca.fit_transform(X_tr_emb_s).astype(np.float32)
            X_va_pca_emb = pca.transform(X_va_emb_s).astype(np.float32)
            pca_var_ratio = float(np.asarray(pca.explained_variance_ratio_, dtype=np.float64).sum())

            # Re-concatenate: [PCA_emb (64), Logits (234), Meta (5)]
            X_tr_full = np.concatenate([X_tr_pca_emb, X_tr_cl[:, d_input:]], axis=1)
            X_va_full = np.concatenate([X_va_pca_emb, X_va_cl[:, d_input:]], axis=1)
            if run_cab and cab_preloaded:
                model_item = out["cab"]["models"][fold]
                sc_emb_m, pca_m, clf_m, cols_m = model_item
                val_probs = _predict_cab_with_artifact(X_va_cl, sc_emb_m, pca_m, clf_m)
                out["cab"]["oof_probs"][val_idx[:, None], cols_m] = val_probs
                out["cab"]["oof_available"][val_idx[:, None], cols_m] = True
                _apply_fold_level_baseline_fallback("cab", val_idx, y_tr)
                _print_fold_auc("cab", fold, -1, val_idx, y_va)
            if run_cab and not cab_preloaded:
                # Metadata categorical columns: first three meta features (site/hour/year) when cab_use_meta.
                cab_use_meta = CFG.cab.use_meta
                # Filter columns with NO variance (all-0 or all-1) to ensure joint training stability
                col_sums = y_tr.sum(axis=0)
                active_cols = np.where((col_sums > 0) & (col_sums < len(y_tr)))[0]
                X_tr_raw_cab = np.nan_to_num(X[cab_idx], nan=0.0).astype(np.float32)
                X_tr_emb_cab_s = sc_emb.transform(X_tr_raw_cab[:, :d_input]).astype(np.float32)
                X_tr_pca_cab = pca.transform(X_tr_emb_cab_s).astype(np.float32)
                X_tr_full_cab = np.concatenate([X_tr_pca_cab, X_tr_raw_cab[:, d_input:]], axis=1)

                X_tr_cab = prepare_probe_features(
                    X_tr_full_cab,
                    d_pca=pca_dim,
                    n_classes=nc,
                    cfg=CFG,
                    perch_class_mapped=perch_class_mapped,
                    n_families=n_families,
                )
                X_va_cab = prepare_probe_features(
                    X_va_full,
                    d_pca=pca_dim,
                    n_classes=nc,
                    cfg=CFG,
                    perch_class_mapped=perch_class_mapped,
                    n_families=n_families,
                )

                X_va_cab_pd = pd.DataFrame(X_va_cab).fillna(0)
                n_cab_pl_fold = (
                    X_tr_cab.shape[1]
                    - pca_dim
                    - n_fam_cols
                    - (5 if cab_use_meta else 0)
                    - (1 if CFG.cab.use_geo_distance_feature else 0)
                )
                n_cab_pl_fold = max(0, int(n_cab_pl_fold))
                meta_start = pca_dim + n_cab_pl_fold + n_fam_cols
                cat_indices = (
                    [meta_start + 0, meta_start + 1, meta_start + 2] if cab_use_meta else []
                )
                if fold == 0:
                    log_if_verbose(f"[probe feat] train_emb_before_pca={X_tr_emb.shape}")
                    log_if_verbose(f"[probe feat] train_emb_after_pca={X_tr_pca_emb.shape}")
                    log_if_verbose(f"[probe feat] pca_explained_variance_ratio_sum={pca_var_ratio:.6f}")
                    log_if_verbose(f"[probe feat] train_full_after_pca_concat={X_tr_full.shape}")
                    log_if_verbose(
                        f"[probe feat] cab_train_features={X_tr_cab.shape} (cab_idx={cab_idx.size}, "
                        f"supervised_train={train_supervised.sum()}), cab_val_features={X_va_cab.shape}"
                    )
                for idx in cat_indices:
                    X_va_cab_pd[idx] = X_va_cab_pd[idx].round().astype(np.int32)

                _cb_params_fold = {**cb_params, "random_seed": 42 + fold}
                clf_cab = CatBoostClassifier(**_cb_params_fold)
                # Pass cat_features only when meta columns are present (cab_use_meta).
                # Keep CatBoost train/eval targets consistent under teacher mode to avoid premature early-stop.
                if bool(CFG.cab.use_perch_teacher_targets):
                    y_eval_cab = y_cab_fit[val_idx][:, active_cols]
                else:
                    y_eval_cab = y_va[:, active_cols]
                _fit_kw: dict = {
                    "eval_set": (X_va_cab_pd, y_eval_cab),
                    "early_stopping_rounds": 20,
                    "verbose": False,
                }
                if cat_indices:
                    _fit_kw["cat_features"] = cat_indices
                # Train targets are soft when teacher targets are enabled; eval_set mirrors the same y_cab_fit slice.
                y_cab_fit_tr = y_cab_fit[cab_idx]
                w_ss = max(float(CFG.cab.sample_weight_soundscape), 0.0)
                w_fc = max(float(CFG.cab.sample_weight_focus), 0.0)
                sample_weight = np.where(cab_idx < int(n_ss_rows), w_ss, w_fc).astype(np.float32)
                w_m_off = max(float(CFG.cab.mask_off_teacher_sample_weight_mult), 0.0)
                flat_m = np.asarray(all_masks, dtype=np.float32).reshape(-1)
                pseudo_cab_row = pseudo_flat_mask_arr[cab_idx]
                mask_off_teacher_row = pseudo_cab_row
                if cab_include_mask_off_distill:
                    mo_row = (cab_idx < int(n_ss_rows)) & (flat_m[cab_idx] <= 0.5)
                    mask_off_teacher_row = mask_off_teacher_row | mo_row
                if np.any(mask_off_teacher_row):
                    sample_weight = np.where(
                        mask_off_teacher_row,
                        sample_weight * np.float32(w_m_off),
                        sample_weight,
                    ).astype(np.float32)

                if fold == 0:
                    tr_is_ss = (cab_idx < int(n_ss_rows))
                    sw_ss_sum = float(np.sum(sample_weight[tr_is_ss])) if np.any(tr_is_ss) else 0.0
                    sw_fc_sum = float(np.sum(sample_weight[~tr_is_ss])) if np.any(~tr_is_ss) else 0.0
                    sw_total = sw_ss_sum + sw_fc_sum
                    ss_ratio = (sw_ss_sum / sw_total) if sw_total > 0.0 else 0.0
                    fc_ratio = (sw_fc_sum / sw_total) if sw_total > 0.0 else 0.0
                    log_if_verbose(
                        f"[cab] sample_weight soundscape={w_ss:.3f}, focus={w_fc:.3f}, "
                        f"train_rows={int(sample_weight.size)}"
                    )
                    log_if_verbose(
                        "[cab] sample_weight domain share: "
                        f"ss_sum={sw_ss_sum:.2f} ({ss_ratio:.3f}), "
                        f"focus_sum={sw_fc_sum:.2f} ({fc_ratio:.3f})"
                    )
                if bool(CFG.cab.sample_weight_rarity_enabled):
                    beta = max(float(CFG.cab.sample_weight_rarity_beta), 0.0)
                    alpha = max(float(CFG.cab.sample_weight_rarity_alpha), 0.0)
                    rare_max = max(float(CFG.cab.sample_weight_rarity_max), 0.0)
                    if fold == 0:
                        log_if_verbose(
                            "[cab] rarity_weight enabled: "
                            f"alpha={float(CFG.cab.sample_weight_rarity_alpha):.3f}, "
                            f"beta={float(CFG.cab.sample_weight_rarity_beta):.3f}, "
                            f"max={float(CFG.cab.sample_weight_rarity_max):.3f}"
                        )
                    pos_counts = np.asarray(y_tr[:, active_cols], dtype=np.float32).sum(axis=0)
                    class_rarity = np.power(np.maximum(pos_counts, 1.0), -beta).astype(np.float32)
                    pos_mask = pos_counts > 0
                    if np.any(pos_mask):
                        norm = float(np.mean(class_rarity[pos_mask]))
                        if norm > 0.0:
                            class_rarity = class_rarity / norm
                    # Align CAB training rows with cab_idx ordering (includes optional mask-off distill rows).
                    row_pos = np.asarray(y[cab_idx][:, active_cols], dtype=np.float32)
                    row_pos_cnt = np.maximum(row_pos.sum(axis=1), 1.0)
                    row_rarity = (row_pos @ class_rarity) / row_pos_cnt
                    rarity_multiplier = np.clip(1.0 + alpha * (row_rarity - 1.0), 0.0, rare_max).astype(np.float32)
                    sample_weight = (sample_weight * rarity_multiplier).astype(np.float32)
                    if fold == 0:
                        rm = np.asarray(rarity_multiplier, dtype=np.float32)
                        sw = np.asarray(sample_weight, dtype=np.float32)
                        log_if_verbose(
                            "[cab] rarity multiplier stats: "
                            f"min={float(np.min(rm)):.4f}, p50={float(np.quantile(rm, 0.5)):.4f}, "
                            f"mean={float(np.mean(rm)):.4f}, p90={float(np.quantile(rm, 0.9)):.4f}, "
                            f"max={float(np.max(rm)):.4f}"
                        )
                        log_if_verbose(
                            "[cab] final sample_weight stats: "
                            f"min={float(np.min(sw)):.4f}, p50={float(np.quantile(sw, 0.5)):.4f}, "
                            f"mean={float(np.mean(sw)):.4f}, p90={float(np.quantile(sw, 0.9)):.4f}, "
                            f"max={float(np.max(sw)):.4f}"
                        )
                X_fit_cab = np.asarray(X_tr_cab, dtype=np.float32)
                y_fit_cab = np.asarray(y_cab_fit_tr[:, active_cols], dtype=np.float32)
                sw_fit_cab = np.asarray(sample_weight, dtype=np.float32)
                cab_mixup_enabled = bool(CFG.cab.mixup_focus_ss_enabled)
                if cab_mixup_enabled and bool(cab_use_meta):
                    if fold == 0:
                        log_if_verbose(
                            "[cab][mixup] skipped because cab.use_meta=True "
                            "(categorical meta columns are not mixed)."
                        )
                elif cab_mixup_enabled:
                    cab_mixup_mode = str(CFG.cab.mixup_focus_ss_mode).strip().lower()
                    X_fit_cab, y_fit_cab, sw_fit_cab, n_mix_rows = _build_cab_focus_ss_mixup_aug(
                        X_fit_cab,
                        y_fit_cab,
                        sw_fit_cab,
                        cab_idx,
                        n_ss_rows_local=int(n_ss_rows),
                        alpha=float(CFG.cab.mixup_focus_ss_alpha),
                        ratio=float(CFG.cab.mixup_focus_ss_ratio),
                        focus_min_lambda=float(CFG.cab.mixup_focus_ss_focus_min_lambda),
                        mixup_mode=cab_mixup_mode,
                        seed=int(SEED + 7919 * (fold + 1)),
                    )
                    if fold == 0:
                        _mixup_msg = (
                            f"added_rows={int(n_mix_rows)}, train_rows_after={int(X_fit_cab.shape[0])}"
                            if cab_mixup_mode == "augment"
                            else f"inplace_mixed_focus_rows={int(n_mix_rows)}, train_rows={int(X_fit_cab.shape[0])}"
                        )
                        log_if_verbose(
                            "[cab][mixup] focus<->ss enabled: "
                            f"mode={cab_mixup_mode}, {_mixup_msg}"
                        )

                # Fix CatBoostError: Convert to DataFrame and cast cat columns to int
                # Robustness: fillna and round before casting to int
                X_tr_cab_pd = pd.DataFrame(X_fit_cab).fillna(0)
                for idx in cat_indices:
                    X_tr_cab_pd[idx] = X_tr_cab_pd[idx].round().astype(np.int32)
                # Normalize sample_weight to mean=1.0: CatBoost MultiCrossEntropy
                # can produce all-zero gradients with small-magnitude weights on
                # certain data splits (observed on fold 4 with mean~0.3).
                _sw_mean = float(np.mean(sw_fit_cab))
                if _sw_mean > 0:
                    sw_fit_cab = (sw_fit_cab / _sw_mean).astype(np.float32)
                _fit_kw["sample_weight"] = sw_fit_cab

                t0_cab_fold = time.perf_counter()
                clf_cab.fit(X_tr_cab_pd, y_fit_cab, **_fit_kw)
                cab_fold_sec = float(time.perf_counter() - t0_cab_fold)
                cab_train_total_sec += cab_fold_sec
                val_probs = clf_cab.predict(X_va_cab_pd, prediction_type="Probability")
                if val_probs.ndim == 1: val_probs = val_probs.reshape(-1, 1)
                out["cab"]["oof_probs"][val_idx[:, None], active_cols] = val_probs
                out["cab"]["oof_available"][val_idx[:, None], active_cols] = True
                _apply_fold_level_baseline_fallback("cab", val_idx, y_tr)
                # Store embassy scaler and PCA for CAB inference
                out["cab"]["models"].append((sc_emb, pca, clf_cab, active_cols))
                cab_model_dir.mkdir(parents=True, exist_ok=True)
                cab_fold_path = cab_model_dir / f"cab_fold{fold}.cbm"
                cab_meta_path = cab_model_dir / f"cab_fold{fold}_meta.joblib"
                clf_cab.save_model(str(cab_fold_path), format="cbm")
                joblib.dump(
                    {
                        "sc_emb": sc_emb,
                        "pca": pca,
                        "active_cols": np.asarray(active_cols, dtype=np.int32),
                    },
                    cab_meta_path,
                )
                log_if_verbose(
                    f"[cab] saved fold model: {cab_fold_path} ; meta: {cab_meta_path}"
                )
                log_if_verbose(
                    f"[cab] fold={fold + 1}/{n_splits} training_time_sec={cab_fold_sec:.2f}"
                )
                _print_fold_auc("cab", fold, clf_cab.get_best_iteration(), val_idx, y_va)

    log_probe_oof_global_diagnostics(
        compute_diagnostic_auc=COMPUTE_DIAGNOSTIC_AUC,
        out=out,
        all_masks=all_masks,
        y=y,
        n_ss_rows=n_ss_rows,
        class_group=class_group_g,
        perch_class_mapped=perch_class_mapped,
        cab_smooth_sigma=float(CFG.stack.cab_late_gaussian_sigma),
        cab_smooth_n_windows=N_WINDOWS,
        log_fn=log_if_verbose,
    )
    if run_cab and not cab_preloaded:
        log_if_verbose(f"[cab] total_training_time_sec={cab_train_total_sec:.2f}")

    # Single-fold sparse-class handling on CAB OOF slots.
    if "cab" in out:
        sf_mode = str(CFG.stack.cab_single_fold_mode).strip().lower()
        if sf_mode == "class_mean":
            cab_probs = out["cab"]["oof_probs"]
            cab_avail = out["cab"]["oof_available"]
            rng_fill = np.random.default_rng(42)
            for c in range(n_classes):
                avail_c = np.asarray(cab_avail[:, c], dtype=bool)
                miss_c = ~avail_c
                if not np.any(miss_c):
                    continue
                if not np.any(avail_c):
                    continue
                cls_mean = float(np.mean(cab_probs[avail_c, c]))
                # Add tiny deterministic jitter so filled constants do not create large tied blocks.
                noise = rng_fill.normal(loc=0.0, scale=1e-5, size=int(np.sum(miss_c))).astype(np.float32)
                filled = np.clip(cls_mean + noise, 1e-7, 1.0 - 1e-7).astype(np.float32)
                cab_probs[miss_c, c] = filled
            out["cab"]["oof_probs"] = np.asarray(cab_probs, dtype=np.float32)
            log_if_verbose("[cab] unavailable OOF slots filled by class_mean over available slots")
        elif sf_mode not in ("off", "exclude"):
            log_if_verbose(f"[cab] unknown cab_single_fold_mode={sf_mode!r}; fallback to 'off'")

    return out

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# # Submission writer and main entry point

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-11T08:17:01.916577Z","iopub.execute_input":"2026-06-11T08:17:01.917005Z","iopub.status.idle":"2026-06-11T08:20:25.173116Z","shell.execute_reply.started":"2026-06-11T08:17:01.916966Z","shell.execute_reply":"2026-06-11T08:20:25.171718Z"}}
def to_submission_df(row_ids_2d: np.ndarray, probs_3d: np.ndarray, sample_sub: pd.DataFrame) -> pd.DataFrame:
    """Convert 3D probabilities into sample_submission format."""
    class_cols = sample_sub.columns[1:].tolist()
    out = pd.DataFrame(probs_3d.reshape(-1, probs_3d.shape[-1]), columns=class_cols)
    out.insert(0, "row_id", row_ids_2d.reshape(-1))
    out = out.groupby("row_id", as_index=False).mean()
    out = sample_sub[["row_id"]].merge(out, on="row_id", how="left")
    out[class_cols] = out[class_cols].fillna(0.0).astype(np.float32)
    return out


def to_prediction_df(row_ids_2d: np.ndarray, probs_3d: np.ndarray, class_cols: list[str]) -> pd.DataFrame:
    """Create prediction dataframe without sample_submission row filtering."""
    out = pd.DataFrame(probs_3d.reshape(-1, probs_3d.shape[-1]), columns=class_cols)
    out.insert(0, "row_id", row_ids_2d.reshape(-1))
    return out


def build_test_pack_via_ogg(
    sample_sub: pd.DataFrame,
    n_classes: int,
    soundscape_paths: list[Path],
    run_tag: str,
    site_vocab: list[str] | None = None,
    verbose: bool = True,
    terminate_time: float | None = None,
    sed_onnx_sessions: list | None = None,
    sed_probs_file_3d_out: np.ndarray | None = None,
    sed_gaussian_sigma: float = 0.65,
) -> PackedSet:
    """Extract soundscape features from ogg files using data-process pipeline.

    site_vocab: pass the global site vocabulary so test site_ids use the same
    index mapping as the training pack.
    terminate_time: unix timestamp passed to extract_soundscapes_perch; files
    not reached before the deadline are zero-filled so submission.csv is always
    complete.
    """
    paths = [Path(p) for p in soundscape_paths]
    if not paths:
        raise FileNotFoundError(f"No .ogg files found for run_tag={run_tag}.")

    taxonomy_df = pd.read_csv(TAXONOMY_CSV)
    primary_labels = sample_sub.columns[1:].tolist()
    perch_sec = 0.0
    # Perch extraction timing block.
    t0_perch = time.perf_counter()
    # Optional ONNX for Perch inference; competition label mapping still uses assets/labels.csv under SavedModel dir.
    perch_labels_dir = Path(PERCH_MODEL_DIR)
    if CFG.use_perch_onnx:
        onnx_path_str = str(CFG.perch_onnx_path or "").strip()
        onnx_p = Path(onnx_path_str) if onnx_path_str else Path(ONNX_PERCH_MODEL_PATH)
        _, infer_fn = load_perch_model(onnx_p)
        if verbose:
            log_if_verbose(f"[info] {run_tag} Perch ONNX: {onnx_p} | labels dir: {perch_labels_dir}")
    else:
        _, infer_fn = load_perch_model(perch_labels_dir)
    perch_mapping = build_perch_competition_mapping(
        perch_labels_dir, taxonomy_df, primary_labels
    )

    # Probe: online family_te is required for feature concat or family baseline fallback.
    need_family_te = bool(CFG.cab.use_perch_family_te) or bool(CFG.cab.fallback_perch_family_te)
    raw_mode = str(CFG.cab.perch_family_te_extract_mode).strip().lower()
    if need_family_te:
        # Inference follows configured mode; fallback baseline also follows this mode,
        # except "both" where fallback explicitly uses mean branch.
        if raw_mode in (FAMILY_TE_MODE_MAX, FAMILY_TE_MODE_MEAN, FAMILY_TE_MODE_BOTH):
            ft_extract_mode = raw_mode
        else:
            ft_extract_mode = FAMILY_TE_MODE_MEAN
        family_proxy_map = build_perch_family_proxy_map(
            perch_labels_dir, taxonomy_df, primary_labels
        )
    else:
        ft_extract_mode = FAMILY_TE_MODE_OFF
        family_proxy_map = None

    # Optional distilled SED: same read_soundscape_60s waveform as Perch (requires non-empty ONNX sessions).
    sed_extra_kw: dict | None = None
    if sed_probs_file_3d_out is not None:
        sed_extra_kw = {
            "sed_onnx_sessions": sed_onnx_sessions,
            "sed_probs_file_3d_out": sed_probs_file_3d_out,
            "sed_gaussian_sigma": float(sed_gaussian_sigma),
            "sed_log_fn": log_if_verbose if verbose else None,
        }

    meta_df, perch_emb, perch_scores, fmax_te, fmean_te = extract_soundscapes_perch(
        paths,
        primary_labels,
        perch_mapping,
        infer_fn=infer_fn,
        batch_files=PERCH_BATCH_FILES,
        verbose=verbose,
        terminate_time=terminate_time,
        max_workers=int(CFG.perch_max_workers),
        family_proxy_map=family_proxy_map,
        family_te_mode=ft_extract_mode,
        **(sed_extra_kw or {}),
    )
    perch_sec = time.perf_counter() - t0_perch
    if verbose:
        log_if_verbose(
            f"[info] {run_tag} perch extracted: files={len(paths)}, rows={len(meta_df)}, "
            f"emb={perch_emb.shape}, scores={perch_scores.shape}, "
            f"family_te_mode={ft_extract_mode}, "
            f"fmax={None if fmax_te is None else fmax_te.shape}, "
            f"fmean={None if fmean_te is None else fmean_te.shape}, "
            f"seconds={perch_sec:.1f}"
        )

    # Test-pack embeddings: Perch-only (1536-d per window); matches training d_input.
    combined_emb = perch_emb
    log_if_verbose(f"[info] {run_tag} extraction total seconds={perch_sec:.1f}")

    test_pack = pack_by_file(
        meta_df,
        combined_emb,
        perch_scores,
        np.zeros((len(perch_emb), n_classes), dtype=np.float32),
        np.ones((len(perch_emb), 1), dtype=np.float32),
        n_windows=N_WINDOWS,
        year_base=YEAR_BASE,
        year_vocab_size=YEAR_VOCAB_SIZE,
        site_vocab=site_vocab,
        family_max_te_row=fmax_te,
        family_mean_te_row=fmean_te,
        sed_precomputed_probs_3d=sed_probs_file_3d_out,
    )
    log_if_verbose(f"[info] {run_tag} packed: files={len(test_pack.filenames)}, emb_shape={test_pack.emb.shape}")
    return test_pack


def _flat_row_ids_for_infer_ogg_paths(
    infer_ogg: list[Path],
    *,
    n_windows: int,
    segment_seconds: int = SEGMENT_SECONDS,
    file_span_seconds: int = 60,
) -> list[str]:
    """Build Perch-style ``row_id`` strings in ``sed_onnx_branch_probs_from_ogg_paths`` path order."""

    seg = int(segment_seconds)
    nw = int(n_windows)
    fspan = int(file_span_seconds)
    out: list[str] = []
    for pth in infer_ogg:
        stem = Path(pth).stem
        for wi, s in enumerate(range(0, fspan, seg)):
            if wi >= nw:
                break
            e = s + seg
            out.append(f"{stem}_{e}")
    return out


def _compare_infer_ogg_row_ids_to_pack_flat(
    infer_ogg: list[Path],
    pack_row_ids_flat: np.ndarray,
    *,
    n_windows: int,
) -> tuple[bool, int | None, str | None, str | None]:
    """Compare SED ONNX flat iteration row_ids to ``pack`` flatten order (element-wise).

    Returns ``(match, first_mismatch_index, sed_row_id_at_mismatch, pack_row_id_at_mismatch)``.
    """

    pack_flat = np.asarray(pack_row_ids_flat, dtype=object).astype(str)
    sed_ids = _flat_row_ids_for_infer_ogg_paths(infer_ogg, n_windows=n_windows)
    if len(sed_ids) != int(pack_flat.size):
        return False, 0, None, None
    for i, (a, b) in enumerate(zip(sed_ids, pack_flat.reshape(-1))):
        if str(a) != str(b):
            return False, i, str(a), str(b)
    return True, None, None, None


def _log_dry_run_sed_vs_pack_row_ids(pack: PackedSet, sed_soundscape_dir: Path | None, n_windows: int) -> None:
    """Dry-run: compare infer_ogg-derived ``row_id`` order (same as SED ONNX flat rows) to ``pack.row_ids_2d``."""

    if not VERBOSE:
        return
    if sed_soundscape_dir is None or _stack_sed_weight_upper_bound() <= 0.0:
        return
    infer_ogg = pack_soundscape_filenames_to_ogg_paths(pack.filenames, sed_soundscape_dir)
    if not infer_ogg:
        return
    ok, mi, rid_sed, rid_pack = _compare_infer_ogg_row_ids_to_pack_flat(
        infer_ogg,
        pack.row_ids_2d.reshape(-1),
        n_windows=n_windows,
    )
    if ok:
        n_flat = int(np.asarray(pack.row_ids_2d).size)
        log_if_verbose(
            "[sed onnx] dry-run row_id check: infer_ogg order matches pack.row_ids_2d "
            f"(n_flat={n_flat})"
        )
    elif mi is not None and rid_sed is not None and rid_pack is not None:
        log_if_verbose(
            f"[sed onnx] dry-run row_id MISMATCH at flat index {mi}: "
            f"sed_infer_order_id={rid_sed!r} vs pack={rid_pack!r}"
        )
    else:
        log_if_verbose(
            "[sed onnx] dry-run row_id check: length mismatch infer_ogg-derived ids vs pack.row_ids_2d"
        )


def _build_stack_rank_power_mask(
    *,
    cfg: CFG,
    primary_labels: list[str],
    taxonomy_df: pd.DataFrame,
    train_class_present: np.ndarray,
    perch_class_mapped: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Resolve rank-power targets: train/Perch group OR taxonomy tokens OR primary label.

    Taxonomy tokens match the same high-level buckets as ``smooth_family_alpha`` keys
    (e.g. ``Aves``, ``Insecta``): ``taxonomy_df["class_name"]`` indexed by ``primary_label``,
    same mapping as ``apply_taxonomy_temporal_prob_smooth``. Optional biological ``family``
    strings from ``taxonomy_df["family"]`` (when present) are matched as well.
    """

    n_classes = int(len(primary_labels))
    out = np.zeros((n_classes,), dtype=bool)
    stats = {
        "token_count": 0,
        "group_matched": 0,
        "family_matched": 0,
        "class_matched": 0,
        "selected_total": 0,
    }
    raw_cfg_tokens = cfg.stack.rank_power_classes
    if isinstance(raw_cfg_tokens, str):
        raise TypeError(
            "CFG.stack.rank_power_classes must be an iterable of tokens, not str. "
            "For a single item, use ('Insecta',)."
        )
    raw_tokens = tuple(str(x).strip() for x in raw_cfg_tokens if str(x).strip())
    if not raw_tokens:
        return out, stats
    stats["token_count"] = int(len(raw_tokens))

    token_set = set(raw_tokens)
    group_tokens = {g for g in ("A", "B", "C", "D") if g in token_set}
    family_tokens = {x for x in token_set if x != "Unknown"}
    class_tokens = token_set

    present = np.asarray(train_class_present, dtype=bool).reshape(-1)
    mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    if present.size != n_classes or mapped.size != n_classes:
        raise ValueError(
            f"rank_power_classes group inputs size mismatch: present={present.size}, "
            f"mapped={mapped.size}, n_classes={n_classes}"
        )
    group_codes = present.astype(np.int8) * 2 + mapped.astype(np.int8)
    group_names = np.array(["A", "B", "C", "D"], dtype=object)[group_codes]

    # primary_label -> taxonomy ``class_name`` (Aves / Insecta / ...), aligned with post_process smoothing.
    taxon_class_by_label: dict[str, str] = {}
    if "primary_label" in taxonomy_df.columns and "class_name" in taxonomy_df.columns:
        tdf = taxonomy_df.assign(primary_label=taxonomy_df["primary_label"].astype(str))
        taxon_class_by_label = tdf.set_index("primary_label")["class_name"].astype(str).to_dict()

    # primary_label -> optional biological family string (not the same as ``class_name`` buckets).
    bio_family_by_label: dict[str, str] = {}
    if "primary_label" in taxonomy_df.columns and "family" in taxonomy_df.columns:
        tdf2 = taxonomy_df.assign(primary_label=taxonomy_df["primary_label"].astype(str))
        bio_family_by_label = tdf2.set_index("primary_label")["family"].astype(str).to_dict()

    for i, label in enumerate(primary_labels):
        group_name = str(group_names[i])
        lab = str(label).strip()
        taxon_class = str(taxon_class_by_label.get(lab, "Unknown")).strip() or "Unknown"
        bio_family = str(bio_family_by_label.get(lab, "Unknown")).strip() or "Unknown"
        class_name = lab
        group_hit = group_name in group_tokens
        family_hit = (
            (taxon_class != "Unknown" and taxon_class in family_tokens)
            or (bio_family != "Unknown" and bio_family in family_tokens)
        )
        class_hit = class_name in class_tokens
        if group_hit:
            stats["group_matched"] += 1
        if family_hit:
            stats["family_matched"] += 1
        if class_hit:
            stats["class_matched"] += 1
        out[i] = bool(group_hit or family_hit or class_hit)

    stats["selected_total"] = int(out.sum())
    return out, stats


def _fuse_models_rank_unified(
    models: list[tuple[np.ndarray, np.ndarray]],
    *,
    branch_ids: tuple[str, ...],
    ssm_idx: int | None,
    rank_eps: float,
    rank_power_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Unified per-class fusion: single model = raw probs; multi-model = rank-space blend.

    Each entry in ``models`` is ``(probs_3d, w_vec)`` where ``probs_3d`` has shape
    ``(nf, nw, nc)`` and ``w_vec`` is a float32 vector of shape ``(nc,)``.
    ``branch_ids`` matches ``models`` in length; each value is ``ssm``, ``cab``, or ``sed``.

    For each class ``c``:
    - Single model: no rank transform; return clipped raw probabilities (legacy submission scale).
    - Multiple models, ``rank_power_mask[c]`` False: weighted average of percentile
      ranks, weights normalized to sum to 1.
    - Multiple models, ``rank_power_mask[c]`` True, SSM present (``ssm_idx`` not None):
      ``rank_ssm^1 * prod(rank_aux_i^alpha_i)`` where
      ``alpha_i = w_aux_i / max(1 - sum(w_aux, capped at 0.99), 0.01)``.
    - Multiple models, ``rank_power_mask[c]`` True, no SSM (``ssm_idx`` is None):
      ``prod(rank_i^w_i)`` using raw per-class weights as exponents.

    Returns a dict keyed by ``ssm``, ``cab``, ``sed`` with length-``nc`` float32 vectors (NaN = inactive branch):
    per-class **normalized blend mass** when ``rank_power_mask[c]`` is false, else **power exponents**
    (SSM branch exponent 1 in the SSM+aux rank-power case).
    """
    assert len(models) >= 1, "models list must have at least one entry"
    if len(branch_ids) != len(models):
        raise ValueError(f"branch_ids length {len(branch_ids)} != models length {len(models)}")
    for bid in branch_ids:
        if bid not in ("ssm", "cab", "sed"):
            raise ValueError(f"invalid branch_id {bid!r}")

    nf = int(models[0][0].shape[0])
    nw = int(models[0][0].shape[1])
    nc = int(models[0][0].shape[2])
    eps_v = float(np.clip(float(rank_eps), 1e-12, 0.49))
    mask = np.asarray(rank_power_mask, dtype=bool).reshape(-1)
    if mask.size != nc:
        raise ValueError(f"rank_power_mask length {mask.size} != n_classes {nc}")

    w_alpha_by: dict[str, np.ndarray] = {k: np.full((nc,), np.nan, dtype=np.float32) for k in ("ssm", "cab", "sed")}

    flats = [np.asarray(p, dtype=np.float32).reshape(-1, nc) for p, _ in models]
    n_samples = flats[0].shape[0]

    # Single active branch: keep raw probability scale (matches historical submissions).
    if len(flats) == 1:
        bid0 = branch_ids[0]
        w_alpha_by[bid0][:] = 1.0
        return np.clip(flats[0], 0.0, 1.0).reshape(nf, nw, nc).astype(np.float32, copy=False), w_alpha_by

    out = np.zeros((n_samples, nc), dtype=np.float32)

    for c in range(nc):
        cols = [f[:, c].astype(np.float32, copy=False) for f in flats]
        ws = [float(w[c]) for _, w in models]

        x_stack = np.stack(cols, axis=1)
        p_rank = np.clip(np.asarray(x_stack, dtype=np.float64), eps_v, 1.0 - eps_v)
        ranks = pd.DataFrame(p_rank).rank(axis=0, method="average", pct=True).to_numpy(dtype=np.float64)

        if bool(mask[c]):
            if ssm_idx is not None:
                # Rank-power with SSM
                aux_indices = [i for i in range(len(models)) if i != ssm_idx]
                aux_w = np.clip(np.asarray([ws[i] for i in aux_indices], dtype=np.float64), 0.0, 1.0)
                aux_sum = float(aux_w.sum())
                if aux_sum > 0.99:
                    aux_w *= 0.99 / max(aux_sum, 1e-12)
                    aux_sum = float(aux_w.sum())
                w_ssm = max(1.0 - aux_sum, 0.01)

                if CFG.stack.rank_power_weight_direct:
                    # Direct rank-power without normalizing trunk exponent to 1:
                    # fused = rank_ssm**w_ssm * prod(rank_aux**w_aux). Preserves numerical scale.
                    fused = np.power(ranks[:, ssm_idx], float(w_ssm))
                    for aux_idx, w_val in zip(aux_indices, aux_w):
                        fused = fused * np.power(ranks[:, aux_idx], float(w_val))
                    w_alpha_by[branch_ids[ssm_idx]][c] = float(w_ssm)
                    for aux_idx, w_val in zip(aux_indices, aux_w):
                        w_alpha_by[branch_ids[aux_idx]][c] = float(w_val)
                else:
                    # Legacy Rank-power with SSM normalization: rank_ssm^1 * prod(rank_aux^alpha).
                    alphas = aux_w / w_ssm
                    fused = ranks[:, ssm_idx].copy()
                    for aux_idx, alpha in zip(aux_indices, alphas):
                        fused = fused * np.power(ranks[:, aux_idx], float(alpha))
                    w_alpha_by[branch_ids[ssm_idx]][c] = 1.0
                    for aux_idx, alpha in zip(aux_indices, alphas):
                        w_alpha_by[branch_ids[aux_idx]][c] = float(alpha)
            else:
                # Rank-power without SSM (e.g. CAB+SED only): prod(rank_i^w_i).
                fused = np.ones(n_samples, dtype=np.float64)
                for i, wi in enumerate(ws):
                    wi_c = float(np.clip(wi, 0.0, 1.0))
                    fused = fused * np.power(ranks[:, i], wi_c)
                    w_alpha_by[branch_ids[i]][c] = wi_c
        else:
            # Weighted average of ranks, weights normalized to sum to 1.
            w_arr = np.clip(np.asarray(ws, dtype=np.float64), 0.0, 1.0)
            w_sum = float(w_arr.sum())
            if w_sum <= 1e-12:
                w_arr = np.ones(len(models), dtype=np.float64) / len(models)
            else:
                w_arr = w_arr / w_sum
            fused = ranks @ w_arr
            for i in range(len(models)):
                w_alpha_by[branch_ids[i]][c] = float(w_arr[i])

        out[:, c] = np.clip(fused, 0.0, 1.0).astype(np.float32)

    return out.reshape(nf, nw, nc).astype(np.float32, copy=False), w_alpha_by


def _write_stack_fusion_weights_csv(
    *,
    output_dir: Path,
    csv_basename: str,
    primary_labels: list[str],
    class_meta_catalog: object,
    perch_class_mapped: np.ndarray,
    taxonomy_df: pd.DataFrame,
    cfg: CFG,
    stack_cab_mass_per_class: np.ndarray | None,
    cab_fold_support: np.ndarray,
    sed_w_by_class: np.ndarray,
    ridgecv_sed_mass: dict[str, float] | None,
    cab_model_branch: bool,
    rank_power_mask: np.ndarray | None,
    log_fn: Callable[..., None],
) -> None:
    """Write a compact per-class CSV: config masses, ``rank_power_selected``, and effective fusion coefficients.

    ``w_*_alpha`` columns match ``_fuse_models_rank_unified`` (blend masses when ``rank_power_selected=0``,
    power exponents when ``rank_power_selected=1``; inactive branches are NaN).
    """

    n_classes = int(len(primary_labels))
    grp_letters = np.asarray(class_meta_catalog.class_group).reshape(-1)
    class_has_ss_train_label = class_group_has_ss_train_label(grp_letters)

    w_cab_cfg = build_stack_cab_mass_vector(
        cfg=cfg,
        primary_labels=list(primary_labels),
        train_class_present=class_has_ss_train_label,
        perch_class_mapped=perch_class_mapped,
        taxonomy_df=taxonomy_df,
    )
    w_sed_cfg = build_sed_fusion_weight_vector(
        cfg=cfg,
        primary_labels=list(primary_labels),
        train_class_present=class_has_ss_train_label,
        perch_class_mapped=perch_class_mapped,
        taxonomy_df=taxonomy_df,
    )
    w_sed_ridgecv = np.full((n_classes,), np.nan, dtype=np.float32)
    if ridgecv_sed_mass:
        for i, lab in enumerate(primary_labels):
            lab_s = str(lab).strip()
            if lab_s in ridgecv_sed_mass:
                w_sed_ridgecv[i] = float(ridgecv_sed_mass[lab_s])
    w_cab_in = (
        np.asarray(stack_cab_mass_per_class, dtype=np.float32).reshape(-1)
        if stack_cab_mass_per_class is not None
        else np.zeros((n_classes,), dtype=np.float32)
    )
    w_sed_in = np.asarray(sed_w_by_class, dtype=np.float32).reshape(-1)
    if int(w_cab_in.shape[0]) != n_classes or int(w_sed_in.shape[0]) != n_classes:
        raise ValueError("Fusion weight vectors must align with primary_labels length.")

    cab_branch = bool(cab_model_branch) and (stack_cab_mass_per_class is not None)
    sed_branch = bool(cfg.stack.sed_enable) and float(np.max(w_sed_in)) > 1e-12

    def _mass_vec_positive(wv: np.ndarray) -> bool:
        return float(np.max(np.clip(np.asarray(wv, dtype=np.float32).reshape(-1), 0.0, 1.0))) > 1e-12

    cab_active_csv = bool(cab_branch) and _mass_vec_positive(w_cab_in)
    sed_active_csv = bool(sed_branch) and _mass_vec_positive(w_sed_in)
    use_proto = bool(cfg.use_proto)

    if rank_power_mask is None:
        rp_mask = np.zeros((n_classes,), dtype=bool)
    else:
        rp_mask = np.asarray(rank_power_mask, dtype=bool).reshape(-1)
        if int(rp_mask.size) != n_classes:
            raise ValueError(f"rank_power_mask length {rp_mask.size} != n_classes {n_classes}")
    rp_sel = rp_mask.astype(np.int8, copy=False)

    # Effective per-class coefficients: same path as inference (dummy probs; weights depend only on masses + mask).
    dummy_probs = np.zeros((1, 1, n_classes), dtype=np.float32)
    models_csv: list[tuple[np.ndarray, np.ndarray]] = []
    branch_ids_csv: list[str] = []
    ssm_idx_csv: int | None = None
    if use_proto:
        w_ssm_vec = np.ones((n_classes,), dtype=np.float32)
        if cab_active_csv:
            w_ssm_vec = w_ssm_vec - w_cab_in.astype(np.float32)
        if sed_active_csv:
            w_ssm_vec = w_ssm_vec - w_sed_in.astype(np.float32)
        w_ssm_vec = np.clip(w_ssm_vec, 0.0, 1.0).astype(np.float32, copy=False)
        ssm_idx_csv = 0
        models_csv.append((dummy_probs, w_ssm_vec))
        branch_ids_csv.append("ssm")
    if cab_active_csv:
        models_csv.append((dummy_probs, w_cab_in.astype(np.float32, copy=False)))
        branch_ids_csv.append("cab")
    if sed_active_csv:
        models_csv.append((dummy_probs, w_sed_in.astype(np.float32, copy=False)))
        branch_ids_csv.append("sed")

    if not models_csv:
        w_alpha = {k: np.full((n_classes,), np.nan, dtype=np.float32) for k in ("ssm", "cab", "sed")}
    else:
        _, w_alpha = _fuse_models_rank_unified(
            models_csv,
            branch_ids=tuple(branch_ids_csv),
            ssm_idx=ssm_idx_csv,
            rank_eps=float(cfg.stack.rank_eps),
            rank_power_mask=rp_mask,
        )

    a_ssm = w_alpha["ssm"].astype(np.float32, copy=False)
    a_cab = w_alpha["cab"].astype(np.float32, copy=False)
    a_sed = w_alpha["sed"].astype(np.float32, copy=False)

    out_path = output_dir / str(csv_basename).strip()
    pd.DataFrame(
        {
            "class_idx": np.arange(n_classes, dtype=np.int32),
            "label": primary_labels,
            "group": class_meta_catalog.oofcv5_group_cells(),
            "family": class_meta_catalog.oofcv5_family_cells(),
            "ss_positive_windows": class_meta_catalog.ss_positive_windows.astype(np.int64),
            "ss_positive_files": class_meta_catalog.ss_positive_files.astype(np.int64),
            "train_files": class_meta_catalog.train_files.astype(np.int64),
            "cab_fold_support": np.asarray(cab_fold_support, dtype=np.int32),
            "w_cab_config": w_cab_cfg.astype(np.float32),
            "w_sed_config": w_sed_cfg.astype(np.float32),
            "w_sed_ridgecv": w_sed_ridgecv.astype(np.float32),
            "rank_power_selected": rp_sel.astype(np.int8),
            "w_ssm_alpha": a_ssm,
            "w_cab_alpha": a_cab,
            "w_sed_alpha": a_sed,
        }
    ).to_csv(out_path, index=False, na_rep="")
    log_fn(f"[fusion] stack fusion diagnostics CSV (offline review only): {out_path}")


def run_post_topn_fusion_with_events(
    trunk_probs_3d: np.ndarray,
    *,
    include_trunk: bool,
    cab_probs_3d: np.ndarray | None,
    sed_probs_3d: np.ndarray | None,
    w_cab: float | np.ndarray,
    w_sed: float | np.ndarray,
    rank_eps: float,
    rank_power_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Unified post-topn rank-space fusion of SSM (trunk), CAB, and SED models.

    Determines which branches are active, builds a model list, then delegates to
    ``_fuse_models_rank_unified`` for per-class weighted-average or power-mode fusion.
    CAB/SED vs trunk pairing is percentile-rank only (no prob/logit blend path).
    """

    q = np.asarray(trunk_probs_3d, dtype=np.float32)
    nc = int(q.shape[2])

    def _to_w_vec(w: float | np.ndarray) -> np.ndarray:
        if np.isscalar(w):
            return np.full((nc,), float(np.clip(float(w), 0.0, 1.0)), dtype=np.float32)
        v = np.asarray(w, dtype=np.float32).reshape(-1)
        if v.size != nc:
            raise ValueError(f"weight vector size {v.size} != n_classes {nc}")
        return np.clip(v, 0.0, 1.0)

    w_cab_vec = _to_w_vec(w_cab)
    w_sed_vec = _to_w_vec(w_sed)

    cab_active = cab_probs_3d is not None and float(np.max(w_cab_vec)) > 1e-12
    sed_active = sed_probs_3d is not None and float(np.max(w_sed_vec)) > 1e-12
    trunk_active = bool(include_trunk)

    events: dict[str, Any] = {
        "used_fuse_trunk_cab_sed_probs_rank": False,
        "applied_cab": False,
        "applied_sed": False,
        "cab_fused_probs_3d": None,
    }

    mask = (
        np.asarray(rank_power_mask, dtype=bool).reshape(-1)
        if rank_power_mask is not None
        else np.zeros((nc,), dtype=bool)
    )

    # Build active model list: (probs_3d, w_vec). SSM/trunk is always first when active.
    models: list[tuple[np.ndarray, np.ndarray]] = []
    branch_ids_list: list[str] = []
    ssm_idx: int | None = None
    if trunk_active:
        # SSM weight per class = 1 - sum(active aux weights), floored to 0.
        w_ssm_vec = np.ones((nc,), dtype=np.float32)
        if cab_active:
            w_ssm_vec = w_ssm_vec - w_cab_vec
        if sed_active:
            w_ssm_vec = w_ssm_vec - w_sed_vec
        w_ssm_vec = np.clip(w_ssm_vec, 0.0, 1.0).astype(np.float32)
        ssm_idx = 0
        models.append((q, w_ssm_vec))
        branch_ids_list.append("ssm")
    if cab_active:
        models.append((np.asarray(cab_probs_3d, dtype=np.float32), w_cab_vec))
        branch_ids_list.append("cab")
    if sed_active:
        models.append((np.asarray(sed_probs_3d, dtype=np.float32), w_sed_vec))
        branch_ids_list.append("sed")

    if not models:
        # No active model at all: return trunk probs unchanged.
        return q.astype(np.float32, copy=False), events

    out, fusion_w_alpha = _fuse_models_rank_unified(
        models,
        branch_ids=tuple(branch_ids_list),
        ssm_idx=ssm_idx,
        rank_eps=float(rank_eps),
        rank_power_mask=mask,
    )
    events["fusion_w_alpha_by_branch"] = fusion_w_alpha

    events["applied_cab"] = cab_active
    events["applied_sed"] = sed_active
    events["used_fuse_trunk_cab_sed_probs_rank"] = trunk_active and cab_active and sed_active

    # cab_fused_probs_3d: intermediate result used for CAB-only AUC diagnostics.
    if cab_active and not trunk_active:
        # No-trunk path: original CAB probs used as the diagnostic intermediate.
        events["cab_fused_probs_3d"] = np.asarray(cab_probs_3d, dtype=np.float32)
    elif cab_active and not sed_active:
        # Trunk+CAB only: final fused output serves as the CAB diagnostic reference.
        events["cab_fused_probs_3d"] = out

    return out.astype(np.float32, copy=False), events


def run_main() -> None:
    """Run OOF training and test prediction end-to-end."""
    global _TWO_STAGE_LOGIT_RMS_SIGMA_STAGE1, _TWO_STAGE_LOGIT_RMS_SIGMA_STAGE2
    _TWO_STAGE_LOGIT_RMS_SIGMA_STAGE1 = None
    _TWO_STAGE_LOGIT_RMS_SIGMA_STAGE2 = None
    _configure_cpu_threads()
    log_cfg()
    log_if_verbose(
        f"[cpu] os_cpu_count={os.cpu_count()} torch_num_threads={torch.get_num_threads()} "
        f"torch_num_interop_threads={torch.get_num_interop_threads()}"
    )
    # Derive Perch deadline from notebook-level start time (recorded at module load,
    # before wheel installation and imports).  5300 s (~88 min) matches the
    # perch-starter baseline and leaves ~2 min for SSM inference + CSV writing.
    PERCH_TERMINATE_SECONDS = 5200
    perch_terminate_time = NOTEBOOK_START_TIME + PERCH_TERMINATE_SECONDS

    sample_sub = pd.read_csv(SAMPLE_SUBMISSION_CSV)
    taxonomy_df = pd.read_csv(TAXONOMY_CSV)
    n_classes = len(sample_sub.columns) - 1
    primary_labels = sample_sub.columns[1:].tolist()
    log_if_verbose(f"[info] sample_submission={sample_sub.shape}, n_classes={n_classes}")

    perch_class_mapped = PERCH_CLASS_MAPPED
    log_if_verbose(
        f"[info] Perch labels.csv: mapped_classes={int(perch_class_mapped.sum())}/{n_classes} "
        f"(unmapped classes use zero / family fallback Perch logits per probe config)"
    )

    log_if_verbose(f"[info] perch_terminate_in={PERCH_TERMINATE_SECONDS}s")
    # Resolve once; passed explicitly to all post-processing functions to avoid scattered CFG lookups.
    proto_tta_enabled: bool = bool(CFG.use_proto and CFG.proto.use_temporal_shift_tta)
    # Keep original settings for deterministic dynamic override under TTA.
    _base_use_temporal_prob_smooth = bool(CFG.use_temporal_prob_smooth)
    _base_smooth_family_alpha = dict(CFG.smooth_family_alpha)
    if proto_tta_enabled and _base_use_temporal_prob_smooth:
        alpha_scale = min(max(float(CFG.proto.smooth_alpha_scale_when_tta), 0.0), 1.0)
        CFG.smooth_family_alpha = {k: float(v) * alpha_scale for k, v in _base_smooth_family_alpha.items()}
        CFG.use_temporal_prob_smooth = alpha_scale > 0.0
        if CFG.use_temporal_prob_smooth:
            log_if_verbose(
                f"[post] Proto temporal-shift TTA enabled: keep temporal_prob_smooth "
                f"with alpha scale={alpha_scale:.3f}"
            )
        else:
            log_if_verbose(
                "[post] Proto temporal-shift TTA enabled: disable temporal_prob_smooth "
                "(smooth_alpha_scale_when_tta=0.0)"
            )
    use_smooth: bool = bool(CFG.use_temporal_prob_smooth)
    post_mul_mode: str = str(CFG.post_process_mul).strip().lower()
    use_post_mul: bool = post_mul_mode != "none"
    use_final_postprocess: bool = use_smooth or use_post_mul

    tr_meta_path = resolve_cache_file([DATA_CACHE_DIR / "soundscapes_meta.parquet"], "train meta parquet")
    tr_npz_path = resolve_cache_file([DATA_CACHE_DIR / "soundscapes_perch_cache.npz"], "train perch cache npz")

    # Site vocab from cached meta (train + nolabels) so local runs match Kaggle pretrain site_emb
    # even when train_soundscapes audio on disk is a partial subset.
    global_site_vocab = build_global_site_vocab_from_cache_meta(
        DATA_CACHE_DIR / "soundscapes_meta.parquet",
        DATA_CACHE_DIR / "nolabels_soundscapes_meta.parquet",
        log_fn=log_if_verbose,
    )

    tr_meta_base, tr_emb_base, tr_logits_base, tr_labels_base, tr_masks_base = load_perch_cache(tr_meta_path, tr_npz_path)
    # Optional in-memory manual slice overrides (no external revised CSV required).
    tr_labels_base, tr_masks_base = apply_manual_slice_overrides(
        tr_meta_base,
        tr_labels_base,
        tr_masks_base,
        primary_labels,
        CFG.revised_slice_overrides,
        update_y=bool(CFG.revised_slice_update_y),
        diagnostic=False, #COMPUTE_DIAGNOSTIC_AUC,
        log_fn=log_if_verbose,
    )
    class_group_ss_base = CLASS_GROUP_SS_BASE
    class_has_ss_train_label = CLASS_HAS_SS_TRAIN_LABEL
    class_meta_catalog = CLASS_META_CATALOG

    use_aug_for_proto = bool(CFG.aug.enabled and CFG.aug.use_for_proto)
    use_aug_for_probe = bool(CFG.aug.enabled and CFG.aug.use_for_cab)
    use_pseudo_for_proto = bool(CFG.pseudo.enabled and CFG.pseudo.use_for_proto)
    use_pseudo_for_probe = bool(CFG.pseudo.enabled and CFG.pseudo.use_for_cab)
    # Tracks probe-branch rows that originate from appended pseudo CSV (window-aligned tr_emb_probe order).
    probe_branch_pseudo_row_mask: np.ndarray | None = None

    # Resolve taxonomy family map early so family_te cache dimensions can be validated before training.
    n_families, class_to_family, _ = build_taxonomy_groups(taxonomy_df, primary_labels)
    if n_families <= 0 or len(class_to_family) != n_classes:
        raise ValueError(
            f"Invalid taxonomy groups: n_families={n_families}, class_to_family_len={len(class_to_family)}, "
            f"n_classes={n_classes}"
        )

    # CAB probe: load merged family_te rows when concat is needed or baseline fallback may use family mean.
    need_probe_family_te = bool(CFG.cab.use_perch_family_te) or bool(CFG.cab.fallback_perch_family_te)

    # Optional family-proxy Perch teacher rows (flat, aligned to tr_meta_base rows before AUG merge).
    proto_fmax_te_rows: np.ndarray | None = None
    proto_fmean_te_rows: np.ndarray | None = None
    proto_fmax_te_rows_base: np.ndarray | None = None
    proto_fmean_te_rows_base: np.ndarray | None = None
    if bool(CFG.proto.use_perch_family_te_head):
        proto_fmax_te_rows, proto_fmean_te_rows = load_family_te_from_merged_perch_cache(
            tr_npz_path,
            label="train_base",
        )
        # Keep immutable stage1 baseline TE rows (before aug/pseudo concatenation on proto branch).
        proto_fmax_te_rows_base = proto_fmax_te_rows
        proto_fmean_te_rows_base = proto_fmean_te_rows

    probe_fmax_te_rows: np.ndarray | None = None
    probe_fmean_te_rows: np.ndarray | None = None
    if need_probe_family_te:
        probe_fmax_te_rows, probe_fmean_te_rows = load_family_te_from_merged_perch_cache(
            tr_npz_path,
            label="probe_train_base",
        )

    # Start from the original train soundscapes cache and merge AUG per branch as configured.
    tr_meta_proto = tr_meta_base.copy()
    tr_emb_proto = tr_emb_base.copy()
    tr_logits_proto = tr_logits_base.copy()
    tr_labels_proto = tr_labels_base.copy()
    tr_masks_proto = tr_masks_base.copy()

    tr_meta_probe = tr_meta_base.copy()
    tr_emb_probe = tr_emb_base.copy()
    tr_logits_probe = tr_logits_base.copy()
    tr_labels_probe = tr_labels_base.copy()
    tr_masks_probe = tr_masks_base.copy()

    # No-label cache preload for pseudo training only (full cache; export subset is loaded at end).
    nl_meta_path = None
    nl_npz_path = None
    nl_meta = nl_emb = nl_logits = None
    if CFG.pseudo.enabled:
        nl_meta_path = resolve_cache_file(
            [DATA_CACHE_DIR / "nolabels_soundscapes_meta.parquet"],
            "nolabels meta parquet",
        )
        nl_npz_path = resolve_cache_file(
            [DATA_CACHE_DIR / "nolabels_soundscapes_perch_cache.npz"],
            "nolabels perch cache npz",
        )
        nl_meta, nl_emb, nl_logits, _nl_labels, _nl_masks = load_perch_cache(nl_meta_path, nl_npz_path)

        pseudo_cfg_proto = CFG.pseudo
        pseudo_cfg_probe = CFG.pseudo
        if use_pseudo_for_probe and bool(CFG.pseudo.probe_override_enabled):
            pseudo_cfg_probe = copy.deepcopy(CFG.pseudo)
            if int(CFG.pseudo.probe_pseudo_max_rows) > 0:
                pseudo_cfg_probe.pseudo_max_rows = int(CFG.pseudo.probe_pseudo_max_rows)
            if VERBOSE:
                log_if_verbose(
                    "[pseudo][probe_override] enabled: "
                    f"pseudo_max_rows={int(pseudo_cfg_probe.pseudo_max_rows)} "
                    f"(proto keeps {int(CFG.pseudo.pseudo_max_rows)})"
                )

        pseudo_proto_pack = None
        if use_pseudo_for_proto:
            pseudo_proto_pack = build_pseudo_training_rows(
                nl_meta=nl_meta,
                nl_emb=nl_emb,
                nl_logits=nl_logits,
                primary_labels=primary_labels,
                data_cache_dir=DATA_CACHE_DIR,
                pseudo_cfg=pseudo_cfg_proto,
                train_class_present=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
                log_fn=log_if_verbose,
            )
        pseudo_probe_pack = None
        if use_pseudo_for_probe:
            if use_pseudo_for_proto and pseudo_cfg_probe is pseudo_cfg_proto and pseudo_proto_pack is not None:
                pseudo_probe_pack = pseudo_proto_pack
            else:
                pseudo_probe_pack = build_pseudo_training_rows(
                    nl_meta=nl_meta,
                    nl_emb=nl_emb,
                    nl_logits=nl_logits,
                    primary_labels=primary_labels,
                    data_cache_dir=DATA_CACHE_DIR,
                    pseudo_cfg=pseudo_cfg_probe,
                    train_class_present=class_has_ss_train_label,
                    perch_class_mapped=perch_class_mapped,
                    log_fn=log_if_verbose,
                )

        need_pseudo_family_te = (
            (bool(CFG.proto.use_perch_family_te_head) and use_pseudo_for_proto)
            or (bool(need_probe_family_te) and use_pseudo_for_probe)
        )
        pseudo_fmax_te: np.ndarray | None = None
        pseudo_fmean_te: np.ndarray | None = None
        if need_pseudo_family_te:
            pseudo_fmax_te, pseudo_fmean_te = load_family_te_from_merged_perch_cache(
                nl_npz_path,
                label="pseudo_nolabels",
            )

        pseudo_meta_diag = None
        pseudo_labels_diag = None
        pseudo_masks_diag = None
        stage1_rows_diag = 0
        stage2_rows_diag = 0
        pseudo_cfg_diag = pseudo_cfg_proto

        if use_pseudo_for_proto and pseudo_proto_pack is not None:
            (
                pseudo_meta_proto,
                pseudo_emb_proto,
                pseudo_logits_proto,
                pseudo_labels_proto,
                pseudo_masks_proto,
                pseudo_keep_idx_proto,
                stage1_rows_proto,
                stage2_rows_proto,
            ) = pseudo_proto_pack
            tr_meta_proto = pd.concat([tr_meta_proto, pseudo_meta_proto], axis=0, ignore_index=True)
            tr_emb_proto = np.concatenate([tr_emb_proto, pseudo_emb_proto], axis=0)
            tr_logits_proto = np.concatenate([tr_logits_proto, pseudo_logits_proto], axis=0)
            tr_labels_proto = np.concatenate([tr_labels_proto, pseudo_labels_proto], axis=0)
            tr_masks_proto = np.concatenate([tr_masks_proto, pseudo_masks_proto], axis=0)
            if (
                bool(CFG.proto.use_perch_family_te_head)
                and pseudo_fmax_te is not None
                and pseudo_fmean_te is not None
            ):
                pseudo_fmax_kept_proto = pseudo_fmax_te[pseudo_keep_idx_proto].astype(np.float32)
                pseudo_fmean_kept_proto = pseudo_fmean_te[pseudo_keep_idx_proto].astype(np.float32)
                proto_fmax_te_rows = np.concatenate([proto_fmax_te_rows, pseudo_fmax_kept_proto], axis=0)
                proto_fmean_te_rows = np.concatenate([proto_fmean_te_rows, pseudo_fmean_kept_proto], axis=0)
            pseudo_meta_diag = pseudo_meta_proto
            pseudo_labels_diag = pseudo_labels_proto
            pseudo_masks_diag = pseudo_masks_proto
            stage1_rows_diag = int(stage1_rows_proto)
            stage2_rows_diag = int(stage2_rows_proto)
            pseudo_cfg_diag = pseudo_cfg_proto

        if use_pseudo_for_probe and pseudo_probe_pack is not None:
            (
                pseudo_meta_probe,
                pseudo_emb_probe,
                pseudo_logits_probe,
                pseudo_labels_probe,
                pseudo_masks_probe,
                pseudo_keep_idx_probe,
                stage1_rows_probe,
                stage2_rows_probe,
            ) = pseudo_probe_pack
            n_probe_rows_before_pseudo = int(tr_emb_probe.shape[0])
            tr_meta_probe = pd.concat([tr_meta_probe, pseudo_meta_probe], axis=0, ignore_index=True)
            tr_emb_probe = np.concatenate([tr_emb_probe, pseudo_emb_probe], axis=0)
            tr_logits_probe = np.concatenate([tr_logits_probe, pseudo_logits_probe], axis=0)
            tr_labels_probe = np.concatenate([tr_labels_probe, pseudo_labels_probe], axis=0)
            tr_masks_probe = np.concatenate(
                [tr_masks_probe, np.zeros_like(pseudo_masks_probe, dtype=np.float32)],
                axis=0,
            )
            if (
                need_probe_family_te
                and pseudo_fmax_te is not None
                and pseudo_fmean_te is not None
            ):
                pseudo_fmax_kept_probe = pseudo_fmax_te[pseudo_keep_idx_probe].astype(np.float32)
                pseudo_fmean_kept_probe = pseudo_fmean_te[pseudo_keep_idx_probe].astype(np.float32)
                probe_fmax_te_rows = np.concatenate([probe_fmax_te_rows, pseudo_fmax_kept_probe], axis=0)
                probe_fmean_te_rows = np.concatenate([probe_fmean_te_rows, pseudo_fmean_kept_probe], axis=0)
            probe_branch_pseudo_row_mask = np.concatenate(
                [
                    np.zeros(n_probe_rows_before_pseudo, dtype=bool),
                    np.ones(int(pseudo_emb_probe.shape[0]), dtype=bool),
                ],
                axis=0,
            )
            if pseudo_meta_diag is None:
                pseudo_meta_diag = pseudo_meta_probe
                pseudo_labels_diag = pseudo_labels_probe
                pseudo_masks_diag = pseudo_masks_probe
                stage1_rows_diag = int(stage1_rows_probe)
                stage2_rows_diag = int(stage2_rows_probe)
                pseudo_cfg_diag = pseudo_cfg_probe

        if pseudo_meta_diag is not None and pseudo_labels_diag is not None and pseudo_masks_diag is not None:
            log_pseudo_merge_diagnostics(
                tr_meta_base=tr_meta_base,
                tr_meta_proto=tr_meta_proto,
                tr_meta_probe=tr_meta_probe,
                pseudo_meta=pseudo_meta_diag,
                pseudo_labels=pseudo_labels_diag,
                pseudo_masks=pseudo_masks_diag,
                use_pseudo_for_proto=use_pseudo_for_proto,
                use_pseudo_for_probe=use_pseudo_for_probe,
                stage1_rows=stage1_rows_diag,
                stage2_rows=stage2_rows_diag,
                train_class_present_base=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
                pseudo_cfg=pseudo_cfg_diag,
                log_fn=log_if_verbose if VERBOSE else None,
            )

    # === Flat CAB probe OOF (CatBoost) ===
    # Canonical OOF fusion space = original train soundscapes rows (no AUG).
    train_pack = pack_by_file(
        tr_meta_base,
        tr_emb_base,
        tr_logits_base,
        tr_labels_base,
        tr_masks_base,
        n_windows=N_WINDOWS,
        year_base=YEAR_BASE,
        year_vocab_size=YEAR_VOCAB_SIZE,
        site_vocab=global_site_vocab,
    )
    train_pack_row_ids_flat = train_pack.row_ids_2d.reshape(-1)
    original_train_row_ids = tr_meta_base["row_id"].astype(str).to_numpy()

    oof_keep_train_row_mask_flat = np.ones(train_pack.row_ids_2d.size, dtype=bool)
    train_pack_probe = pack_by_file(
        tr_meta_probe,
        tr_emb_probe,
        tr_logits_probe,
        tr_labels_probe,
        tr_masks_probe,
        n_windows=N_WINDOWS,
        year_base=YEAR_BASE,
        year_vocab_size=YEAR_VOCAB_SIZE,
        site_vocab=global_site_vocab,
    )
    train_pack_proto = pack_by_file(
        tr_meta_proto,
        tr_emb_proto,
        tr_logits_proto,
        tr_labels_proto,
        tr_masks_proto,
        n_windows=N_WINDOWS,
        year_base=YEAR_BASE,
        year_vocab_size=YEAR_VOCAB_SIZE,
        site_vocab=global_site_vocab,
    )
    train_pack_proto_stage1 = train_pack

    proto_perch_family_te_teacher_3d: np.ndarray | None = None
    proto_perch_family_te_teacher_stage1_3d: np.ndarray | None = None
    if bool(CFG.proto.use_perch_family_te_head):
        proto_perch_family_te_teacher_3d = build_packed_perch_family_te_teacher(
            tr_meta_proto,
            proto_fmax_te_rows,
            proto_fmean_te_rows,
            str(CFG.proto.perch_family_te_agg),
            n_windows=N_WINDOWS,
        )
        if int(proto_perch_family_te_teacher_3d.shape[0]) != int(len(train_pack_proto.filenames)):
            raise ValueError(
                f"Packed family TE files {proto_perch_family_te_teacher_3d.shape[0]} "
                f"!= train_pack_proto files {len(train_pack_proto.filenames)}"
            )
        log_if_verbose(
            f"[info] perch family TE teacher: shape={proto_perch_family_te_teacher_3d.shape}, "
            f"agg={str(CFG.proto.perch_family_te_agg)}"
        )
        proto_perch_family_te_teacher_stage1_3d = build_packed_perch_family_te_teacher(
            tr_meta_base,
            proto_fmax_te_rows_base,
            proto_fmean_te_rows_base,
            str(CFG.proto.perch_family_te_agg),
            n_windows=N_WINDOWS,
        )
        if int(proto_perch_family_te_teacher_stage1_3d.shape[0]) != int(len(train_pack_proto_stage1.filenames)):
            raise ValueError(
                f"Packed stage1 family TE files {proto_perch_family_te_teacher_stage1_3d.shape[0]} "
                f"!= train_pack_proto_stage1 files {len(train_pack_proto_stage1.filenames)}"
            )
    probe_keep_original_mask_flat = build_original_train_row_mask(
        train_pack_probe.row_ids_2d.reshape(-1), original_train_row_ids
    )
    proto_keep_original_mask_flat = build_original_train_row_mask(
        train_pack_proto.row_ids_2d.reshape(-1), original_train_row_ids
    )
    proto_stage1_keep_original_mask_flat = build_original_train_row_mask(
        train_pack_proto_stage1.row_ids_2d.reshape(-1), original_train_row_ids
    )
    log_if_verbose(
        f"[aug] canonical rows={train_pack.row_ids_2d.size}, "
        f"probe_rows={train_pack_probe.row_ids_2d.size} (keep={int(probe_keep_original_mask_flat.sum())}), "
        f"proto_rows={train_pack_proto.row_ids_2d.size} (keep={int(proto_keep_original_mask_flat.sum())})"
    )
    
    # --- Taxonomy Family Maps (Required for ProtoSSM auxiliary loss) ---
    # class_to_family: list[int] maps each class index to a group index.
    # file_families: (N_files, n_families) multi-hot encoding for auxiliary BCE loss.
    file_families = build_file_family_multi_hot(train_pack_proto.labels, class_to_family, n_families)
    class_family_indices = class_to_family  # list[int], used as buffer in init_family_head
    log_if_verbose(f"[info] taxonomy auxiliary: n_families={n_families}, file_families={file_families.shape}")

    (
        flat_x,
        flat_y,
        flat_folds,
        is_trainable,
        all_masks,
        n_ss_rows,
        flat_perch_logits,
        flat_family_mean,
        flat_probe_pseudo_mask,
    ) = prepare_train_flat_data(
        tr_emb_probe,
        tr_labels_probe,
        tr_masks_probe,
        tr_logits_probe,
        primary_labels,
        cfg=CFG,
        data_cache_dir=DATA_CACHE_DIR,
        train_csv_path=BASE / "train.csv",
        seed=SEED,
        n_windows=N_WINDOWS,
        resolve_cache_file_fn=resolve_cache_file,
        list_group_oof_splits_fn=lambda pack, n_splits: list_group_oof_splits(
            pack, n_splits, cfg=CFG, log_fn=log_if_verbose
        ),
        train_pack=train_pack_probe,
        log_fn=log_if_verbose,
        tr_family_max_te=probe_fmax_te_rows,
        tr_family_mean_te=probe_fmean_te_rows,
        probe_branch_pseudo_row_mask=probe_branch_pseudo_row_mask,
    )
    
    # --- Per-model OOF tensors (CAB / SED ONNX) + ProtoSSM main trunk ---
    # Stage1/stage2 pseudo mix uses ``CFG.pseudo.two_stage_blend_space``.
    # Proto OOF is the only pre-topn main trunk; CAB and SED ONNX merge only after ``apply_final_postprocess`` (topn) in diagnostics / submit inference.

    # Distilled SED ONNX: load fold sessions whenever SED fusion mass can be > 0 so **submit inference**
    # can fuse SED (``COMPUTE_DIAGNOSTIC_AUC`` is False on quiet Kaggle reruns — OOF diagnostics still skip via
    # ``run_oof_diagnostic_pipeline`` early-return, but test-time ``_run_full_inference`` must keep SED enabled).
    sed_onnx_sessions: list | None = None
    if _stack_sed_weight_upper_bound() > 0.0:
        if not SED_ONNX_DIR.is_dir():
            log_if_verbose(f"[sed onnx] SED_ONNX_DIR not found ({SED_ONNX_DIR}); skip SED branch")
        else:
            onnx_paths_list = list_sed_fold_onnx_paths(SED_ONNX_DIR)
            if not onnx_paths_list:
                log_if_verbose(f"[sed onnx] no sed_fold*.onnx under {SED_ONNX_DIR}; skip SED branch")
            else:
                try:
                    sed_onnx_sessions = load_sed_onnx_inference_sessions(onnx_paths_list)
                    log_if_verbose(f"[sed onnx] loaded {len(sed_onnx_sessions)} ONNX sessions from {SED_ONNX_DIR}")
                except Exception as exc:
                    sed_onnx_sessions = None
                    log_if_verbose(f"[sed onnx] ONNX session init failed ({exc}); skip SED branch")

    # Prepare model oof predictions for ensembling
    model_oof_preds = {}

    probes_out = run_flat_probes_oof(
        flat_x,
        flat_y,
        flat_folds,
        is_trainable,
        all_masks,
        n_ss_rows,
        n_classes,
        flat_perch_logits,
        family_mean_aligned=flat_family_mean,
        perch_class_mapped=perch_class_mapped,
        class_to_family=class_to_family,
        n_families=n_families,
        pseudo_flat_mask=flat_probe_pseudo_mask,
        class_group_ss_base=class_group_ss_base,
    )
    cab_models = probes_out.get("cab", {}).get("models", [])
    cab_oof_probs = probes_out.get("cab", {}).get("oof_probs", None)
    n_ss_rows_base = train_pack.row_ids_2d.size
    n_ss_rows_probe = train_pack_probe.row_ids_2d.size
    if cab_oof_probs is not None:
        cab_ss_full = np.asarray(cab_oof_probs[:n_ss_rows_probe], dtype=np.float32)
        cab_sigma_oof = float(CFG.stack.cab_late_gaussian_sigma)
        if cab_sigma_oof > 0.0:
            from scipy.ndimage import gaussian_filter1d
            cab_ss_full_3d = cab_ss_full.reshape(train_pack_probe.labels.shape).astype(np.float32, copy=False)
            cab_ss_full = gaussian_filter1d(
                cab_ss_full_3d, sigma=cab_sigma_oof, axis=1, mode="nearest"
            ).astype(np.float32).reshape(-1, n_classes)
        cab_oof_probs = cab_ss_full
        cab_ss = cab_ss_full
        if use_aug_for_probe:
            cab_ss = cab_ss[probe_keep_original_mask_flat]
        model_oof_preds["cab"] = np.asarray(cab_ss[:n_ss_rows_base], dtype=np.float32)
    log_if_verbose(f"[info] train files={len(train_pack.filenames)}, emb_shape={train_pack.emb.shape}")

    # Keep site vocab sizes aligned with the pack used by each residual stage.
    # Using a smaller vocabulary than the actual pack would clamp unseen site IDs
    # to the last embedding index and can significantly hurt residual quality.
    n_sites_proto = int(train_pack_proto.site_ids.max()) + 1
    n_sites_stack = int(train_pack.site_ids.max()) + 1
    log_if_verbose(f"[residual] n_sites proto_pack={n_sites_proto}, stack_pack={n_sites_stack}")

    # --- ProtoSSM OOF Evaluation (Main 5-fold Training) ---
    models = []
    stage1_models: list[ProtoSSMv2] = []
    stage1_proto_probs_3d: np.ndarray | None = None
    # Stage1 OOF logits (mixed pseudo two-stage only); used when ``CFG.pseudo.two_stage_blend_space == "logit"``.
    stage1_proto_logits_3d: np.ndarray | None = None
    # Class weights computed from stage-1 OOF diagnostics (also exported as class_weight in pseudo CSV).
    # Kept for stage-2 pseudo training weighting and two-stage fusion.
    stage1_class_weights: np.ndarray | None = None
    # In-memory class weights from stage-2 (mixed-pack) Proto OOF sigmoid; for diagnostics / future training hooks.
    pseudo_stage2_class_weights: np.ndarray | None = None
    stage2_alpha_by_class: np.ndarray | None = None
    # Unreweighted group-alpha vector (A/B/C/D only) used by ratio mode denominator.
    stage2_group_alpha_base: np.ndarray | None = None
    # Final per-class stage2 blend share used by ratio mode (computed once during OOF and reused in inference).
    stage2_share_by_class: np.ndarray | None = None
    pseudo_weight_diag_df: pd.DataFrame | None = None
    pseudo_weight_diag_path: Path | None = None
    stage1_proto_oof_aligned_2d: np.ndarray | None = None
    stage2_proto_oof_aligned_2d: np.ndarray | None = None
    res_models: list[ResidualSSM] = []
    res_cfg = CFG.residual_ssm
    per_class_temperatures: np.ndarray | None = None
    if bool(CFG.per_taxon_temperatures):
        per_class_temperatures = build_per_taxon_temperature_vector(
            list(primary_labels),
            taxonomy_df,
            cfg=CFG,
        )
        if VERBOSE and per_class_temperatures is not None:
            log_if_verbose(
                "[per_taxon_temperatures] enabled (hook after ResidualSSM in current pipeline): "
                f"texture_taxa={list(CFG.per_taxon_texture_taxa)} "
                f"texture_T={CFG.per_taxon_texture_temperature} "
                f"non_texture_T={CFG.per_taxon_non_texture_temperature}"
            )
    rng_state = {}
    _res_fold_best_losses_post: list[float] = []

    # class_group_ss_base / class_has_ss_train_label frozen above; reuse for all A/B/C/D diagnostics and fusion.
    stack_rank_power_mask, stack_rank_power_stats = _build_stack_rank_power_mask(
        cfg=CFG,
        primary_labels=list(primary_labels),
        taxonomy_df=taxonomy_df,
        train_class_present=class_has_ss_train_label,
        perch_class_mapped=perch_class_mapped,
    )
    if VERBOSE and int(stack_rank_power_stats["token_count"]) > 0:
        log_if_verbose(
            "[fusion] rank_power_classes resolved: "
            f"tokens={stack_rank_power_stats['token_count']} "
            f"selected={stack_rank_power_stats['selected_total']} "
            f"(group={stack_rank_power_stats['group_matched']}, "
            f"family={stack_rank_power_stats['family_matched']}, "
            f"class={stack_rank_power_stats['class_matched']})"
        )

    if CFG.use_proto:
        pseudo_two_stage_active = bool(CFG.pseudo.enabled and CFG.pseudo.use_for_proto)
        cfg_proto_mixed = _build_cfg_for_mixed_pseudo_proto(CFG)
        # Stage2 (or single-pass proto OOF) uses cfg_proto_mixed.proto (pseudo.proto_override when two-stage).
        pseudo_pretrain_state_stage2 = resolve_pseudo_pretrain_state_dict(
            DATA_CACHE_DIR, cfg_proto_mixed.proto
        )
        log_if_verbose("Training ProtoSSM v2 (5-fold CV)...")
        if pseudo_two_stage_active:
            log_if_verbose("[pseudo two-stage] stage1: train Proto on original labeled pack only")
            pseudo_pretrain_state_stage1 = resolve_pseudo_pretrain_state_dict(
                DATA_CACHE_DIR, CFG.proto
            )
            stage1_file_families = build_file_family_multi_hot(train_pack_proto_stage1.labels, class_to_family, n_families)
            oof_logits_stage1_3d, stage1_models = proto_run_oof_5fold(
                train_pack_proto_stage1,
                n_classes=n_classes,
                cfg=CFG,
                n_windows=N_WINDOWS,
                year_vocab_size=YEAR_VOCAB_SIZE,
                device=DEVICE,
                compute_diagnostic_auc=COMPUTE_DIAGNOSTIC_AUC,
                seed=SEED,
                original_train_row_ids=original_train_row_ids,
                list_group_oof_splits_fn=lambda pack, n_splits: list_group_oof_splits(
                    pack, n_splits, cfg=CFG, log_fn=log_if_verbose
                ),
                subset_pack_fn=subset_pack,
                macro_mask_fast_auc_fn=macro_mask_fast_auc,
                log_if_verbose_fn=log_if_verbose,
                n_sites=len(global_site_vocab),
                class_to_family=class_family_indices,
                n_families=n_families,
                file_families=stage1_file_families,
                perch_class_mapped=perch_class_mapped,
                perch_family_te_teacher=proto_perch_family_te_teacher_stage1_3d,
                pseudo_class_weights=None,
                pseudo_pretrain_state=pseudo_pretrain_state_stage1,
            )
            rng_state = capture_rng_state()
            stage1_proto_logits_3d = np.clip(
                np.asarray(oof_logits_stage1_3d, dtype=np.float32), -50.0, 50.0
            ).astype(np.float32, copy=False)
            stage1_proto_probs_3d = (1.0 / (1.0 + np.exp(-np.clip(oof_logits_stage1_3d, -50.0, 50.0)))).astype(np.float32)
            stage1_class_weights, stage2_w_df = _build_two_stage_class_weights(
                cfg=CFG,
                primary_labels=primary_labels,
                oof_probs_3d=stage1_proto_probs_3d,
                labels_3d=train_pack_proto_stage1.labels,
                masks_3d=train_pack_proto_stage1.masks,
                train_class_present=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
            )
            stage2_alpha_by_class = _build_group_alpha_vector(
                cfg=CFG,
                n_classes=n_classes,
                primary_labels=primary_labels,
                train_class_present=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
            )
            stage2_group_alpha_base = np.asarray(stage2_alpha_by_class, dtype=np.float32).copy()
            if CFG.pseudo.alpha_mul_class_weight:
                alpha_class_weight = np.asarray(stage1_class_weights, dtype=np.float32)
                alpha_weight_mode = "direct"
                if CFG.pseudo.alpha_inverse_class_weight:
                    alpha_class_weight = (
                        float(CFG.pseudo.weight_min)
                        + float(CFG.pseudo.weight_max)
                        - alpha_class_weight
                    ).astype(np.float32)
                    alpha_weight_mode = "inverse"
                stage2_alpha_by_class = np.clip(
                    np.asarray(stage2_alpha_by_class, dtype=np.float32)
                    * alpha_class_weight,
                    0.0,
                    1.0,
                ).astype(np.float32)
                log_grouped_value_stats(
                    compute_diagnostic_auc=COMPUTE_DIAGNOSTIC_AUC,
                    values=stage2_alpha_by_class,
                    train_class_present=class_has_ss_train_label,
                    perch_class_mapped=perch_class_mapped,
                    prefix=f"[pseudo two-stage] alpha reweighted by class_weight mode={alpha_weight_mode} (grouped): ",
                    log_fn=log_if_verbose,
                )
            # Merged stage1+stage2 weight CSV is written after mixed-pack OOF exists (see raw_proto_probs_3d below).
            log_if_verbose("[pseudo two-stage] stage2: train Proto on mixed (real+pseudo) pack")

        # run_oof_5fold returns (oof_logits_3d, model_list)
        oof_logits_3d, models = proto_run_oof_5fold(
            train_pack_proto,
            n_classes=n_classes,
            cfg=cfg_proto_mixed,
            n_windows=N_WINDOWS,
            year_vocab_size=YEAR_VOCAB_SIZE,
            device=DEVICE,
            compute_diagnostic_auc=COMPUTE_DIAGNOSTIC_AUC,
            seed=SEED,
            original_train_row_ids=original_train_row_ids,
            list_group_oof_splits_fn=lambda pack, n_splits: list_group_oof_splits(
                pack, n_splits, cfg=CFG, log_fn=log_if_verbose
            ),
            subset_pack_fn=subset_pack,
            macro_mask_fast_auc_fn=macro_mask_fast_auc,
            log_if_verbose_fn=log_if_verbose,
            n_sites=len(global_site_vocab),
            class_to_family=class_family_indices,
            n_families=n_families,
            file_families=file_families,
            perch_class_mapped=perch_class_mapped,
            perch_family_te_teacher=proto_perch_family_te_teacher_3d,
            pseudo_class_weights=stage1_class_weights,
            pseudo_pretrain_state=pseudo_pretrain_state_stage2,
        )
        if COMPUTE_DIAGNOSTIC_AUC:
            log_proto_group_sim_alpha_means(
                models,
                train_pack_proto,
                class_has_ss_train_label,
                perch_class_mapped,
                cfg=cfg_proto_mixed,
                device=DEVICE,
                year_vocab_size=YEAR_VOCAB_SIZE,
                list_group_oof_splits_fn=lambda pack, n_splits: list_group_oof_splits(
                    pack, n_splits, cfg=CFG, log_fn=log_if_verbose
                ),
                log_fn=log_if_verbose,
                perch_family_te_teacher=proto_perch_family_te_teacher_3d,
            )
        # Note: Proto OOF temporal-shift TTA is now applied inside proto_run_oof_5fold,
        # at each fold's validation prediction step (no external OOF rebuild).
        # ResidualSSM is not applied here; it fits on the packed Proto trunk OOF (see trunk ``fused_3d`` below).
        # Proto OOF tensors use probability space; stage1/stage2 mix follows ``CFG.pseudo.two_stage_blend_space``.
        if rng_state and rng_state != {}:
            restore_rng_state(rng_state)

        raw_proto_probs_3d = (1.0 / (1.0 + np.exp(-np.clip(oof_logits_3d, -50.0, 50.0)))).astype(np.float32)
        # Mixed-pack (stage-2) OOF: same weight recipe as stage-1 row, for merged CSV and ``pseudo_stage2_class_weights``.
        if pseudo_two_stage_active:
            pseudo_stage2_class_weights, pseudo_stage2_w_df = _build_two_stage_class_weights(
                cfg=CFG,
                primary_labels=primary_labels,
                oof_probs_3d=raw_proto_probs_3d,
                labels_3d=train_pack_proto.labels,
                masks_3d=train_pack_proto.masks,
                train_class_present=class_has_ss_train_label,
                perch_class_mapped=perch_class_mapped,
                diag_style="stage2",
            )
            if COMPUTE_DIAGNOSTIC_AUC:
                _merge_cols = [
                    "class_idx",
                    "stage2_auc",
                    "mean_prob2",
                    "proxy02",
                    "score02",
                    "class_weight2",
                ]
                merged_pseudo_w_df = stage2_w_df.merge(
                    pseudo_stage2_w_df[_merge_cols],
                    on="class_idx",
                    how="left",
                )
                pseudo_weight_diag_df = merged_pseudo_w_df
                pseudo_weight_diag_path = OUTPUT_DIR / str(CFG.pseudo.weight_csv_name)
                pseudo_weight_diag_df.to_csv(pseudo_weight_diag_path, index=False)
                log_if_verbose(
                    f"[pseudo two-stage] merged pseudo class-weight diagnostics (stage1+stage2 columns): {pseudo_weight_diag_path}"
                )
        proto_stack_probs_3d = raw_proto_probs_3d.copy()
        proto_ss = proto_stack_probs_3d.reshape(-1, n_classes)

        canonical_row_ids = train_pack_row_ids_flat
        if CFG.pseudo.enabled or use_aug_for_proto:
            # Keep original behavior when pseudo or AUG is enabled:
            # keep only original strong-label rows.
            proto_ss = proto_ss[proto_keep_original_mask_flat].astype(np.float32, copy=False)
            
        if pseudo_two_stage_active and stage1_proto_probs_3d is not None and stage2_alpha_by_class is not None:
            two_stage_space = str(CFG.pseudo.two_stage_blend_space).strip().lower()
            if two_stage_space not in ("prob", "logit"):
                raise ValueError(
                    "CFG.pseudo.two_stage_blend_space must be 'prob' or 'logit' "
                    f"(got {CFG.pseudo.two_stage_blend_space!r})"
                )
            if two_stage_space == "logit" and stage1_proto_logits_3d is None:
                raise RuntimeError("[pseudo two-stage] two_stage_blend_space=logit requires stage1_proto_logits_3d")

            stage1_row_ids = train_pack_proto_stage1.row_ids_2d.reshape(-1)[proto_stage1_keep_original_mask_flat]
            stage2_row_ids = canonical_row_ids
            idx_s1 = pd.Index(stage1_row_ids).get_indexer(canonical_row_ids)
            idx_s2 = pd.Index(stage2_row_ids).get_indexer(canonical_row_ids)

            # Align stage1/stage2 in the blend space (prob or logit). Stage2 uses mixed-pack OOF logits/probs.
            if two_stage_space == "prob":
                stage2_ss = raw_proto_probs_3d.reshape(-1, n_classes).astype(np.float32)
                stage2_ss = stage2_ss[proto_keep_original_mask_flat].astype(np.float32, copy=False)
                stage1_ss = stage1_proto_probs_3d.reshape(-1, n_classes).astype(np.float32)
                stage1_ss = stage1_ss[proto_stage1_keep_original_mask_flat]
                stage1_aligned = stage1_ss[idx_s1]
            else:
                stage2_ss = np.clip(
                    np.asarray(oof_logits_3d, dtype=np.float32).reshape(-1, n_classes), -50.0, 50.0
                ).astype(np.float32, copy=False)
                stage2_ss = stage2_ss[proto_keep_original_mask_flat].astype(np.float32, copy=False)
                stage1_ss = np.clip(
                    np.asarray(stage1_proto_logits_3d, dtype=np.float32).reshape(-1, n_classes),
                    -50.0,
                    50.0,
                ).astype(np.float32, copy=False)
                stage1_ss = stage1_ss[proto_stage1_keep_original_mask_flat]
                stage1_aligned = stage1_ss[idx_s1]

            stage2_aligned = stage2_ss[idx_s2]
            if two_stage_space == "logit":
                stage1_proto_oof_aligned_2d = (
                    1.0 / (1.0 + np.exp(-np.clip(stage1_aligned, -50.0, 50.0)))
                ).astype(np.float32, copy=False)
                stage2_proto_oof_aligned_2d = (
                    1.0 / (1.0 + np.exp(-np.clip(stage2_aligned, -50.0, 50.0)))
                ).astype(np.float32, copy=False)
            else:
                stage1_proto_oof_aligned_2d = stage1_aligned.astype(np.float32, copy=False)
                stage2_proto_oof_aligned_2d = stage2_aligned.astype(np.float32, copy=False)
            if stage1_aligned.shape[0] == stage2_aligned.shape[0]:
                # Two-stage alpha/ratio mix uses blend_a/blend_b. For logit space, optional per-class RMS alignment
                # divides each branch by its sigma along aligned rows before blending.
                sigma_logit_rms_s1: np.ndarray | None = None
                sigma_logit_rms_s2: np.ndarray | None = None
                logit_rms_active = False
                if (
                    bool(CFG.pseudo.two_stage_logit_rms_align)
                    and two_stage_space != "logit"
                ):
                    log_if_verbose(
                        "[pseudo two-stage] two_stage_logit_rms_align=True ignored because two_stage_blend_space is not "
                        f"'logit' (got {two_stage_space!r})"
                    )
                blend_a = stage1_aligned.astype(np.float32, copy=False)
                blend_b = stage2_aligned.astype(np.float32, copy=False)
                if two_stage_space == "logit" and bool(CFG.pseudo.two_stage_logit_rms_align):
                    eps_rms = float(CFG.pseudo.two_stage_logit_rms_eps)
                    sigma_logit_rms_s1 = _two_stage_logit_rms_sigma_per_class(
                        stage1_aligned, eps=eps_rms
                    )
                    sigma_logit_rms_s2 = _two_stage_logit_rms_sigma_per_class(
                        stage2_aligned, eps=eps_rms
                    )
                    blend_a = stage1_aligned / sigma_logit_rms_s1.reshape(1, -1)
                    blend_b = stage2_aligned / sigma_logit_rms_s2.reshape(1, -1)
                    logit_rms_active = True
                    _TWO_STAGE_LOGIT_RMS_SIGMA_STAGE1 = np.asarray(sigma_logit_rms_s1, dtype=np.float32).copy()
                    _TWO_STAGE_LOGIT_RMS_SIGMA_STAGE2 = np.asarray(sigma_logit_rms_s2, dtype=np.float32).copy()
                    _mean_var_s1 = float(np.mean(np.square(np.asarray(sigma_logit_rms_s1, dtype=np.float64))))
                    _mean_var_s2 = float(np.mean(np.square(np.asarray(sigma_logit_rms_s2, dtype=np.float64))))
                    log_if_verbose(
                        "[pseudo two-stage] logit RMS/std alignment: "
                        f"stage1 mean_sigma={float(np.mean(sigma_logit_rms_s1)):.4f} mean_var={_mean_var_s1:.6f} | "
                        f"stage2 mean_sigma={float(np.mean(sigma_logit_rms_s2)):.4f} mean_var={_mean_var_s2:.6f} | "
                        f"rescale_ref={str(CFG.pseudo.two_stage_logit_rms_rescale_ref)!r}"
                    )
                proto_ss, stage2_share_by_class, _mode_std_unused, blend_core = (
                    _proto_pseudo_two_stage_blend_rows_to_sigmoid_probs(
                        cfg=CFG,
                        blend_a=blend_a,
                        blend_b=blend_b,
                        stage1_aligned_for_initial_prob_core=stage1_aligned,
                        two_stage_space=two_stage_space,
                        logit_rms_active=logit_rms_active,
                        sigma_logit_rms_s1=sigma_logit_rms_s1,
                        sigma_logit_rms_s2=sigma_logit_rms_s2,
                        pseudo_stage2_class_weights=pseudo_stage2_class_weights,
                        stage2_group_alpha_base=stage2_group_alpha_base,
                        stage1_class_weights=stage1_class_weights,
                        stage2_alpha_by_class=np.asarray(stage2_alpha_by_class, dtype=np.float32),
                        class_has_ss_train_label=class_has_ss_train_label,
                        perch_class_mapped=perch_class_mapped,
                        compute_ratio_group_logs=bool(COMPUTE_DIAGNOSTIC_AUC),
                        log_if_verbose_fn=log_if_verbose,
                    )
                )
                if (
                    COMPUTE_DIAGNOSTIC_AUC
                    and pseudo_weight_diag_df is not None
                    and pseudo_weight_diag_path is not None
                    and stage2_share_by_class is not None
                ):
                    # Keep stage2_share as the last column in exported pseudo weight diagnostics.
                    pseudo_weight_diag_df = pseudo_weight_diag_df.drop(columns=["stage2_share"], errors="ignore")
                    pseudo_weight_diag_df["stage2_share"] = np.asarray(stage2_share_by_class, dtype=np.float32)
                    pseudo_weight_diag_df.to_csv(pseudo_weight_diag_path, index=False)
                if COMPUTE_DIAGNOSTIC_AUC:
                    blend_probs_for_auc = (
                        1.0 / (1.0 + np.exp(-np.clip(blend_core, -50.0, 50.0)))
                        if two_stage_space == "logit"
                        else blend_core.astype(np.float32, copy=False)
                    )
                    blend_macro_auc = macro_mask_fast_auc(
                        train_pack.labels.reshape(-1, n_classes),
                        blend_probs_for_auc.astype(np.float32, copy=False),
                        train_pack.masks.reshape(-1).astype(np.float32),
                    )
                    log_if_verbose(
                        f"[pseudo two-stage] blended proto macro_auc={blend_macro_auc:.4f} "
                        f"(two_stage_blend_space={two_stage_space!r})"
                    )
            else:
                log_if_verbose(
                    f"[pseudo two-stage] skip OOF blend: stage1_rows={stage1_aligned.shape[0]} "
                    f"!= stage2_rows={stage2_aligned.shape[0]}"
                )
        # Pack Proto trunk probabilities (pseudo two-stage blend already folded into proto_ss).
        proto_stack_probs_3d = np.clip(
            proto_ss.reshape(-1, N_WINDOWS, n_classes),
            1e-7,
            1.0 - 1e-7,
        ).astype(np.float32)
        proto_stack_probs_3d = np.clip(proto_stack_probs_3d, 1e-7, 1.0 - 1e-7).astype(np.float32, copy=False)
        proto_ss = proto_stack_probs_3d.reshape(-1, n_classes).astype(np.float32)
        model_oof_preds["proto"] = proto_ss[:n_ss_rows_base]

    # Per-class CatBoost fusion mass (A/B/C/D group weights). Used again at test inference via closure.
    # Stack snapshot CSV (``CFG.stack.stack_fusion_weights_csv``): config masses, ``rank_power_selected``, rank-power alphas.
    stack_cab_mass_per_class: np.ndarray | None = None
    cab_fold_support_export = np.full((n_classes,), -1, dtype=np.int32)
    if bool(CFG.cab.enabled) and ("cab" in model_oof_preds):
        cab_fold_support = np.zeros((n_classes,), dtype=np.int32)
        stack_cab_mass_per_class = build_stack_cab_mass_vector(
            cfg=CFG,
            primary_labels=list(primary_labels),
            train_class_present=class_has_ss_train_label,
            perch_class_mapped=perch_class_mapped,
            taxonomy_df=taxonomy_df,
        )
        cab_models_list = probes_out.get("cab", {}).get("models", [])
        for item in cab_models_list:
            if isinstance(item, tuple) and len(item) >= 4:
                cols_i = np.asarray(item[3], dtype=np.int32).reshape(-1)
                cols_i = cols_i[(cols_i >= 0) & (cols_i < n_classes)]
                if cols_i.size > 0:
                    cab_fold_support[cols_i] += 1
        sf_mode = str(CFG.stack.cab_single_fold_mode).strip().lower()
        if sf_mode == "exclude":
            n_fold_total = int(CFG.oof_n_splits)
            incomplete_fold_mask = (cab_fold_support < n_fold_total)
            stack_cab_mass_per_class[incomplete_fold_mask] = 0.0
            if VERBOSE:
                log_if_verbose(
                    f"[fusion] cab exclude mode: require {n_fold_total}/{n_fold_total} fold support, "
                    f"excluded_classes={int(np.sum(incomplete_fold_mask))}"
                )
        elif sf_mode not in ("off", "class_mean"):
            log_if_verbose(f"[fusion] unknown cab_single_fold_mode={sf_mode!r}; fallback to 'off'")
        cab_fold_support_export = np.asarray(cab_fold_support, dtype=np.int32).copy()

    n_trunk_flat = int(train_pack.labels.reshape(-1, n_classes).shape[0])
    if "proto" in model_oof_preds:
        trunk_oof_flat = np.asarray(model_oof_preds["proto"], dtype=np.float32).reshape(-1, n_classes)
        if int(trunk_oof_flat.shape[0]) != n_trunk_flat:
            raise ValueError(
                "[trunk oof] proto row count mismatch vs train_pack.labels flat "
                f"(proto={trunk_oof_flat.shape[0]}, pack={n_trunk_flat})"
            )
    else:
        log_if_verbose(
            "[trunk oof] no proto OOF in model_oof_preds; using Perch sigmoid trunk "
            "(same trunk definition as inference fallback when ProtoSSM is disabled)"
        )
        trunk_oof_flat = (
            1.0 / (1.0 + np.exp(-np.clip(train_pack.logits.reshape(-1, n_classes), -50.0, 50.0)))
        ).astype(np.float32, copy=False)
    # Name ``fused_3d`` kept for ``run_oof_diagnostic_pipeline``; tensor is Proto trunk probs only (pre topn / pre post-topn auxiliary fusion).
    fused_3d = trunk_oof_flat.reshape(-1, N_WINDOWS, n_classes).astype(np.float32, copy=False)

    # Optional ResidualSSM on Proto trunk OOF after pseudo two-stage blend is folded into the packed 3D tensor.
    if bool(CFG.use_proto) and bool(res_cfg.enabled):
        stacked_oof_logits_3d = (
            np.log(np.clip(fused_3d, 1e-7, 1.0 - 1e-7)) - np.log(np.clip(1.0 - fused_3d, 1e-7, 1.0 - 1e-7))
        ).astype(np.float32)

        res_models, _res_fold_best_losses_post = proto_train_residual_ssm_models(
            train_pack,
            stacked_oof_logits_3d.astype(np.float32),
            cfg=CFG,
            device=DEVICE,
            n_windows=N_WINDOWS,
            blend_w=1.0,
            n_sites=n_sites_stack,
            n_classes=n_classes,
            list_group_oof_splits_fn=lambda pack, n_splits: list_group_oof_splits(
                pack, n_splits, cfg=CFG, log_fn=log_if_verbose
            ),
            log_if_verbose_fn=log_if_verbose,
        )
        oof_final_probs = proto_apply_residual_ssm_probs_oof(
            train_pack,
            stacked_oof_logits_3d.astype(np.float32),
            res_models,
            device=DEVICE,
            correction_weight=res_cfg.correction_weight,
            list_group_oof_splits_fn=lambda pack, n_splits: list_group_oof_splits(
                pack, n_splits, cfg=CFG, log_fn=log_if_verbose
            ),
        ).astype(np.float32)
        # PIPELINE_HOOK: per-taxon temperature; currently immediately after ResidualSSM (notebook-aligned).
        oof_final_probs = apply_per_taxon_temperature_probs_3d(
            oof_final_probs, per_class_temperatures
        ).astype(np.float32)
    else:
        # Final OOF output is the active trunk unless ResidualSSM is enabled.
        # Temporal post-process is intentionally deferred to final inference export only.
        oof_final_probs = fused_3d.astype(np.float32)

    # PIPELINE_HOOK: SSM-space taxonomy smoothing — operates directly on ProtoSSM trunk
    # probabilities (same alpha parameters as submit-time tax_smoothing; no rank conversion).
    oof_final_probs_raw = oof_final_probs
    if bool(CFG.ssm_tax_smoothing):
        oof_final_probs = apply_tax_hierarchical_smoothing_probs_3d(
            oof_final_probs,
            primary_labels,
            taxonomy_df,
            genus_alpha=float(CFG.tax_smoothing_genus_alpha),
            class_alpha=float(CFG.tax_smoothing_class_alpha),
        ).astype(np.float32)

    eval_masks_3d = train_pack.masks

    # Main-path stack weights (RidgeCV + SED masses); independent of optional OOF diagnostics.
    ridgecv_sed_mass: dict[str, float] = {}
    ridgecv_log_lines: list[str] = []
    sed_oof_flat_probs: np.ndarray | None = None
    w_sed_cfg_max_main = stack_sed_fusion_mass_upper_bound(CFG)
    if sed_onnx_sessions is not None and w_sed_cfg_max_main > 1e-12:
        tax_smooth_fn_oof = None
        if bool(CFG.sed_tax_smoothing):
            def _tax_smooth_oof(p: np.ndarray) -> np.ndarray:
                p3 = p[np.newaxis, ...].copy()
                p3_smooth = apply_tax_hierarchical_smoothing_probs_3d(
                    p3,
                    primary_labels,
                    taxonomy_df,
                    genus_alpha=float(CFG.tax_smoothing_genus_alpha),
                    class_alpha=float(CFG.tax_smoothing_class_alpha),
                ).astype(np.float32)
                return p3_smooth[0]
            tax_smooth_fn_oof = _tax_smooth_oof

        sed_oof_flat_probs = build_sed_oof_probs_flat_for_train_pack(
            stack_includes_sed=True,
            sed_onnx_sessions=sed_onnx_sessions,
            train_pack=train_pack,
            train_soundscapes_root=BASE / "train_soundscapes",
            sc_cache_meta_path=DATA_CACHE_DIR / "sed_soundscape_cache_meta.csv",
            n_classes=n_classes,
            n_windows=N_WINDOWS,
            n_folds=int(CFG.oof_n_splits),
            log_fn=log_if_verbose,
            tax_smooth_fn=tax_smooth_fn_oof,
        )
    if CFG.stack.ridgecv_class and sed_oof_flat_probs is not None and CFG.stack.sed_enable:
        sed_oof_3d_raw = np.asarray(sed_oof_flat_probs, dtype=np.float32).reshape(train_pack.labels.shape)
        prob_stage3_inlet, sed_smooth_inlet = build_stack_fusion_inlet_probs_3d(
            oof_final_probs,
            sed_oof_3d_raw,
            cfg=CFG,
            primary_labels=list(primary_labels),
            taxonomy_df=taxonomy_df,
            masks_3d=eval_masks_3d,
            apply_cfg_temporal_prob_smooth_fn=apply_cfg_temporal_prob_smooth_3d,
        )
        ridgecv_sed_mass = fit_ridgecv_sed_mass_ssm_sed(
            cfg=CFG,
            train_pack=train_pack,
            prob_ssm_3d=prob_stage3_inlet,
            sed_probs_3d=sed_smooth_inlet,
            primary_labels=list(primary_labels),
            taxonomy_df=taxonomy_df,
            masks_3d=eval_masks_3d,
            log_fn=None,
            log_lines_out=ridgecv_log_lines,
            inlet_already_prepared=True,
        )
    sed_w_by_class_infer = build_sed_fusion_weight_vector(
        cfg=CFG,
        primary_labels=list(primary_labels),
        train_class_present=class_has_ss_train_label,
        perch_class_mapped=perch_class_mapped,
        taxonomy_df=taxonomy_df,
        ridgecv_sed_mass=ridgecv_sed_mass if ridgecv_sed_mass else None,
    )
    sed_w_max_infer = float(np.max(sed_w_by_class_infer))

    pseudo_iter_fusion_on = pseudo_iter_fusion_enabled(CFG)
    pseudo_iter_w_2d = np.zeros((4, n_classes), dtype=np.float32)
    n_sites_pseudo_iter = 0
    if pseudo_iter_fusion_on:
        if not PSEUDO_ITER_TRAIN_DIR.is_dir():
            log_if_verbose(
                f"[pseudo_iter infer] PSEUDO_ITER_TRAIN_DIR not found ({PSEUDO_ITER_TRAIN_DIR}); "
                "skip pseudo-iter rank fusion"
            )
            pseudo_iter_fusion_on = False
        else:
            n_sites_pseudo_iter = resolve_pseudo_iter_n_sites(global_site_vocab, train_pack)
            pseudo_iter_w_2d = build_pseudo_iter_class_weight_matrix(
                CFG,
                list(primary_labels),
                spearman_dir=PSEUDO_ITER_TRAIN_DIR,
                log_fn=log_if_verbose if VERBOSE else None,
            )
            mean_base_per_class = 1.0 - np.sum(pseudo_iter_w_2d, axis=0)
            log_if_verbose(
                f"[pseudo_iter infer] rank fusion enabled: "
                f"mean_stack_mass_per_class={float(np.mean(mean_base_per_class)):.4f} "
                f"mean_pseudo_mass_per_class={float(np.mean(np.sum(pseudo_iter_w_2d, axis=0))):.4f} "
                f"weights_dir={PSEUDO_ITER_TRAIN_DIR}"
            )

    def _pseudo_iter_fuse_oof_stack(stack_probs_3d: np.ndarray) -> np.ndarray:
        """Apply pseudo-iter rank fusion on OOF stack outlet (train_pack features)."""
        pseudo_probs_list = infer_pseudo_iter_probs_3d_list(
            train_pack,
            weights_dir=PSEUDO_ITER_TRAIN_DIR,
            weights_template=str(CFG.stack.pseudo_iter_weights_template),
            pseudo_w=pseudo_iter_w_2d,
            n_classes=n_classes,
            n_sites=n_sites_pseudo_iter,
            n_families=n_families,
            class_to_family=class_to_family,
            perch_class_mapped=perch_class_mapped,
            device=DEVICE,
            log_fn=log_if_verbose if VERBOSE else None,
        )
        if not any(p is not None for p in pseudo_probs_list):
            log_if_verbose("[pseudo_iter infer] OOF: no iter checkpoints loaded; stack unchanged")
            return stack_probs_3d
        return fuse_stack_with_pseudo_iter_rank(
            stack_probs_3d,
            pseudo_probs_list,
            pseudo_iter_w_2d,
            rank_eps=float(CFG.stack.rank_eps),
            cfg=CFG,
            primary_labels=list(primary_labels),
            row_ids_2d=train_pack.row_ids_2d,
            weights_dir=PSEUDO_ITER_TRAIN_DIR,
            data_cache_dir=DATA_CACHE_DIR,
            log_fn=log_if_verbose if VERBOSE else None,
        )

    pseudo_iter_fuse_oof_fn = _pseudo_iter_fuse_oof_stack if pseudo_iter_fusion_on else None

    if COMPUTE_DIAGNOSTIC_AUC:
        sed_oof_flat_probs = run_oof_diagnostic_pipeline(
            compute_diagnostic_auc=True,
            fused_3d=fused_3d,
            oof_final_probs=oof_final_probs,
            train_pack=train_pack,
            oof_keep_train_row_mask_flat=oof_keep_train_row_mask_flat,
            res_models=res_models,
            res_fold_best_losses_post=_res_fold_best_losses_post,
            n_classes=n_classes,
            primary_labels=primary_labels,
            model_oof_preds=model_oof_preds,
            class_group_ss_base=class_group_ss_base,
            class_meta_catalog=class_meta_catalog,
            perch_class_mapped=perch_class_mapped,
            taxonomy_df=taxonomy_df,
            base_dir=BASE,
            output_dir=OUTPUT_DIR,
            stage1_proto_oof_aligned_2d=stage1_proto_oof_aligned_2d,
            stage2_proto_oof_aligned_2d=stage2_proto_oof_aligned_2d,
            cab_oof_2d=(model_oof_preds.get("cab")[:n_ss_rows_base] if ("cab" in model_oof_preds) else None),
            oof_pre_tax_smooth=oof_final_probs_raw,
            cab_mass_per_class=stack_cab_mass_per_class,
            n_ss_rows_base=n_ss_rows_base,
            cfg=CFG,
            apply_cfg_temporal_prob_smooth_fn=apply_cfg_temporal_prob_smooth_3d,
            post_topn_fusion_with_events_fn=lambda *args, **kwargs: run_post_topn_fusion_with_events(
                *args,
                rank_power_mask=stack_rank_power_mask,
                **kwargs,
            ),
            list_group_oof_splits_fn=lambda pack, n_splits: list_group_oof_splits(
                pack, n_splits, cfg=CFG, log_fn=log_if_verbose
            ),
            w_sed_by_class=sed_w_by_class_infer,
            sed_oof_flat=sed_oof_flat_probs,
            rank_power_mask=stack_rank_power_mask,
            ridgecv_log_lines=ridgecv_log_lines if ridgecv_log_lines else None,
            pseudo_iter_fuse_after_stack_fn=pseudo_iter_fuse_oof_fn,
            log_fn=log_if_verbose,
        )

    # --- OOF Export Module: save per-model validation predictions in submission directory ---
    # Keep one CSV per model so we can compare model-level OOF quality without rerunning CV.
    oof_row_ids_flat = train_pack.row_ids_2d.reshape(-1)
    row_ids_keep = oof_row_ids_flat[oof_keep_train_row_mask_flat]
    oof_row_ids_probe_flat = train_pack_probe.row_ids_2d.reshape(-1)
    row_ids_probe_keep = oof_row_ids_probe_flat[probe_keep_original_mask_flat]
    oof_columns = sample_sub.columns[1:].tolist()

    def _save_model_oof_csv(
        model_name: str,
        preds_2d: np.ndarray,
        is_logit: bool = False,
        keep_mask: np.ndarray | None = None,
        row_ids: np.ndarray | None = None,
    ) -> None:
        """Save one model's OOF validation predictions to OUTPUT_DIR."""
        if preds_2d is None:
            return
        probs = preds_2d
        if is_logit:
            probs = 1.0 / (1.0 + np.exp(-np.clip(preds_2d, -50.0, 50.0)))
        keep_mask_eff = oof_keep_train_row_mask_flat if keep_mask is None else np.asarray(keep_mask, dtype=bool)
        row_ids_eff = row_ids_keep if row_ids is None else np.asarray(row_ids)
        probs_keep = probs[keep_mask_eff]
        model_df = pd.DataFrame(probs_keep.astype(np.float32), columns=oof_columns)
        model_df.insert(0, "row_id", row_ids_eff)
        model_oof_path = OUTPUT_DIR / f"oofcv5_{model_name}_predictions.csv"
        model_df.to_csv(model_oof_path, index=False)
        log_if_verbose(f"[info] Model OOF saved ({model_name}): {model_oof_path}")

    # Per-model OOF exports (aligned with training validation rows).
    _save_model_oof_csv("perch", train_pack.logits.reshape(-1, n_classes), is_logit=False)

    if CFG.pseudo.enabled and CFG.pseudo.use_for_proto:
        # Save two stage proto OOF predictions.
        if stage1_proto_oof_aligned_2d is not None:
            # Save stage1 canonical OOF predictions.
            _save_model_oof_csv("proto_stage1", stage1_proto_oof_aligned_2d, is_logit=False)
            # Save stage2 canonical OOF predictions.
            _save_model_oof_csv("proto_stage2", stage2_proto_oof_aligned_2d, is_logit=False)

    if "proto" in model_oof_preds:
        _save_model_oof_csv("proto", model_oof_preds["proto"].reshape(-1, n_classes), is_logit=False)
    if cab_oof_probs is not None:
        _save_model_oof_csv(
            "cab",
            cab_oof_probs[:n_ss_rows_probe].reshape(-1, n_classes),
            is_logit=False,
            keep_mask=probe_keep_original_mask_flat,
            row_ids=row_ids_probe_keep,
        )
    if sed_oof_flat_probs is not None:
        _save_model_oof_csv("sed", sed_oof_flat_probs, is_logit=False)

    class_meta_catalog.write_csv(OUTPUT_DIR / "oofcv5_class_meta.csv")
    log_if_verbose(f"[info] frozen class metadata saved: {OUTPUT_DIR / 'oofcv5_class_meta.csv'}")
    _write_stack_fusion_weights_csv(
        output_dir=OUTPUT_DIR,
        csv_basename=str(CFG.stack.stack_fusion_weights_csv).strip(),
        primary_labels=list(primary_labels),
        class_meta_catalog=class_meta_catalog,
        perch_class_mapped=perch_class_mapped,
        taxonomy_df=taxonomy_df,
        cfg=CFG,
        stack_cab_mass_per_class=stack_cab_mass_per_class,
        cab_fold_support=cab_fold_support_export,
        sed_w_by_class=sed_w_by_class_infer,
        ridgecv_sed_mass=ridgecv_sed_mass if ridgecv_sed_mass else None,
        cab_model_branch=("cab" in model_oof_preds),
        rank_power_mask=stack_rank_power_mask,
        log_fn=log_if_verbose,
    )

    def _run_full_inference(
        pack: PackedSet,
        *,
        sed_soundscape_dir: Path | None = None,
        infer_aux: dict | None = None,
        plain_prob_fusion: bool = False,
    ) -> np.ndarray:
        """Run Proto trunk (+ optional residuals), then post-topn CAB/SED branch fusion when enabled.

        When ``plain_prob_fusion`` is True (``DRYRUN_NOLABELS_CACHE`` pseudo export): Proto probabilities
        without TopN / temporal post-process / per-class stack weights; fixed
        ``NOLABELS_PSEUDO_PROTO_WEIGHT`` * P_proto + ``NOLABELS_PSEUDO_SED_WEIGHT`` * P_sed in probability space.

        PIPELINE_INVARIANT_SUBMIT_MATCH (do not regress):
            Must mirror ``diag_utils.run_oof_diagnostic_pipeline``: build trunk probabilities,
            ``apply_final_postprocess`` (temporal smooth + ``post_process_mul`` on Proto trunk),
            then fuse CAB (if any), then fuse distilled SED ONNX (if any), then ``power_alpha``,
            then optional ``rank_power_mul`` on the fused tensor (decoupled from trunk ``post_process_mul``).
            Never fuse CAB on a different trunk stage than OOF diagnostics — that desyncs LB from diagnostic AUC tables.

        infer_aux:
            Optional output bag used only when callers need post-fusion diagnostics tensors.
            When provided, stores ``proto_post_topn_3d`` (Proto trunk after ``apply_final_postprocess``, pre-stack fuse)
            and ``sed_probs_3d`` (distilled SED ONNX branch aligned to ``pack``, or ``None`` when unavailable).
        """
        n_p, nw, nc = pack.emb.shape[0], pack.emb.shape[1], n_classes
        proto_cfg_stage1 = CFG.proto
        proto_cfg_stage2 = cfg_proto_mixed.proto if CFG.use_proto else CFG.proto

        # 1. ProtoSSM Inference: mean over fold models (Stage1 two-stage path may use per-class fold masks).
        proto_z = None
        if CFG.use_proto and models:
            hour_t = torch.tensor(pack.hour_ids, dtype=torch.long, device=DEVICE)
            year_t = torch.tensor(pack.year_ids, dtype=torch.long, device=DEVICE).clamp(0, YEAR_VOCAB_SIZE - 1)
            ds_t = torch.tensor(pack.doy_sin, dtype=torch.float32, device=DEVICE)
            dc_t = torch.tensor(pack.doy_cos, dtype=torch.float32, device=DEVICE)
            emb_np = pack.emb.astype(np.float32, copy=False)
            log_np = pack.logits.astype(np.float32, copy=False)
            # Collect per-fold logits, then average across folds.
            def _infer_proto_logits_from_models(
                model_list: list[ProtoSSMv2],
                proto_cfg: type,
            ) -> np.ndarray:
                tta_shifts = tuple(int(s) for s in tuple(proto_cfg.temporal_shift_tta_shifts))
                use_proto_tta_local = bool(proto_cfg.use_temporal_shift_tta and len(tta_shifts) > 1)
                n_sites_trained = model_list[0].site_emb.num_embeddings
                site_t = torch.tensor(pack.site_ids, dtype=torch.long, device=DEVICE).clamp(0, n_sites_trained - 1)
                fold_logits_local = []
                for m in model_list:
                    shift_logits = []
                    shift_weights: list[float] = []
                    for shift in (tta_shifts if use_proto_tta_local else (0,)):
                        if shift == 0:
                            emb_in = emb_np
                            log_in = log_np
                            w_s = float(proto_cfg.temporal_shift_tta_weight_center)
                        else:
                            # Temporal-shift TTA on sequence axis (window dimension).
                            emb_in = np.roll(emb_np, shift=shift, axis=1)
                            log_in = np.roll(log_np, shift=shift, axis=1)
                            w_s = float(proto_cfg.temporal_shift_tta_weight_shifted)
                        emb_t = torch.tensor(emb_in, dtype=torch.float32, device=DEVICE)
                        log_t = torch.tensor(log_in, dtype=torch.float32, device=DEVICE)
                        with torch.no_grad():
                            sp, _, _ = m(emb_t, log_t, site_t, hour_t, year_t, ds_t, dc_t)
                        sp_np = sp.detach().cpu().numpy().astype(np.float32)
                        if shift != 0:
                            # Restore to original temporal alignment before averaging shifts.
                            sp_np = np.roll(sp_np, shift=-shift, axis=1)
                        shift_logits.append(sp_np)
                        shift_weights.append(max(w_s, 0.0))
                    if use_proto_tta_local:
                        w = np.asarray(shift_weights, dtype=np.float32)
                        if float(w.sum()) <= 0.0:
                            w = np.ones_like(w, dtype=np.float32)
                        w = w / w.sum()
                        fold_logits_local.append(
                            np.sum(np.stack(shift_logits, axis=0) * w[:, None, None, None], axis=0).astype(np.float32)
                        )
                    else:
                        fold_logits_local.append(shift_logits[0])
                fold_logits_arr = np.stack(fold_logits_local, axis=0)  # (F, N, W, C)
                out = fold_logits_arr.mean(axis=0).astype(np.float32)
                return np.clip(out, -50.0, 50.0).astype(np.float32)

            proto_z_stage2 = _infer_proto_logits_from_models(models, proto_cfg_stage2)
            proto_z = proto_z_stage2
            if pseudo_two_stage_active and stage1_models and stage2_alpha_by_class is not None:
                proto_z_stage1 = _infer_proto_logits_from_models(
                    stage1_models,
                    proto_cfg_stage1,
                )
                two_stage_space = str(CFG.pseudo.two_stage_blend_space).strip().lower()
                if two_stage_space not in ("prob", "logit"):
                    raise ValueError(
                        "CFG.pseudo.two_stage_blend_space must be 'prob' or 'logit' "
                        f"(got {CFG.pseudo.two_stage_blend_space!r})"
                    )
                pseudo_ensemble_mode = str(CFG.pseudo.pseudo_ensemble_mode).strip().lower()
                z1 = np.clip(proto_z_stage1.astype(np.float32), -50.0, 50.0)
                z2 = np.clip(proto_z_stage2.astype(np.float32), -50.0, 50.0)
                if two_stage_space == "logit":
                    za_infer = z1
                    zb_infer = z2
                    sig_infer1 = sig_infer2 = None
                    if bool(CFG.pseudo.two_stage_logit_rms_align):
                        sig_infer1 = _TWO_STAGE_LOGIT_RMS_SIGMA_STAGE1
                        sig_infer2 = _TWO_STAGE_LOGIT_RMS_SIGMA_STAGE2
                        nc_sig = int(z1.shape[-1])
                        if sig_infer1 is None or sig_infer2 is None:
                            log_if_verbose(
                                "[pseudo two-stage] inference: logit RMS align requested but OOF sigma cache is "
                                "None (train two-stage OOF in this run_main session first); blending raw logits"
                            )
                        elif int(sig_infer1.size) != nc_sig or int(sig_infer2.size) != nc_sig:
                            log_if_verbose(
                                f"[pseudo two-stage] inference: sigma length mismatch vs logits "
                                f"(sigma1={sig_infer1.size}, sigma2={sig_infer2.size}, n_classes={nc_sig}); "
                                "blending raw logits"
                            )
                            sig_infer1 = sig_infer2 = None
                        else:
                            za_infer = z1 / np.asarray(sig_infer1, dtype=np.float32).reshape(1, 1, -1)
                            zb_infer = z2 / np.asarray(sig_infer2, dtype=np.float32).reshape(1, 1, -1)
                    z_blend = za_infer.copy()
                    if pseudo_ensemble_mode == "ratio":
                        if stage2_share_by_class is None:
                            log_if_verbose(
                                "[pseudo two-stage] ratio blend requested in inference but cached stage2_share is missing; fallback to alpha mode"
                            )
                            pseudo_ensemble_mode = "alpha"
                        else:
                            stage2_share = np.asarray(stage2_share_by_class, dtype=np.float32).reshape(1, 1, -1)
                            z_blend = (1.0 - stage2_share) * za_infer + stage2_share * zb_infer
                            z_blend = np.clip(z_blend.astype(np.float32), -50.0, 50.0)
                            log_if_verbose(
                                f"[pseudo two-stage] blended proto inference by ratio mode (logit) "
                                f"(stage2_share_mean={float(np.mean(stage2_share)):.4f})"
                            )
                    if pseudo_ensemble_mode != "ratio":
                        alpha3 = np.asarray(stage2_alpha_by_class, dtype=np.float32).reshape(1, 1, -1)
                        z_blend = (1.0 - alpha3) * za_infer + alpha3 * zb_infer
                        z_blend = np.clip(z_blend.astype(np.float32), -50.0, 50.0)
                        log_if_verbose(
                            f"[pseudo two-stage] blended proto inference by group alpha (logit) "
                            f"(stage2_share_mean={float(np.mean(stage2_alpha_by_class)):.4f})"
                        )
                    if sig_infer1 is not None and sig_infer2 is not None:
                        z_blend = _two_stage_apply_logit_rms_post_rescale(
                            z_blend,
                            sigma_stage1=sig_infer1,
                            sigma_stage2=sig_infer2,
                            rescale_ref=str(CFG.pseudo.two_stage_logit_rms_rescale_ref),
                        )
                        z_blend = np.clip(np.asarray(z_blend, dtype=np.float32), -50.0, 50.0)
                    proto_z = z_blend.astype(np.float32, copy=False)
                else:
                    p1 = (1.0 / (1.0 + np.exp(-z1))).astype(np.float32)
                    p2 = (1.0 / (1.0 + np.exp(-z2))).astype(np.float32)
                    p_blend = np.clip(p1, 1e-7, 1.0 - 1e-7).astype(np.float32)
                    if pseudo_ensemble_mode == "ratio":
                        if stage2_share_by_class is None:
                            log_if_verbose(
                                "[pseudo two-stage] ratio blend requested in inference but cached stage2_share is missing; fallback to alpha mode"
                            )
                            pseudo_ensemble_mode = "alpha"
                        else:
                            stage2_share = np.asarray(stage2_share_by_class, dtype=np.float32).reshape(1, 1, -1)
                            p_blend = np.clip((1.0 - stage2_share) * p1 + stage2_share * p2, 1e-7, 1.0 - 1e-7).astype(np.float32)
                            log_if_verbose(
                                f"[pseudo two-stage] blended proto inference by ratio mode (prob) "
                                f"(stage2_share_mean={float(np.mean(stage2_share)):.4f})"
                            )
                    if pseudo_ensemble_mode != "ratio":
                        alpha3 = np.asarray(stage2_alpha_by_class, dtype=np.float32).reshape(1, 1, -1)
                        p_blend = np.clip((1.0 - alpha3) * p1 + alpha3 * p2, 1e-7, 1.0 - 1e-7).astype(np.float32)
                        log_if_verbose(
                            f"[pseudo two-stage] blended proto inference by group alpha (prob) "
                            f"(stage2_share_mean={float(np.mean(stage2_alpha_by_class)):.4f})"
                        )
                    proto_z = (np.log(p_blend) - np.log(1.0 - p_blend)).astype(np.float32)
            if bool(proto_cfg_stage2.use_temporal_shift_tta) and len(tuple(proto_cfg_stage2.temporal_shift_tta_shifts)) > 1:
                log_if_verbose(
                    f"[proto infer] temporal_shift_tta enabled, shifts={list(tuple(proto_cfg_stage2.temporal_shift_tta_shifts))}"
                )
        
        # 2. Base CAB probe predictions (skipped for plain pseudo-label probability export).
        m_inputs: dict[str, np.ndarray] = {}
        if not plain_prob_fusion:
            # Prepare flat features for probes (layout: [emb][perch?][family_te?][meta 5]; same as training).
            infer_fmax = infer_fmean = None
            _need_infer_family = bool(CFG.cab.use_perch_family_te) or bool(CFG.cab.fallback_perch_family_te)
            mode_fallback = str(CFG.cab.perch_family_te_extract_mode).strip().lower()
            if _need_infer_family:
                if getattr(pack, "family_max_te", None) is not None:
                    infer_fmax = pack.family_max_te.reshape(-1, pack.family_max_te.shape[-1]).astype(np.float32)
                if getattr(pack, "family_mean_te", None) is not None:
                    infer_fmean = pack.family_mean_te.reshape(-1, pack.family_mean_te.shape[-1]).astype(np.float32)
            # Baseline source follows mode; for "both", baseline explicitly uses mean branch.
            infer_fallback_family = (
                infer_fmean if mode_fallback in (FAMILY_TE_MODE_MEAN, FAMILY_TE_MODE_BOTH) else infer_fmax
            )
            p_x, _, _, _, _, _, p_perch_logits, p_family_mean = prepare_flat_data_soundscape(
                pack.emb.reshape(-1, pack.emb.shape[-1]),
                np.zeros((n_p * nw, nc)),  # dummy y
                np.ones((n_p * nw, 1)),  # dummy mask
                pack.logits.reshape(-1, nc),  # perch
                cfg=CFG,
                n_windows=N_WINDOWS,
                list_group_oof_splits_fn=lambda p, n_splits: list_group_oof_splits(
                    p, n_splits, cfg=CFG, log_fn=log_if_verbose
                ),
                train_pack=pack,
                build_folds=False,
                log_fn=log_if_verbose,
                tr_family_max_te=infer_fmax,
                tr_family_mean_te=infer_fallback_family,
            )

            # Extract Perch logits from p_x for baseline fallback.
            use_perch_logits = probe_use_perch_logits_effective(CFG)
            use_fam_te_inf = bool(CFG.cab.use_perch_family_te)
            # Family columns exist only when pack carries family rows (same as build_soundscape_probe_features).
            n_fam_cols_inf = int(n_families) if (use_fam_te_inf and infer_fmax is not None) else 0
            d_input = p_x.shape[1] - flat_probe_non_emb_dims(
                CFG,
                nc,
                use_perch_logits,
                perch_class_mapped,
                n_families,
                n_fam_cols=n_fam_cols_inf,
            )
            if d_input < 0:
                d_input = 0
            p_base_z = (
                np.asarray(p_perch_logits, dtype=np.float32).copy()
                if CFG.cab.fallback_perch_logits
                else np.zeros((n_p * nw, nc), dtype=np.float32)
            )
            if CFG.cab.fallback_perch_family_te and p_family_mean is not None:
                p_base_z = _apply_family_baseline_fallback_logits(
                    p_base_z,
                    p_family_mean,
                    train_class_present=class_has_ss_train_label,
                    perch_class_mapped=perch_class_mapped,
                    class_to_family=class_to_family,
                )

            # Per-class fold coverage: average CAB predictions across folds where that class head exists.
            cab_counts = np.zeros(nc, dtype=np.float32)

            if cab_models:
                if bool(CFG.cab.use_perch_teacher_targets) and bool(CFG.cab.use_perch_logits):
                    log_if_verbose(
                        "[infer][cab] use_perch_teacher_targets=True: Perch-logit columns are disabled in CAB features "
                        "features (effective use_perch_logits=False)."
                    )
                # Perch baseline slot for CAB lives in probability space (CatBoost predicts probabilities).
                cab_res = (1.0 / (1.0 + np.exp(-np.clip(p_base_z, -50.0, 50.0)))).astype(np.float32)
                cab_accum = np.zeros((n_p * nw, nc), dtype=np.float32)

                for sc_emb, pca, clf, cols in cab_models:
                    d_pca = pca.n_components_
                    # Step 1: Scale embeddings (float32)
                    x_emb_s = sc_emb.transform(np.nan_to_num(p_x[:, :d_input], nan=0.0)).astype(np.float32)
                    x_pca_emb = pca.transform(x_emb_s).astype(np.float32)
                    x_full_pca = np.concatenate([x_pca_emb, p_x[:, d_input:].astype(np.float32)], axis=1)

                    # Use shared CAB joint-head feature projection (``prepare_probe_features``).
                    x_feat_cab = prepare_probe_features(
                        x_full_pca,
                        d_pca=d_pca,
                        n_classes=nc,
                        cfg=CFG,
                        perch_class_mapped=perch_class_mapped,
                        n_families=n_families,
                    )

                    # IMPORTANT: Convert to DataFrame, handle NaNs, and cast categories for CAB inference
                    x_feat_cab_pd = pd.DataFrame(np.nan_to_num(x_feat_cab, nan=0.0)).fillna(0)
                    cab_use_meta_inf = CFG.cab.use_meta
                    n_cab_pl_inf = (
                        x_feat_cab.shape[1]
                        - d_pca
                        - n_fam_cols_inf
                        - (5 if cab_use_meta_inf else 0)
                        - (1 if CFG.cab.use_geo_distance_feature else 0)
                    )
                    n_cab_pl_inf = max(0, int(n_cab_pl_inf))
                    meta_start = d_pca + n_cab_pl_inf + n_fam_cols_inf
                    cat_indices_inf = (
                        [meta_start + 0, meta_start + 1, meta_start + 2] if cab_use_meta_inf else []
                    )
                    for idx in cat_indices_inf:
                        x_feat_cab_pd[idx] = x_feat_cab_pd[idx].round().astype(np.int32)

                    p = clf.predict(x_feat_cab_pd, prediction_type="Probability")
                    if p.ndim == 1:
                        p = p.reshape(-1, 1)
                    p = p.clip(1e-7, 1 - 1e-7)
                    z = p.astype(np.float32, copy=False)

                    cab_accum[:, cols] += z
                    cab_counts[cols] += 1

                for c_idx in range(nc):
                    if cab_counts[c_idx] > 0:
                        cab_res[:, c_idx] = cab_accum[:, c_idx] / cab_counts[c_idx]
                cab_sigma_inf = float(CFG.stack.cab_late_gaussian_sigma)
                if cab_sigma_inf > 0.0:
                    from scipy.ndimage import gaussian_filter1d

                    cab_res_3d = cab_res.reshape(n_p, nw, nc).astype(np.float32, copy=False)
                    cab_res = gaussian_filter1d(
                        cab_res_3d, sigma=cab_sigma_inf, axis=1, mode="nearest"
                    ).astype(np.float32).reshape(-1, nc)
                m_inputs["cab"] = cab_res

        # Distilled SED ONNX branch: fuse after ``apply_final_postprocess`` (topn stage) when enabled.
        # SED branch fusion must run whenever ONNX loaded and caller supplies audio directory (matches OOF semantics for w_sed).
        # Do **not** gate on COMPUTE_DIAGNOSTIC_AUC — that is False on competition submit and would zero out SED branch fusion.
        run_sed_onnx_infer = sed_onnx_sessions is not None and sed_soundscape_dir is not None
        if not plain_prob_fusion:
            run_sed_onnx_infer = run_sed_onnx_infer and sed_w_max_infer > 0.0

        w_sed_inf = sed_w_by_class_infer

        def _sed_infer_probs_3d() -> np.ndarray | None:
            """Load SED ONNX window probabilities reshaped as (files, windows, classes)."""
            
            tax_smooth_fn = None
            if bool(CFG.sed_tax_smoothing):
                def _tax_smooth(p: np.ndarray) -> np.ndarray:
                    p3 = p[np.newaxis, ...].copy()
                    p3_smooth = apply_tax_hierarchical_smoothing_probs_3d(
                        p3,
                        primary_labels,
                        taxonomy_df,
                        genus_alpha=float(CFG.tax_smoothing_genus_alpha),
                        class_alpha=float(CFG.tax_smoothing_class_alpha),
                    ).astype(np.float32)
                    return p3_smooth[0]
                tax_smooth_fn = _tax_smooth

            pre3 = getattr(pack, "sed_precomputed_probs_3d", None)
            if pre3 is not None:
                pq = np.asarray(pre3, dtype=np.float32)
                if pq.ndim == 3 and tuple(pq.shape) == (n_p, nw, nc):
                    if VERBOSE:
                        log_if_verbose("[sed onnx] using precomputed SED probs (Perch waveform; no second decode)")
                    return pq
                log_if_verbose(
                    f"[sed onnx] pack.sed_precomputed_probs_3d shape {pq.shape} != "
                    f"expected ({n_p}, {nw}, {nc}); falling back to disk path"
                )

            infer_ogg = pack_soundscape_filenames_to_ogg_paths(pack.filenames, sed_soundscape_dir)
            if not infer_ogg:
                return None
            sigma_sed = float(CFG.stack.sed_gaussian_sigma)
            sed_infer_flat, _paths = sed_onnx_branch_probs_from_ogg_paths(
                infer_ogg,
                sed_onnx_sessions,
                n_classes_expected=nc,
                n_windows=nw,
                gaussian_sigma=sigma_sed,
                log_fn=log_if_verbose if VERBOSE else None,
                tax_smooth_fn=tax_smooth_fn,
            )
            if int(sed_infer_flat.shape[0]) != int(n_p * nw):
                log_if_verbose(
                    f"[sed onnx] infer row mismatch sed={sed_infer_flat.shape[0]} vs pack={n_p * nw}; skip infer SED branch"
                )
                return None
            return sed_infer_flat.astype(np.float32).reshape(n_p, nw, nc)

        # 3. Proto trunk probabilities only (two-stage blend folded into ``proto_z`` when active).
        if proto_z is not None:
            proto_prob = (1.0 / (1.0 + np.exp(-np.clip(proto_z, -50.0, 50.0)))).astype(np.float32)
            proto_prob = np.clip(proto_prob, 1e-7, 1.0 - 1e-7).astype(np.float32)
            # Proto + pseudo Proto geometry is CFG.pseudo.two_stage_blend_space; fused Proto enters the stack as probabilities only.
            m_inputs["proto"] = proto_prob.reshape(-1, nc)

        # 4. Main trunk probabilities (Proto only before topn). If Proto is off, fall back to Perch sigmoid probs.
        if "proto" in m_inputs:
            trunk_probs_flat = np.asarray(m_inputs["proto"], dtype=np.float32)
        else:
            trunk_probs_flat = (1.0 / (1.0 + np.exp(-np.clip(p_base_z, -50.0, 50.0)))).astype(np.float32)
        trunk_probs_3d = trunk_probs_flat.reshape(n_p, nw, nc)

        # 5. Optional ResidualSSM on post-blend Proto trunk probabilities (matches OOF: blend then residual).
        if (
            (not plain_prob_fusion)
            and bool(CFG.use_proto)
            and bool(res_cfg.enabled)
            and bool(res_models)
        ):
            stacked_logits_3d = (
                np.log(np.clip(trunk_probs_3d, 1e-7, 1.0 - 1e-7)) - np.log(np.clip(1.0 - trunk_probs_3d, 1e-7, 1.0 - 1e-7))
            ).astype(np.float32)
            final_p = proto_apply_residual_ssm_probs_inference(
                pack,
                stacked_logits_3d.astype(np.float32),
                res_models,
                device=DEVICE,
                correction_weight=float(res_cfg.correction_weight),
            ).astype(np.float32)
            # PIPELINE_HOOK: per-taxon temperature; currently immediately after ResidualSSM (notebook-aligned).
            final_p = apply_per_taxon_temperature_probs_3d(
                final_p, per_class_temperatures
            ).astype(np.float32)
        else:
            final_p = trunk_probs_3d.astype(np.float32)

        # PIPELINE_HOOK: SSM-space taxonomy smoothing — operates directly on ProtoSSM trunk
        # probabilities (same alpha parameters as submit-time tax_smoothing; no rank conversion).
        if bool(CFG.ssm_tax_smoothing):
            final_p = apply_tax_hierarchical_smoothing_probs_3d(
                final_p,
                primary_labels,
                taxonomy_df,
                genus_alpha=float(CFG.tax_smoothing_genus_alpha),
                class_alpha=float(CFG.tax_smoothing_class_alpha),
            ).astype(np.float32)

        sed3pz: np.ndarray | None = None
        if run_sed_onnx_infer:
            sed3pz = _sed_infer_probs_3d()

        if plain_prob_fusion:
            w_proto = float(NOLABELS_PSEUDO_PROTO_WEIGHT)
            w_sed = float(NOLABELS_PSEUDO_SED_WEIGHT)
            if sed3pz is None:
                log_if_verbose(
                    "[pseudo nolabels] plain fusion: SED branch unavailable; exporting Proto probabilities only"
                )
                final_p = np.clip(final_p, 0.0, 1.0).astype(np.float32)
            else:
                final_p = np.clip(
                    w_proto * final_p.astype(np.float32) + w_sed * sed3pz.astype(np.float32),
                    0.0,
                    1.0,
                ).astype(np.float32)
                log_if_verbose(
                    f"[pseudo nolabels] plain fusion saved "
                    f"({w_proto:.2f}*P_proto + {w_sed:.2f}*P_sed), no TopN/stack gates"
                )
            return final_p

        # PIPELINE_INVARIANT_SUBMIT_MATCH: same order as ``diag_utils.run_oof_diagnostic_pipeline`` (Stage3 -> CAB -> SED).
        # 6. Temporal taxonomy smooth + post-process multiplier (topn, etc.) on Proto trunk only.
        if bool(CFG.use_proto) and use_final_postprocess:
            final_p = apply_final_postprocess(
                final_p,
                primary_labels,
                taxonomy_df,
                cfg=CFG,
                masks_3d=pack.masks,
            ).astype(np.float32)

        # 7–8. Post-topn CAB / SED fusion (percentile-rank pairing vs trunk; fixed policy).
        cab_probs_3d_inf: np.ndarray | None = None
        if ("cab" in m_inputs) and (stack_cab_mass_per_class is not None):
            cab_flat_infer = np.asarray(m_inputs["cab"], dtype=np.float32)
            cab_probs_3d_inf = cab_flat_infer.reshape(n_p, nw, nc).astype(np.float32)

        proto_post_topn_snapshot: np.ndarray | None = None
        if infer_aux is not None:
            proto_post_topn_snapshot = np.array(final_p, dtype=np.float32, copy=True)

        final_p, _fusion_events_inf = run_post_topn_fusion_with_events(
            final_p,
            include_trunk=bool(CFG.use_proto),
            cab_probs_3d=cab_probs_3d_inf,
            sed_probs_3d=sed3pz,
            w_cab=(
                np.asarray(stack_cab_mass_per_class, dtype=np.float32)
                if stack_cab_mass_per_class is not None
                else np.zeros((nc,), dtype=np.float32)
            ),
            w_sed=w_sed_inf,
            rank_eps=float(CFG.stack.rank_eps),
            rank_power_mask=stack_rank_power_mask,
        )
        # Post-stack rank blend with iterative pseudo-label ProtoSSM students (iter0..iter3).
        if pseudo_iter_fusion_on:
            pseudo_probs_list = infer_pseudo_iter_probs_3d_list(
                pack,
                weights_dir=PSEUDO_ITER_TRAIN_DIR,
                weights_template=str(CFG.stack.pseudo_iter_weights_template),
                pseudo_w=pseudo_iter_w_2d,
                n_classes=nc,
                n_sites=n_sites_pseudo_iter,
                n_families=n_families,
                class_to_family=class_to_family,
                perch_class_mapped=perch_class_mapped,
                device=DEVICE,
                log_fn=log_if_verbose if VERBOSE else None,
            )
            if any(p is not None for p in pseudo_probs_list):
                final_p = fuse_stack_with_pseudo_iter_rank(
                    final_p,
                    pseudo_probs_list,
                    pseudo_iter_w_2d,
                    rank_eps=float(CFG.stack.rank_eps),
                    cfg=CFG,
                    primary_labels=list(primary_labels),
                    row_ids_2d=pack.row_ids_2d,
                    weights_dir=PSEUDO_ITER_TRAIN_DIR,
                    data_cache_dir=DATA_CACHE_DIR,
                    log_fn=log_if_verbose if VERBOSE else None,
                )
        # Power sharpening after stack fusion; optional rank_power_mul on fused tensor (decoupled CFG).
        final_p = apply_power_sharpen_probs_3d(final_p, alpha=float(CFG.power_alpha))
        if str(CFG.rank_power_mul).strip().lower() != "none":
            final_p = apply_rank_power_mul_probs_3d(
                final_p,
                cfg=CFG,
                masks_3d=pack.masks,
            ).astype(np.float32)
        # Final safety clip to ensure valid probability range [0, 1].
        final_p = np.clip(final_p, 0.0, 1.0).astype(np.float32)

        if infer_aux is not None:
            infer_aux["proto_post_topn_3d"] = proto_post_topn_snapshot
            infer_aux["sed_probs_3d"] = None if sed3pz is None else np.array(sed3pz, dtype=np.float32, copy=True)

        return final_p

    # Hidden test submit or train_soundscapes dry-run (entire block skipped when train_only).
    if CFG.train_only:
        print(
            "[info] train_only=True (IS_IN_LOCAL) — skipping test_soundscapes inference and train_soundscapes dry-run."
        )
        return

    # Always attempt submit; fall back to cache dry-run when test files are absent
    submit_paths = sorted((BASE / "test_soundscapes").glob("*.ogg"))

    sed_sigma_infer = float(CFG.stack.sed_gaussian_sigma)

    if submit_paths:
        log_if_verbose(f"[info] submit mode: found {len(submit_paths)} test ogg files")
        sed_buf_submit: np.ndarray | None = None
        if sed_w_max_infer > 0.0 and sed_onnx_sessions is not None:
            sed_buf_submit = np.full((len(submit_paths), N_WINDOWS, n_classes), 0.5, dtype=np.float32)
        test_pack = build_test_pack_via_ogg(
            sample_sub, n_classes, submit_paths, run_tag="submit_test_soundscapes",
            site_vocab=global_site_vocab,
            verbose=VERBOSE,
            terminate_time=perch_terminate_time,
            sed_onnx_sessions=sed_onnx_sessions if sed_buf_submit is not None else None,
            sed_probs_file_3d_out=sed_buf_submit,
            sed_gaussian_sigma=sed_sigma_infer,
        )
        # SED ONNX resolves basenames from the same directory as the Perch/feature extraction inputs.
        test_sed_dir = submit_paths[0].resolve().parent
        submit_infer_aux: dict | None = (
            {}
            if (
                bool(CFG.noise_suppression)
                or bool(CFG.submit_proto_cont_enabled)
                or bool(CFG.sed_spike_preserve)
                or bool(CFG.row_wise_suppression)
                or bool(CFG.row_wise_enhancement)
            )
            else None
        )
        test_probs = _run_full_inference(
            test_pack,
            sed_soundscape_dir=test_sed_dir,
            infer_aux=submit_infer_aux,
        )
        _submit_proto_aux = (
            submit_infer_aux.get("proto_post_topn_3d") if submit_infer_aux is not None else None
        )
        _submit_sed_aux = (
            submit_infer_aux.get("sed_probs_3d") if submit_infer_aux is not None else None
        )
        test_probs = apply_submit_postprocess_chain(
            test_probs,
            proto_probs_3d=_submit_proto_aux if isinstance(_submit_proto_aux, np.ndarray) else None,
            sed_probs_3d=_submit_sed_aux if isinstance(_submit_sed_aux, np.ndarray) else None,
            row_ids_2d=test_pack.row_ids_2d,
            primary_labels=primary_labels,
            cfg=CFG,
            rank_power_mask=stack_rank_power_mask,
            taxonomy_df=taxonomy_df,
            **row_wise_postprocess_extra_kwargs(CFG, write_gate_csv=False),
        )
        if _SUBMIT_GROUP_RESET:
            test_probs, _group_reset_counts = _apply_submit_group_reset(
                test_probs,
                group_keys=_SUBMIT_GROUP_RESET,
                train_class_present=CLASS_HAS_SS_TRAIN_LABEL,
                perch_class_mapped=perch_class_mapped,
            )
            _reset_count_parts = [
                f"{k}={_group_reset_counts[k]}"
                for k in ("A", "B", "C", "D")
                if _group_reset_counts[k] > 0
            ]
            print(
                "[submit] _SUBMIT_GROUP_RESET: forced columns to 0.5 "
                f"(groups={list(_SUBMIT_GROUP_RESET)}, "
                f"{', '.join(_reset_count_parts) if _reset_count_parts else 'no columns'})"
            )
        sub_df = to_submission_df(test_pack.row_ids_2d, test_probs, sample_sub)
        sub_path = OUTPUT_DIR / "submission.csv"
        sub_df.to_csv(sub_path, index=False)
        log_if_verbose(f"[info] submission saved: {sub_path}, shape={sub_df.shape}")
    elif CFG.dryrun_nolabels_cache:
        # Pseudo-label export on pseudo_pretrain row_ids (subset load; does not affect training above).
        # prob: plain 0.65*P_proto + 0.35*P_sed -> nolabels_preds.csv
        # rank: full stack fusion + submit postprocess through row-wise gating -> nolabels_preds_rank.csv
        pseudo_pretrain_labels_path = resolve_cache_file(
            [DATA_CACHE_DIR / "pseudo_pretrain" / "pseudo_probs.csv"],
            "pseudo pretrain pseudo_probs.csv",
        )
        pseudo_pretrain_row_ids = pd.read_csv(pseudo_pretrain_labels_path, usecols=["row_id"])["row_id"]
        nl_export_meta_path = resolve_cache_file(
            [DATA_CACHE_DIR / "nolabels_soundscapes_meta.parquet"],
            "nolabels meta parquet",
        )
        nl_export_npz_path = resolve_cache_file(
            [DATA_CACHE_DIR / "nolabels_soundscapes_perch_cache.npz"],
            "nolabels perch cache npz",
        )
        nl_meta, nl_emb, nl_logits, _nl_labels, _nl_masks = load_perch_cache_for_row_ids(
            nl_export_meta_path,
            nl_export_npz_path,
            pseudo_pretrain_row_ids,
            log_fn=log_if_verbose,
        )
        nl_combined_emb = nl_emb.astype(np.float32)
        nl_pack = pack_by_file(
            nl_meta,
            nl_combined_emb,
            nl_logits.astype(np.float32),
            np.zeros((len(nl_meta), n_classes), dtype=np.float32),
            np.ones((len(nl_meta), 1), dtype=np.float32),
            n_windows=N_WINDOWS,
            year_base=YEAR_BASE,
            year_vocab_size=YEAR_VOCAB_SIZE,
            site_vocab=global_site_vocab,
        )
        log_if_verbose(
            f"[info] dry-run no-label cache mode ({_NOLABELS_OUTPUT_MODE}): "
            f"rows={len(nl_meta)}, files={len(nl_pack.filenames)}, emb_shape={nl_pack.emb.shape}"
        )
        nl_sed_dir = BASE / "train_soundscapes" if sed_onnx_sessions is not None else None
        if _NOLABELS_OUTPUT_MODE == "prob":
            nl_probs = _run_full_inference(
                nl_pack,
                sed_soundscape_dir=nl_sed_dir,
                plain_prob_fusion=True,
            )
            nl_path = OUTPUT_DIR / "nolabels_preds.csv"
            nl_export_tag = "plain prob fusion"
        else:
            nl_infer_aux: dict | None = (
                {}
                if (
                    bool(CFG.noise_suppression)
                    or bool(CFG.submit_proto_cont_enabled)
                    or bool(CFG.sed_spike_preserve)
                    or bool(CFG.row_wise_suppression)
                    or bool(CFG.row_wise_enhancement)
                )
                else None
            )
            nl_probs = _run_full_inference(
                nl_pack,
                sed_soundscape_dir=nl_sed_dir,
                infer_aux=nl_infer_aux,
            )
            _nl_proto_aux = (
                nl_infer_aux.get("proto_post_topn_3d") if nl_infer_aux is not None else None
            )
            _nl_sed_aux = (
                nl_infer_aux.get("sed_probs_3d") if nl_infer_aux is not None else None
            )
            nl_probs = apply_submit_postprocess_chain(
                nl_probs,
                proto_probs_3d=_nl_proto_aux if isinstance(_nl_proto_aux, np.ndarray) else None,
                sed_probs_3d=_nl_sed_aux if isinstance(_nl_sed_aux, np.ndarray) else None,
                row_ids_2d=nl_pack.row_ids_2d,
                primary_labels=primary_labels,
                cfg=CFG,
                rank_power_mask=stack_rank_power_mask,
                taxonomy_df=taxonomy_df,
                **row_wise_postprocess_extra_kwargs(CFG, write_gate_csv=False),
            )
            nl_path = OUTPUT_DIR / "nolabels_preds_rank.csv"
            nl_export_tag = "rank-space stack through row-wise gating"
        class_cols = sample_sub.columns[1:].tolist()
        nl_df = to_prediction_df(nl_pack.row_ids_2d, nl_probs, class_cols)
        nl_df = (
            pd.DataFrame({"row_id": pseudo_pretrain_row_ids.astype(str)})
            .merge(nl_df, on="row_id", how="left")
            .fillna({c: 0.0 for c in class_cols})
        )
        nl_df.to_csv(nl_path, index=False)
        print(f"[info] no-label cache prediction saved ({nl_export_tag}): {nl_path}, shape={nl_df.shape}")
    else:
        # Wall-clock span for this dry-run branch (mel/audio read through final CSV); use when tuning SED extraction.
        _dryrun_wall_t0 = time.perf_counter()
        dryrun_n = int(CFG.dryrun_n_files)
        dryrun_paths = sorted((BASE / "train_soundscapes").glob("*.ogg"))[:dryrun_n]
        log_if_verbose(f"[info] dry-run mode: processing first {len(dryrun_paths)} train_soundscapes files")
        sed_buf_dry: np.ndarray | None = None
        if sed_w_max_infer > 0.0 and sed_onnx_sessions is not None:
            sed_buf_dry = np.full((len(dryrun_paths), N_WINDOWS, n_classes), 0.5, dtype=np.float32)
        test_pack = build_test_pack_via_ogg(
            sample_sub, n_classes, dryrun_paths, run_tag=f"dryrun_train_soundscapes_{len(dryrun_paths)}",
            site_vocab=global_site_vocab,
            verbose=VERBOSE,
            sed_onnx_sessions=sed_onnx_sessions if sed_buf_dry is not None else None,
            sed_probs_file_3d_out=sed_buf_dry,
            sed_gaussian_sigma=sed_sigma_infer,
        )
        # Match SED mel/ONNX reads to these exact dry-run oggs (same parent as ``dryrun_paths``).
        dryrun_sed_dir = dryrun_paths[0].resolve().parent
        _log_dry_run_sed_vs_pack_row_ids(test_pack, dryrun_sed_dir, N_WINDOWS)
        dry_infer_aux: dict | None = (
            {}
            if (
                bool(CFG.noise_suppression)
                or bool(CFG.submit_proto_cont_enabled)
                or bool(CFG.sed_spike_preserve)
                or bool(CFG.row_wise_suppression)
                or bool(CFG.row_wise_enhancement)
            )
            else None
        )
        dry_probs = _run_full_inference(
            test_pack,
            sed_soundscape_dir=dryrun_sed_dir,
            infer_aux=dry_infer_aux,
        )
        _dry_proto_aux = (
            dry_infer_aux.get("proto_post_topn_3d") if dry_infer_aux is not None else None
        )
        _dry_sed_aux = dry_infer_aux.get("sed_probs_3d") if dry_infer_aux is not None else None
        rowwise_stats: dict[str, float] = {}
        enhance_stats: dict[str, float] = {}
        _row_wise_extra = row_wise_postprocess_extra_kwargs(CFG, write_gate_csv=True)
        dry_probs = apply_submit_postprocess_chain(
            dry_probs,
            proto_probs_3d=_dry_proto_aux if isinstance(_dry_proto_aux, np.ndarray) else None,
            sed_probs_3d=_dry_sed_aux if isinstance(_dry_sed_aux, np.ndarray) else None,
            row_ids_2d=test_pack.row_ids_2d,
            primary_labels=primary_labels,
            cfg=CFG,
            rank_power_mask=stack_rank_power_mask,
            taxonomy_df=taxonomy_df,
            row_wise_suppression_stats_out=rowwise_stats if bool(CFG.row_wise_suppression) else None,
            row_wise_enhancement_stats_out=enhance_stats if bool(CFG.row_wise_enhancement) else None,
            **_row_wise_extra,
        )
        _gate_csv_out = _row_wise_extra.get("row_wise_gate_csv_path")
        if _gate_csv_out is not None:
            print(f"[post] row_wise gate audit CSV: {_gate_csv_out}")
        if rowwise_stats:
            _c1_mode = (
                f"adaptive min/max={rowwise_stats.get('c1_gate_min', float('nan')):.4f}/"
                f"{rowwise_stats.get('c1_gate_max', float('nan')):.4f}"
                if float(rowwise_stats.get("c1_adaptive", 0.0)) > 0.5
                else f"scalar={rowwise_stats.get('c1_gate_scalar', float('nan')):.4f}"
            )
            print(
                "[post] row_wise_suppression dry-run stats: "
                f"penalized_cells={int(rowwise_stats['penalized_cells'])}, "
                f"penalized_rows={int(rowwise_stats['penalized_rows'])}, "
                f"penalized_classes={int(rowwise_stats['penalized_classes'])}, "
                f"penalized_ratio={rowwise_stats['penalized_ratio']:.6f} | "
                f"C1 gate_lo/hi={float(rowwise_stats.get('c1_gate_lo_cfg', float('nan'))):.4f}/"
                f"{float(rowwise_stats.get('c1_gate_hi_cfg', float('nan'))):.4f} {_c1_mode}"
            )
        if enhance_stats:
            print(
                "[post] row_wise_enhancement dry-run stats: "
                f"enhanced_cells={int(enhance_stats['enhanced_cells'])}, "
                f"enhanced_rows={int(enhance_stats['enhanced_rows'])}, "
                f"enhanced_classes={int(enhance_stats['enhanced_classes'])}, "
                f"enhanced_ratio={enhance_stats['enhanced_ratio']:.6f}"
            )
        dryrun_df = to_prediction_df(
            test_pack.row_ids_2d,
            dry_probs,
            sample_sub.columns[1:].tolist(),
        )
        sub_path = OUTPUT_DIR / "submission.csv"
        dryrun_df.to_csv(sub_path, index=False)
        _dryrun_elapsed_s = time.perf_counter() - _dryrun_wall_t0
        _n_dry = len(dryrun_paths)
        _sec_per_sf = _dryrun_elapsed_s / max(_n_dry, 1)
        print(f"[info] dry-run prediction saved: {sub_path}, shape={dryrun_df.shape}")
        # Infer-only timing for the same slice as formal submit inference (adjust CFG.dryrun_n_files and scale manually).
        print(
            f"[info] dry-run infer-only wall: {_dryrun_elapsed_s:.2f}s "
            f"(n_soundscape_files={_n_dry}, CFG.dryrun_n_files; {_sec_per_sf:.2f}s per file): "
            "build_test_pack_via_ogg + ensemble + submission.csv write",
        )


if __name__ == "__main__":
    run_main()

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-11T08:20:25.174572Z","iopub.execute_input":"2026-06-11T08:20:25.174852Z","iopub.status.idle":"2026-06-11T08:20:25.179112Z","shell.execute_reply.started":"2026-06-11T08:20:25.174823Z","shell.execute_reply":"2026-06-11T08:20:25.178129Z"}}
# %cd /kaggle/input/datasets/shane18/bc2026-utility-scripts
# !python extract_pseudo_labels.py