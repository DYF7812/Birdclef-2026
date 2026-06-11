import os
import torch

_RUN_IN_LOCAL = "IS_IN_LOCAL" in os.environ
DRYRUN_NOLABELS_CACHE = os.environ.get("DRYRUN_NOLABELS_CACHE", "0") == "1"

class ProtoCFG:
    # ProtoSSM model and optimization hyperparameters.
    d_model: int = 128
    d_state: int = 16
    n_ssm_layers: int = 2
    dropout: float = 0.15
    meta_dim: int = 16
    n_epochs: int = 150
    lr: float = 8e-3 #1e-3
    weight_decay: float = 2e-4 #2e-3
    patience: int = 10 #15
    distill_weight: float = 0.1
    # True: mask-weighted squared distill; False: MSE over full tensor (pantanal notebook style).
    distill_masked: bool = True
    # If True, exclude Perch-unmapped classes (no labels.csv row) from the MSE distill term.
    distill_zero_for_perch_unmapped: bool = True
    label_smoothing: float = 0.02
    pos_weight_cap: float = 30.0
    # Species-head focal BCE: multiply per-element BCE by (1 - pt)^gamma (pt = y*sigmoid(z) + (1-y)*(1-sigmoid(z))).
    # gamma == 0.0 disables focal (no extra compute; identical to plain BCE).
    focal_gamma: float = 0.0
    # Added to fusion_alpha for unmapped classes at each fold model init (sigmoid bias toward proto path).
    unmapped_fusion_alpha_init_bias: float = 0.0
    # If True, forward() sets alpha=1 on unmapped classes regardless of learned fusion_alpha.
    unmapped_force_proto_alpha: bool = False
    # ProtoSSM train-time mixup (soft-label): in-batch sequence-consistent interpolation.
    mixup_enabled: bool = True
    # If True, apply mixup only on original real-label files; pseudo files are kept unmixed.
    mixup_real_only: bool = False
    mixup_alpha: float = 2.0 #0.4
    # True: print train/val composite loss each epoch in train_single_fold (5 folds * n_epochs lines when OOF).
    log_every_epoch: bool = False
    # Early stopping: treat val as improved only if it beats best by more than this (ignore tiny val_loss steps).
    # Set to 0.0 for strict any-decrease resets patience.
    es_min_delta: float = 1e-4
    # Master switch for ProtoSSM SWA path in train_single_fold (AveragedModel + SWALR + update_bn).
    swa_enable: bool = False
    # When SWA is enabled: LR linear ramp + SWA averaging starts when (a) ES patience would stop OneCycle, or
    # (b) the train epoch index reaches n_epochs - (swa_lr_anneal_epochs + swa_min_avg_epochs) if patience never
    # fires. Ramp runs from the current optimizer LR to lr_at_best * swa_lr_transition_gamma, then SWALR at that
    # target for at least swa_min_avg_epochs updates (may extend past n_epochs). Completed SWA export overrides
    # val_topk / stop_neighbor_avg.
    swa_lr_transition_gamma: float = 1.0
    # Linear ramp length (epochs) before SWA averaging at the target LR.
    swa_lr_anneal_epochs: int = 10
    # Minimum number of SWA AveragedModel updates in the swa_avg phase before the fold exits (>=1 enforced in
    # train_single_fold: 0 is treated as 1 so the SWA program always terminates with an averaged export).
    swa_min_avg_epochs: int = 15
    # On early stop: equal-weight average of the last N epoch weights (trailing window at stop epoch).
    # Replaces single best_state when enabled and SWA is disabled; not used for final fold weights when SWA is on.
    stop_neighbor_avg_enable: bool = False
    stop_neighbor_avg_window: int = 5
    # On early stop: keep the K lowest val-loss checkpoints during training; load equal-weight mean.
    # Takes precedence over stop_neighbor_avg when both are on. Not used for final fold weights when SWA is on.
    val_topk_checkpoint_enable: bool = False
    val_topk_checkpoint_k: int = 5
    # Taxonomy auxiliary multi-label BCE on groups (family/order/class); weight matches notebook (0.1).
    use_family_aux: bool = True
    family_loss_weight: float = 0.1
    # Optional: distill species logits toward family-proxy Perch teacher (full-label max/mean in Perch space).
    # Built offline in birdclef2026-data-process.py and saved next to soundscapes_perch_cache.npz.
    use_perch_family_te_head: bool = True
    # Additive scale for te logits on unmapped classes when te_fusion_beta > 0.0.
    mapped_te_fusion_beta: float = 0.0
    unmapped_te_fusion_beta: float = 0.8

    use_perch_family_te_distill: bool = True
    # Teacher aggregation per class: "max" | "mean" | "avg" (0.5 * (max + mean)).
    perch_family_te_agg: str = "mean"
    perch_family_te_distill_weight: float = 0.01
    # If True, average squared error only on mask==1 positions (same spirit as distill_masked).
    perch_family_te_distill_masked: bool = True
    # Temporal-shift TTA for ProtoSSM inference (not used in training / OOF fit).
    # Each shift rolls sequence windows, runs Proto, then rolls predictions back and averages.
    use_temporal_shift_tta: bool = False
    temporal_shift_tta_shifts: tuple[int, ...] = (0, 1, -1)
    # TTA weighted averaging:
    # - shift==0 uses temporal_shift_tta_weight_center
    # - shift!=0 uses temporal_shift_tta_weight_shifted
    temporal_shift_tta_weight_center: float = 1.0
    temporal_shift_tta_weight_shifted: float = 0.9
    # TTA-aware temporal smooth scaling:
    # - 1.0 keeps original smooth strength
    # - 0.0 is equivalent to disabling temporal smooth
    smooth_alpha_scale_when_tta: float = 1.0
    # Phase 1 pseudo-pretrain init: load weights from DATA_CACHE_DIR/pseudo_pretrain/*.pth before OOF training.
    pseudo_pretrain_enable: bool = False
    pseudo_pretrain_dir: str = "pseudo_pretrain"
    pseudo_pretrain_weights_name: str = "best_pretrain.pth"

class BaseCFG:
    perch_max_workers: int = 4  # 1
    # True: onnxruntime + perch .onnx (faster). False: TF SavedModel. Mapping always uses labels.csv under PERCH_MODEL_DIR.
    use_perch_onnx: bool = True
    # Default: bc2026_utils.ONNX_PERCH_MODEL_PATH; override for local paths or another Kaggle dataset.
    perch_onnx_path: str = ""

    # Set only via IS_IN_LOCAL (repo main.py sets it before this module loads). No IS_KAGGLE or other heuristics.
    train_only: bool = _RUN_IN_LOCAL and (not DRYRUN_NOLABELS_CACHE)

    # Global oof splitter configuration.
    oof_n_splits: int = 5
    # OOF splitter for group-constrained CV:
    # - "group": always GroupKFold (recommended default for small datasets)
    # - "stratified_group": try StratifiedGroupKFold using richness buckets, fallback to GroupKFold when invalid
    oof_splitter: str = "stratified_group"    # "group" or "stratified_group"
    # Richness stratification mode for StratifiedGroupKFold:
    # - "fixed": keep legacy buckets (clip to oof_richness_max_bucket) LB better than merge_rare
    # - "merge_rare": merge rare buckets until every bucket count >= n_splits (or only one bucket remains)
    oof_richness_mode: str = "fixed"
    oof_richness_prob_thr: float = 0.5 # default 0.5
    oof_richness_max_bucket: int = 5
    # Toggle year/doy features (disable if LB drops, keep for internal site/hour baseline).
    use_date_features: bool = False #True
    # Before submit: temporal post-processing after full model fusion, right before submission CSV.
    # Master switch: temporal probability smoothing before ``post_process_mul`` (off = no smooth at all).
    use_temporal_prob_smooth: bool = True
    # Per-branch confidence gating (only when master is on); conf[c] = max_t p[t,c] per file/class (<= 1).
    # Event: alpha = smooth_family_alpha[c] * (1 - conf). Linear default: alpha * conf (texture/sustained taxa).
    use_confidence_adaptive_event: bool = False
    use_confidence_adaptive_linear: bool = False
    # Linear only: True -> alpha * conf (high conf ~ fixed alpha); False -> (1 - conf) * alpha (same as event).
    confidence_adaptive_linear_invert_gate: bool = True
    # Temporal smoothing mask mode (train/OOF: real per-window masks; test: build_test_pack_via_ogg uses all-1 masks).
    # - "off": ignore mask (legacy; neighbors always participate)
    # - "hard": mask==0 neighbors do not contribute (default: avoids aug/no-label slices leaking into mask==1 windows)
    smooth_mask_mode: str = "hard"
    # Linear taxonomy smooth: align window 0 / n-1 with interior neighbor pull (no replicate-self at edges).
    # False keeps legacy replicate boundary (weaker pull toward the single inboard neighbor).
    smooth_linear_boundary_align_interior: bool = False
    # Per-family temporal smoothing alpha.
    # Classes whose taxonomy family is not configured here use the "Unknown" alpha.
    smooth_family_alpha: dict[str, float] = {
        "Amphibia": 0.25,
        "Aves": 0.15,
        "Insecta": 0.25,
        "Mammalia": 0.25,
        "Reptilia": 0.15,
        "Unknown": 0.15,
    }
    # Families in this list use event-style local-max smoothing; others use linear neighbor smoothing.
    # This default keeps behavior backward-compatible with historical texture/event split.
    smooth_family_event: tuple[str, ...] = ("Aves", "Reptilia", "Unknown")
    # Stage 2 post-processing multiplier mode (applied after optional temporal smoothing):
    # - "none": disable multiplier post-processing
    # - "global": per-slice probability * per-file masked mean probability
    # - "topn": per-slice probability * per-file masked Top-N mean probability
    # - cv macro_auc increase when topn form 1 to 3, and decrease when topn > 3
    # - topn=1 V56 -> V67: LB 0.913 -> 0.919; topn=3 V68: LB=0.919; 
    # topn=2 V98: LB=0.929 < topn=1 V95: LB=0.929
    post_process_mul: str = "topn"
    post_process_mul_topn: int = 1
    # ``post_process_mul`` always runs on the Proto trunk in probability space (before stack rank fusion).
    # Exponent on the per-file masked mean scale (global or topn mean) before multiplying slice probs:
    # scale = mean**power, then out = clip(p * scale, 0, 1). 1.0 disables (legacy behavior).
    post_process_mul_power: float = 1.0
    # After stack rank fusion and optional ``power_alpha``: file-level class scaling on the fused tensor.
    # Decoupled from ``post_process_mul``; same modes (none / global / topn) with its own topn and power.
    rank_power_mul: str = "none"
    rank_power_mul_topn: int = 1
    rank_power_mul_power: float = 1.0
    # Sonotype mirroring (max within each group per window, written to every member column).
    # Tuple of tuples of ``primary_label`` names matching sample_submission class columns; empty disables.
    # Example public-pipeline groups:
    #   (("47158son15", "47158son16"), ("47158son09", "47158son12"), ("47158son02", "47158son14"),
    #    ("47158son13", "47158son21", "47158son22", "47158son23"))
    MIRROR_PAIRS: tuple[tuple[str, ...], ...] = ()
    pairs_topk_mean: int = 0
    # One-way sonotype implication: first label per tuple is the leader; each following label is
    # raised to at least the leader probability on that (file, window) slice. Leader columns are
    # never changed by follower predictions (unlike bidirectional ``MIRROR_PAIRS`` max-pooling).
    # Example: (("47158son02", "47158son06", "47158son14"), ("25073", "326272"))
    SONOTYPE_IMPLY_PAIRS: tuple[tuple[str, ...], ...] = ()
    # Submit inference only: Gate1 noise suppression in rank space (Proto confident, SED disagrees).
    # Skips classes selected by ``CFG.stack.rank_power_classes`` (rank-power fusion already suppresses noise).
    # Requires post-topn Proto trunk + SED ONNX aligned to the fused tensor; runs before Gate2/Gate3.
    noise_suppression: bool = False
    # Submit inference only: public-notebook Gate2 ``proto_cont`` temporal continuity on rank space.
    # Requires distilled SED ONNX probabilities at inference time; skipped when SED branch is unavailable.
    submit_proto_cont_enabled: bool = False
    # Submit inference only: public-notebook Gate3 SED spike preservation in rank space.
    # Runs after optional Gate1/Gate2; rescues brief high-confidence SED events Proto missed.
    sed_spike_preserve: bool = False
    sed_spike_rank_sed_min: float = 0.95
    sed_spike_rank_proto_max: float = 0.80
    sed_spike_blend: float = 0.12
    # Submit inference only: v221 hierarchical taxonomy smoothing (genus then class_name siblings).
    # Runs after Gate1/2/3 and sonotype, immediately before row-wise suppression/enhancement.
    tax_smoothing_enable: bool = False
    tax_smoothing_genus_alpha: float = 0.15
    tax_smoothing_class_alpha: float = 0.05
    # Smoothing space: "rank" (default, operates directly on whatever data is passed in) or "prob"
    # (re-normalises the input to a [0,1] column rank, maps it back to probability space via
    # column-wise quantile mapping through the SSM×w_ssm + SED×w_sed linear blend, performs
    # taxonomy smoothing there, then projects the smoothed probabilities back to normalised rank
    # space before returning).  "prob" requires proto_probs_3d and sed_probs_3d to be available.
    tax_smoothing_mode: str = "rank"
    # Apply the same hierarchical taxonomy smoothing directly to ProtoSSM trunk probabilities
    # immediately after per_taxon_temperatures scaling (probability space; same alpha parameters).
    # This is independent of tax_smoothing_enable (which acts on the final fused rank-space output).
    ssm_tax_smoothing: bool = False
    sed_tax_smoothing: bool = False
    # Submit inference only: row-wise suppression after Gate1/2/3 and sonotype (see docs/row_wise.md).
    row_wise_suppression: bool = False
    row_wise_row_perc: float = 0.15
    row_wise_gap_thresh: float = 0.25
    row_wise_beta: float = 4.0
    row_wise_ssm_weight: float = 0.65
    row_wise_sed_weight: float = 0.35
    # Row-wise enhancement after optional suppression (E2/E3 row gates below).
    row_wise_enhancement: bool = False
    row_wise_enhance_row_perc: float = 0.05
    row_wise_enhance_gap: float = 0.20
    row_wise_enhance_delta: float = 1.0
    row_wise_enhance_gamma_max: float = 1.10
    row_wise_enhance_row_signal_max: float = 0.20
    # Column C1/E1 gates (suppress + enhance tails). Mode is inferred from bounds (no separate bool):
    # - row_wise_gate_lo < row_wise_gate_hi: per-class adaptive C1 in [lo, hi] (richness + submit p_mean).
    # - row_wise_gate_lo >= row_wise_gate_hi: scalar C1 = gate_lo for all classes (legacy single class_perc).
    # Enhance E1 tail: enhance_gate_lo .. enhance_gate_hi when adaptive; else scalar = enhance_gate_lo.
    row_wise_gate_lo: float = 0.30
    row_wise_gate_hi: float = 0.75
    row_wise_gate_csv: str = "row_wise_gate.csv"
    row_wise_enhance_gate_lo: float = 0.08
    row_wise_enhance_gate_hi: float = 0.25
    # Power sharpening after SSM+CAB+SED stack fusion and before submit-only gates (Gate1–3, mirroring).
    # ``alpha > 1`` shrinks low probabilities faster than high ones; ``1.0`` disables (no-op).
    power_alpha: float = 1.0
    # Per-taxon logit temperature scaling (public 0.947 pipeline): scaled_logit = logit / temperatures; then sigmoid.
    # Pipeline hook is independent of ResidualSSM; train/infer currently apply after ResidualSSM when both are on.
    per_taxon_temperatures: bool = False
    # Taxonomy ``class_name`` buckets with lower temperature (sharper logits).
    per_taxon_texture_taxa: tuple[str, ...] = ("Amphibia", "Insecta")
    per_taxon_texture_temperature: float = 0.95
    per_taxon_non_texture_temperature: float = 1.10
    # Fallback taxonomy bucket when ``primary_label`` is missing from taxonomy.csv.
    per_taxon_default_class_name: str = "Aves"

    dryrun_n_files: int = 10  # 20
    # True: run inference directly from cached no-label soundscapes (no ogg scan/extraction).
    dryrun_nolabels_cache: bool = DRYRUN_NOLABELS_CACHE
    # Manual per-slice overrides (in-memory; no revised CSV needed).
    # Key = source_file_id (e.g. "Train_0006"), value = {window_idx: label_str}.
    # Empty dict means disable all manual overrides.
    # Train_0007 and Train_0026: too much labeled species, keep no touch
    revised_slice_overrides: dict[str, dict[int, str]] = {
        "Train_0006": {0: "nocall", 3: "nocall", 5: "nocall", 6: "nocall", 10: "nocall", 11: "nocall"},
        "Train_0008": {0: "nocall", 5: "nocall", 6: "nocall", 10: "nocall"},
        # "Train_0008": {0: "nocall", 5: "nocall", 6: "nocall", 7: "nocall", 10: "nocall", 11: "nocall"},
        "Train_0010": {2: "nocall", 3: "nocall"},
        # "Train_0010": {2: "nocall", 8: "nocall", 9: "nocall"},
        "Train_0009": {2: "nocall", 3: "nocall", 4: "516975"},
        # "Train_0009": {4: "516975"},
        "Train_0015": {0: "517063", 1: "517063", 2: "517063", 4: "517063", 5: "517063", 6: "517063", 7: "517063", 8: "517063", 9: "517063"},
    }
    # True: species overrides also update Y (positive labels). False: mask-only override.
    revised_slice_update_y: bool = True

    class aug:
        enabled: bool = False  # True: merge augmented soundscapes cache into training soundscapes
        # Fine-grained AUG switches by model family.
        use_for_proto: bool = False
        use_for_cab: bool = False
        source: str = "aug"  # Aug cache source under DATA_CACHE_DIR: "aug" (default) or "swap_aug"
        # AUG target filter: when enabled, keep only AUG files whose rare_class appears in target_classes
        # according to aug_soundscapes_source_trace.csv.
        target_filter_enabled: bool = False
        target_classes: tuple[str, ...] = (
            # "47158son01", "47158son08", "47158son13", "47158son14", "47158son15",
            # "47158son16", "47158son18", "47158son20", "22961", "25073",
            # "47158son02",
            # # "47158son03",
            # "47158son04", "47158son11", "47158son24"
            
            # 'bunibi1', 'nacnig1', 'redjun', 'rufhor2', 'strher2', 'bafcur1', 'compot1', 'magant1', 'plcjay1', 'purjay1', 'rutjac1', '74113', 
            # '1161364', '1176823', '22930', '22983', '22985', '24287', '555145', '760266', 
            # '209233', '23150', '23154', '23176', '23724', '25214', '476521', '555123', '64898', '70711', '738183', 'sptnig1'
        )
        # In-memory AUG mask reweighting (does not modify aug CSV files on disk).
        # Applied only where aug_mask > 0:
        # - target rows (any primary_label token in target_classes): * mask_scale_target
        # - non-target rows: * mask_scale_non_target
        # Then multiplied by mask_scale_all.
        mask_scale_all: float = 0.8
        mask_scale_target: float = 0.5
        mask_scale_non_target: float = 1.0
        # Per-target-class AUG file cap (file-level, not row-level).
        # If enabled and cap > 0, for each target class:
        #   base_train_soundscape_file_count + selected_aug_file_count <= cap
        target_limit_enabled: bool = True
        target_max_total_files_per_class: int = 5

    class pseudo:
        enabled: bool = (not DRYRUN_NOLABELS_CACHE) and True
        # Branch-level switches; keep pseudo off per branch when needed.
        use_for_proto: bool = True
        use_for_cab: bool = False
        # Full ProtoSSM config used by pseudo mixed stage (stage2).
        # Assign a complete proto config class reference for deterministic full override.
        proto_override = ProtoCFG

        # Pseudo labels are always loaded from DATA_CACHE_DIR/full_pseudo_labels_probs.csv.
        csv_name: str = "full_pseudo_labels_probs.csv"
        # csv_name: str = "pseudo_pretrain/pseudo_probs.csv"
        # Curriculum by confidence quantile:
        # stage1 keeps top row_conf quantile rows only (clean signal first).
        # stage2 can add more rows with lower weights.
        stage1_enabled: bool = True
        stage1_min_conf_quantile: float = 0.90
        stage2_enabled: bool = True
        stage2_min_conf_quantile: float = 0.85
        # Optional mix-stage cleanup for refilled pseudo labels:
        # set probabilities below threshold to 0 before pseudo row selection/weighting.
        # Keep disabled by default for backward compatibility.
        mix_zero_below_enabled: bool = False #True
        mix_zero_below_thr: float = 0.2
        # Total pseudo contribution scaling against real labels.
        # Equivalent to lambda in L = L_real + lambda * L_pseudo.
        lambda_weight: float = 0.3
        # Stage-specific scales applied after lambda_weight.
        stage1_weight_scale: float = 0.8
        stage2_weight_scale: float = 0.4
        # Optional hard cap on pseudo rows kept after curriculum filtering (0 disables cap).
        pseudo_max_rows: int = 408 #408 #600
        # CAB branch override (does not affect ProtoSSM pseudo selection):
        # when enabled with use_for_cab=True, CAB uses this cap if > 0.
        probe_override_enabled: bool = False
        probe_pseudo_max_rows: int = 1008
        # B/C-first selector: prioritize high-confidence(prob) B and C files, then backfill with high-confidence D files.
        b_first_enabled: bool = True
        b_first_b_conf_min: float = 0.85
        b_first_c_conf_min: float = 0.85
        b_first_d_conf_min: float = 0.98
        b_first_b_max_ratio: float = 0.2
        b_first_c_max_ratio: float = 0.2
        # Pseudo fusion (forced two-stage):
        # stage1 trains Proto on original labeled pack and derives class weights from OOF diagnostics;
        # stage2 trains Proto on mixed (real + pseudo) pack and applies class_w * row_w on pseudo rows.
        weight_csv_name: str = "pseudo_stage1_class_weights.csv"
        weight_min: float = 0.5
        weight_max: float = 1.1
        # For C/D classes: blend normalized OOF AUC and prediction proxy.
        cd_auc_blend: float = 0.7
        # For A/B classes: use prediction proxy only, then optionally amplify B.
        ab_proxy_power: float = 1.2
        b_boost: float = 1.0
        # Inference/logit fusion: stage2 share by group (A/B/C/D), stage1 share is (1-alpha).
        group_alpha: dict[str, float] = {
            "A": 0.0,
            "B": 0.4,
            "C": 0.0,
            "D": 0.0,
        }
        # Class-tier stage2 alpha keyed by ``primary_label``; overrides ``group_alpha`` for listed classes.
        # Mutable dict: append eligible classes at runtime for dynamic two-stage fusion tuning.
        class_alpha: dict[str, float] = {}
        # If enabled, multiply group alpha by class_weight in final two-stage blend.
        # effective_alpha = clip(group_alpha * class_weight, 0, 1)
        alpha_mul_class_weight: bool = True
        # If enabled, mirror class_weight around [weight_min, weight_max] before multiplying alpha.
        # This gives weaker stage1 classes a larger stage2 share while keeping the multiplier positive.
        alpha_inverse_class_weight: bool = True
        # Stage1 vs stage2 Proto blend space (OOF + inference).
        # - "prob": convex mix of probabilities (sigmoid logits for both stages).
        # - "logit": convex mix of raw stage1/stage2 logits then rescale/resigmoid for the fused Proto path.
        two_stage_blend_space: str = "prob"
        # When True and ``two_stage_blend_space == "logit"``: per-class variance/std alignment before ``pseudo_ensemble_mode``
        # fuse on L'_stage1 = L_stage1/sigma_stage1, L'_stage2 = L_stage2/sigma_stage2 (sigmas along aligned OOF rows).
        # Ignored when blend space is not logit.
        two_stage_logit_rms_align: bool = False
        # Floor on per-class sigma to avoid divide-by-zero.
        two_stage_logit_rms_eps: float = 1e-6
        # After (1-alpha)*L'_stage1 + alpha*L'_stage2, optionally multiply each class column by a fixed reference sigma.
        # Default ``stage1``: alpha~0 collapses back to supervised stage1 logit amplitude (multiply by sigma_stage1 undoes divisive align for that branch).
        # Leaving this as ``none`` leaves mixture in purely normalized amplitude: classes mix but alpha=0 sit at ~L_stage1/sigma_stage1 vs alpha>0 at a mix of two normalized scales → cross-class logits can look inconsistent downstream.
        # ``geom``, ``mean``, ``stage2`` are alternative amplitude anchors when you intentionally prefer symmetric or stage2 scaling.
        two_stage_logit_rms_rescale_ref: str = "stage1"
        # Two-stage proto blend mode:
        # - "alpha": keep legacy group-alpha blend
        # - "ratio": use class-weight ratio to adapt stage1/stage2 share per class
        pseudo_ensemble_mode: str = "alpha"
        # Power applied to ratio mode:
        # r = (stage1_class_weight / (group_alpha * stage2_class_weight)) ** pseudo_ensemble_ratio_power
        pseudo_ensemble_ratio_power: float = 2.0
        # Row confidence to weight mapping.
        row_conf_power: float = 2.0
        row_weight_min: float = 0.03
        row_weight_max: float = 0.8 #1.0
    # ProtoSSM-only configuration.
    use_proto: bool = True       # Global toggle: True to use ProtoSSM, False for Perch fallback
    proto = ProtoCFG

    # CAB (flat features + CatBoost): shared feature knobs and GBDT training.
    class cab:
        enabled: bool = False
        # If True, try loading pre-trained CatBoost fold models from
        # DATA_CACHE_DIR/catboost or OUTPUT_DIR/catboost before training.
        load_model: bool = True
        use_perch_logits: bool = True  # True: append 234-dim Perch logits into CAB features; False: emb+meta only
        # OOF/stack default baseline: True=Perch; False=neutral 0.5; pairs with fallback_perch_family_te on unmapped cols (below).
        fallback_perch_logits: bool = True
        # Family-proxy TE (n_families-dim): online extract in build_test_pack must match perch_family_te_extract_mode.
        # True: concat family_te parallel to Perch logits (independent of class mapping).
        use_perch_family_te: bool = True
        perch_family_te_extract_mode: str = "mean"  # max | mean | both
        # True: unmapped-class logit columns may be filled from family_te; if fallback_perch_logits=True keep Perch cols unchanged. Extra family cols only when use_perch_family_te.
        fallback_perch_family_te: bool = True
        # OOF only: apply fallback_perch_logits/fallback_perch_family_te logic using fold-local train support.
        # If enabled and a class has no positives in this fold's train split:
        # - use Perch baseline when mapped and fallback_perch_logits=True
        # - else use family baseline when unmapped and fallback_perch_family_te=True.
        fallback_within_fold: bool = False
        use_focus_data: bool = False  # Globally enable/disable focus-audio data for CAB training.
        # Flat CAB OOF row fold ids. ProtoSSM still uses global group OOF elsewhere.
        # - "group": soundscape windows inherit file-level group folds; focus rows use StratifiedKFold on
        #   train.csv primary_label (class index), concatenated to ss_folds. If stratification is impossible
        #   (e.g. a class has fewer than n_splits rows), train_data_prep falls back to shuffle KFold for focus only.
        # - "combined_kfold": after concatenating soundscape + focus, assign folds with
        #   skmultilearn.model_selection.IterativeStratification on the multi-label y (requires
        #   scikit-multilearn). ProtoSSM is unchanged.
        oof_fold_mode: str = "combined_kfold"
        # Per-class training cap on (soundscape + focus) rows.
        # <= 0 disables this cap.
        max_samples_per_class: int = 60
        pca_dim: int = 128
        # CatBoost joint: if False, drop trailing 5 meta cols (site/hour/year/doy); PCA + optional Perch logits only.
        use_meta: bool = False
        # If True, append one geo-distance column to flat CAB X (focus rows from train.csv lat/lon vs Pantanal bbox;
        # soundscape / pseudo / test rows use 0). Selected in prepare_probe_features for CAB only.
        use_geo_distance_feature: bool = False
        # CatBoost joint: omit Perch logit dims for classes absent from Perch labels.csv (constant zero); pass perch_class_mapped from run_main.
        drop_unmapped_perch_logits: bool = True
        # If True, CAB trains on soft targets from sigma(perch_logits) with convex teacher mixing toward hard labels:
        # supervised rows use t_c = (1-perch_teacher_eps)*y_c + perch_teacher_eps*sigma(Perch) per class (y in [0,1]).
        # Also forces CAB feature path to treat cab.use_perch_logits as False (teacher mode override).
        use_perch_teacher_targets: bool = True
        # Strength of Perch teacher in that blend (0 <= eps <= 1). Near 0 ~= hard labels; larger eps weighs sigma more.
        perch_teacher_eps: float = 0.02
        # Rows with supervised mask but zero hard positives: blend row toward uniform(1/K) with weight eps0.
        perch_teacher_neg_row_eps0: float = 0.001
        # If True, zero teacher logits for species not mapped in Perch (same notion as perch_class_mapped).
        perch_teacher_mapped_only: bool = True
        # CAB pseudo-path (CFG.pseudo.use_for_cab): blend soft pseudo CSV probs with sigma(perch) per class:
        # t = (1-w)*pseudo + w*teacher. Used where CAB rows are flagged as pseudo and annotation mask was forced off.
        pseudo_perch_blend_weight: float = 0.35
        # If True together with ``use_perch_teacher_targets``: add soundscape windows with annotation mask==0 as
        # CAB-only training rows (soft Perch-only targets via build_perch_teacher_cab_targets); pure distill.
        train_teacher_only_on_mask_off_soundscape: bool = False
        # Multiplier applied to sample_weight_soundscape rows that are mask-off distill (soundscape-only).
        mask_off_teacher_sample_weight_mult: float = 0.35
        # Per-sample training weights for CAB on mixed flat rows.
        # Rows from original soundscapes (< n_ss_rows) use ``sample_weight_soundscape``;
        # appended focus/pseudo rows (>= n_ss_rows) use ``sample_weight_focus``.
        sample_weight_soundscape: float = 1.0
        sample_weight_focus: float = 0.35
        # Optional rare-class boosting on top of sample_weight_*.
        # For each row, compute positive-class rarity score from fold-train class counts and
        # multiply sample weight by ``clip(1 + alpha * (score - 1), 0, max)``.
        sample_weight_rarity_enabled: bool = True
        sample_weight_rarity_alpha: float = 0.5
        sample_weight_rarity_beta: float = 0.5
        sample_weight_rarity_max: float = 3.0
        # Optional cross-domain mixup for CAB (focus rows mixed with soundscape rows only).
        # This is feature-level mixup for flat CAB rows, not file-level temporal augmentation.
        mixup_focus_ss_enabled: bool = True
        # Cross-domain mixup mode:
        # - "inplace": replace a subset of focus rows with mixed rows (train size unchanged)
        # - "augment": append mixed rows (train size increases)
        mixup_focus_ss_mode: str = "inplace"
        mixup_focus_ss_alpha: float = 2.0
        # In-place mixed focus-row count = ceil(n_focus_rows * mixup_focus_ss_ratio).
        mixup_focus_ss_ratio: float = 0.25
        # Keep focus dominant in convex mix: lam >= this value.
        mixup_focus_ss_focus_min_lambda: float = 0.6
        params: dict = {
            "loss_function": "MultiCrossEntropy",
            "iterations": 150,  # 250 — slightly increased since GPU can chew this in seconds
            "depth": 3,  # 4
            "learning_rate": 0.1,  # 0.05
            "verbose": 0,
            "task_type": "GPU" if torch.cuda.is_available() else "CPU",
            # Adding some L2 regularization might help with the 1536-D embedding
            "l2_leaf_reg": 5.0,
            # GPU default 128; CPU default 254 — pin GPU-side value so CPU mimics GPU splits.
            "border_count": 127,
            # CPU/GPU compatible sampling knobs (replace GPU-incompatible rsm for MultiCrossEntropy).
            # "bootstrap_type": "Bernoulli",
            # "subsample": 0.8,
            "random_strength": 1.0,
            # Handle class imbalance: boost rare positive signals
            # "scale_pos_weight": 12.0
            "allow_writing_files": False,  # COMPUTE_DIAGNOSTIC_AUC

            # CPU/GPU alignment for MultiCrossEntropy (pointwise multilabel on GPU).
            # GPU CUDA path requires Plain ("Only plain boosting is supported in current mode").
            # FAQ Ordered default does not apply here; both sides use Plain.
            # "boosting_type": "Plain",
            # # Main remaining default gap: CPU MVS+subsample 0.8 vs GPU Bayesian — pin GPU side.
            # "bootstrap_type": "Bayesian",
            # "bagging_temperature": 1.0,
            # "random_seed": 0,
            # Do not set subsample with Bayesian (Bernoulli/MVS/Poisson only).
        }

    # Post-topn auxiliary fusion knobs (CatBoost CAB + distilled SED ONNX vs Proto trunk tensor after ``apply_final_postprocess``).
    class stack:
        # Probability clip floor for percentile-rank post-topn CAB/SED pairing (rank transform clip range).
        rank_eps: float = 1e-5
        # If True, bypass the trunk normalization in rank-power mode and apply weights directly:
        # fused = rank_ssm**w_ssm * prod(rank_aux**w_aux). Preserves numerical scale.
        rank_power_weight_direct: bool = False
        # Optional class selector for rank-power fusion when SSM participates in rank fusion (one-pass or two-step).
        # Accepted tokens:
        # - group letters: "A" / "B" / "C" / "D"
        # - taxonomy ``class_name`` buckets aligned with ``smooth_family_alpha`` (e.g. ``Aves``, ``Insecta``)
        #   plus optional biological ``family`` strings from taxonomy when present (excluding "Unknown")
        # - explicit class labels in primary_labels space
        # Mutable list: append/clear/extend/replace at runtime (e.g. adaptive rank-power class selection).
        rank_power_classes: list[str] = []
        # Fuse post-topn trunk (SSM path after ``apply_final_postprocess``), CAB, and SED in **one** percentile-rank pass using masses
        # ``w_ssm = 1 - w_cab - w_sed`` (per-class, after clipping/renormalization when needed).
        # Master switch for distilled SED ONNX: False skips session load and post-topn SED-vs-main fusion
        # (``w_sed`` / ``w_sed_group`` / class overrides are ignored for gating and per-class masses).
        sed_enable: bool = True
        # Target CAB mass vs Proto trunk tensor when CAB-GDBT merges after topn (per-class refinement via ``stack_cab_mass_per_class`` at runtime).
        w_cab: float = 0.2
        # Group-wise CatBoost fusion mass ``[0, 1]`` for A/B/C/D (before optional C/D AUC ratio scaling).
        # Assignment follows ``train_class_present`` and ``perch_class_mapped`` (same A/B/C/D rule as SED).
        # Per-class resolution priority: ``w_cab_class`` > ``w_cab_family`` > ``w_cab_group`` > ``w_cab``.
        # Family keys match ``rank_power_classes``: taxonomy ``class_name`` (e.g. ``Aves``) or biological ``family``.
        w_cab_group: dict[str, float] = {
            "A": 0.2,
            "B": 0.2,
            "C": 0.1,
            "D": 0.0,
        }
        w_cab_family: dict[str, float] = {}
        w_cab_class: dict[str, float] = {}
        # Single-fold sparse-class handling mode for CAB:
        # - "off": keep legacy behavior (unavailable slots unchanged; single-fold classes still fuse)
        # - "class_mean": fill CAB unavailable OOF slots by class mean over available slots, then fuse normally
        # - "exclude": classes not supported by ALL folds are excluded from CAB fusion
        cab_single_fold_mode: str = "exclude"
        # Per-class CAB+SED (+ optional SSM) fusion diagnostics CSV: config masses, ``rank_power_selected``,
        # and ``w_*_alpha`` columns from ``_fuse_models_rank_unified`` (same coefficients as inference; inactive branches NaN).
        stack_fusion_weights_csv: str = "stack_fusion_weights.csv"
        # CatBoost CAB merges after ``apply_final_postprocess`` when ``post_process_mul=topn`` (same ordering as diagnostics / submit inference).
        # CAB branch output post-process smoothing (applied once when CAB predictions are produced; fusion reuses that output).
        # Set to 0 to disable.
        cab_late_gaussian_sigma: float = 0.65
        # [obsolete] Global scalar SED fusion mass kept for backward compatibility.
        # New configs should prefer ``w_sed_group`` / ``w_sed_family`` / ``ridgecv_class`` / ``w_sed_class``
        # (priority: ``w_sed_class`` > ridgecv fit > ``w_sed_family`` > ``w_sed_group``).
        w_sed: float = 0.4
        # Group-wise SED fusion mass in ``[0, 1]`` for A/B/C/D classes.
        # Group assignment follows project A/B/C/D definition from train_class_present and perch_class_mapped.
        w_sed_group: dict[str, float] = {
            "A": 0.4,
            "B": 0.4,
            "C": 0.4,
            "D": 0.4,
        }
        # Family-tier SED mass (taxonomy ``class_name`` or biological ``family`` keys, same as ``rank_power_classes``).
        w_sed_family: dict[str, float] = {}
        # Per-class SED mass from RidgeCV on aligned SSM+SED OOF (SSM+SED only; weights sum to 1).
        # Mutable list of ``primary_label`` strings; append/clear/extend at runtime like ``rank_power_classes``.
        ridgecv_class: list[str] = []
        # Clip fitted RidgeCV SED mass to ``[0, ridgecv_w_sed_max]``.
        ridgecv_w_sed_max: float = 0.7
        # Per-class hill-climbing rounds (greedy SSM vs SED picks; ``w_sed = sed_picks / iterations``).
        ridgecv_hc_iterations: int = 100
        # Skip RidgeCV for a class when masked OOF windows fall below this count.
        ridgecv_min_masked_samples: int = 20
        # Class-tier SED mass keyed by ``primary_label``; overrides ridgecv, family, and group.
        w_sed_class: dict[str, float] = {}
        # Temporal smoothing on SED window probs (matches public notebook gaussian_filter1d on axis=0); 0 skips.
        sed_gaussian_sigma: float = 0.65
        # When distilled SED is enabled (``sed_enable``, ``w_sed>0``, ONNX available): fusion always runs **after**
        # ``apply_final_postprocess`` when that path is active (ordering matches inference and OOF diagnostics).
        # Post-stack rank blend with iterative pseudo-label ProtoSSM students (iter0..iter3) after SSM+CAB+SED fusion.
        # Base (stack) mass per class = ``1 - sum(pseudo_iter_alpha.values())``; inactive iters use weight 0.
        pseudo_iter_alpha: dict[str, float] = {
            "iter0": 0.0,
            "iter1": 0.0,
            "iter2": 0.0,
            "iter3": 0.0,
        }
        # If True, fuse stack + pseudo-iter with direct rank-power exponents (no weight renormalization):
        # ``prod(rank_i ** w_i)`` where ``w_stack = 1 - sum(pseudo_w)`` (same idea as ``rank_power_weight_direct``).
        pseudo_iter_rank_power: bool = False
        # Per-class pseudo-iter mass keyed by ``primary_label`` (iter side of base + iter_fused blend).
        # When ``pseudo_iter_dynamic_seed_spearman_enabled`` is True, listed classes skip Spearman scaling
        # and use these masses directly (stack mass = ``1 - pseudo_class_alpha[label]``).
        pseudo_class_alpha: dict[str, float] = {}
        # If True, fuse active iter models in rank space first, then recompute per-class Spearman rank
        # correlation against the fixed seed pseudo probs and use that correlation as the class multiplier:
        # w_iter_c = sum(alpha_iter) * scale(corr_c), w_stack_c = 1 - w_iter_c (scale from ``pseudo_iter_spearman_*``).
        # Per-class Spearman uses cached iter CSVs under ``PSEUDO_ITER_TRAIN_DIR`` (not live inference).
        pseudo_iter_dynamic_seed_spearman_enabled: bool = False
        # Seed pseudo probs for dynamic Spearman (same file as iterative pseudo training).
        # Resolved as ``DATA_CACHE_DIR / pseudo_iter_seed_probs_relpath``.
        pseudo_iter_seed_probs_relpath: str = "pseudo_pretrain/pseudo_probs.csv"
        # Checkpoint filenames under ``PSEUDO_ITER_TRAIN_DIR`` (same template as pseudo-iter training).
        pseudo_iter_weights_template: str = "best_pseudo_train_iter{iter_idx}.pth"
        # Iter prediction CSVs under ``PSEUDO_ITER_TRAIN_DIR`` for dynamic Spearman rank fusion.
        pseudo_iter_probs_template: str = "pseudo_probs_iter{iter_idx}.csv"
        # Parabolic scale on Spearman vs seed (static CSV weights and dynamic corr); independent of dynamic mode.
        pseudo_iter_spearman_enabled: bool = True
        pseudo_iter_spearman_csv: str = "pseudo_iter_class_spearman.csv"
        # Smooth parabolic scale on [corr_zero, corr_full]: 1 at corr_full, 0 at corr_zero; slope 0 at corr_full.
        pseudo_iter_spearman_corr_full: float = 1.0
        pseudo_iter_spearman_corr_zero: float = 0.7
        # Exponent in ``1 - (1-t)^power`` (2 = quadratic); larger -> slower decay near corr_full.
        pseudo_iter_spearman_curve_power: float = 2.0

    # Second-pass ResidualSSM: MSE(pred, logit(y_clipped) - z) with z = clip(fp_logit * blend_w); add correction in logit space.
    # Fits and applies on the Proto trunk after optional pseudo two-stage **blend** is folded into the packed 3D tensor.
    class residual_ssm:
        enabled: bool = (not DRYRUN_NOLABELS_CACHE) and True
        # Compact second-pass (aligned with ResidualSSM default __init__).
        d_model: int = 32
        d_state: int = 4
        dropout: float = 0.1
        meta_dim: int = 8
        lr: float = 1e-3
        weight_decay: float = 1e-3
        n_epochs: int = 60
        patience: int = 15
        # Logit blend w in corrected_z = z + w * corr. OOF often favors ~0.3; use 0.1 as conservative LB baseline:
        # if LB beats prior best, try larger w; if not, suspect overfit or conflict with smooth+TopN — branch configs.
        correction_weight: float = 1.0
        # Clip binary labels before logit() for stable logit-residual targets.
        label_eps: float = 1e-4
        # If True, average element loss only over mask==1 positions (recommended with sparse labels).
        mask_loss: bool = True
        # Residual fit loss: "mse" or "smooth_l1" (PyTorch Huber / SmoothL1; robust to outlier logit errors).
        loss_type: str = "smooth_l1"
        # Beta for smooth_l1 (transition between quadratic and linear); ignored when loss_type == "mse".
        smooth_l1_beta: float = 1.0  # 0.5 to 2.0
