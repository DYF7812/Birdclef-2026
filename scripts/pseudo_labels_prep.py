from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from base_config import BaseCFG
from fold_data_prep import resolve_cache_file


def _parse_row_id_to_key(row_id: str) -> tuple[str, int]:
    """Parse pseudo row_id into nolabel meta key: (filename, window_idx)."""
    s = str(row_id).strip()
    if not s:
        return "", -1
    p = s.rfind("_")
    if p <= 0:
        return "", -1
    stem = s[:p]
    try:
        end_sec = int(s[p + 1 :])
    except Exception:
        return "", -1
    window_idx = max(0, int(end_sec // 5) - 1)
    return f"{stem}.ogg", window_idx


def _resolve_pseudo_row_weights(
    pseudo_df: pd.DataFrame,
    class_cols: list[str],
    *,
    pseudo_cfg: type[BaseCFG.pseudo],
) -> np.ndarray:
    """Build row-level pseudo trust weights from confidence."""
    probs = pseudo_df[class_cols].to_numpy(dtype=np.float32)
    row_conf = np.max(probs, axis=1).astype(np.float32)
    row_conf = np.clip(row_conf, 0.0, 1.0)
    w = np.power(row_conf, float(max(pseudo_cfg.row_conf_power, 0.0)), dtype=np.float32)
    w *= float(max(pseudo_cfg.lambda_weight, 0.0))
    w = np.clip(w, float(pseudo_cfg.row_weight_min), float(pseudo_cfg.row_weight_max)).astype(np.float32)

    return w


def build_pseudo_training_rows(
    *,
    nl_meta: pd.DataFrame,
    nl_emb: np.ndarray,
    nl_logits: np.ndarray,
    primary_labels: list[str],
    data_cache_dir: Path,
    pseudo_cfg: type[BaseCFG.pseudo],
    train_class_present: np.ndarray | None = None,
    perch_class_mapped: np.ndarray | None = None,
    log_fn: Callable[..., None] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Create pseudo labels/masks aligned by (filename, window_idx), not by row order."""
    # Resolve pseudo CSV directly for better call-trace readability.
    pseudo_csv_path = resolve_cache_file(
        [Path(data_cache_dir) / str(pseudo_cfg.csv_name)],
        "full pseudo labels csv",
    )
    pseudo_df = pd.read_csv(pseudo_csv_path)

    # Rebuild full competition class space:
    # pseudo CSV may drop all-zero class columns to save storage.
    # Here we restore missing classes as zero-probability columns.
    missing_cls = [c for c in primary_labels if c not in pseudo_df.columns]
    if missing_cls:
        missing_df = pd.DataFrame(
            0.0,
            index=pseudo_df.index,
            columns=missing_cls,
            dtype=np.float32,
        )
        pseudo_df = pd.concat([pseudo_df, missing_df], axis=1)

    use_cols = ["row_id"] + primary_labels
    pseudo_df = pseudo_df[use_cols].copy()

    pseudo_keys = pseudo_df["row_id"].astype(str).map(_parse_row_id_to_key)
    pseudo_df["filename"] = pseudo_keys.map(lambda x: x[0])
    pseudo_df["window_idx"] = pseudo_keys.map(lambda x: x[1]).astype(np.int32)
    pseudo_df = pseudo_df.loc[pseudo_df["window_idx"] >= 0].copy()

    # De-duplicate pseudo rows on key to keep merge stable.
    pseudo_df = pseudo_df.drop_duplicates(subset=["filename", "window_idx"], keep="first")
    nl_meta_key = nl_meta.reset_index(drop=True).copy()
    nl_meta_key["meta_idx"] = np.arange(len(nl_meta_key), dtype=np.int64)
    merged = nl_meta_key[["meta_idx", "filename", "window_idx"]].merge(
        pseudo_df,
        on=["filename", "window_idx"],
        how="left",
    )

    probs = merged[primary_labels].fillna(0.0).to_numpy(dtype=np.float32)
    # Optional mix-stage cleanup: suppress low-confidence refilled probabilities so
    # training can recover behavior closer to the original sparse pseudo extraction.
    mix_zero_below_enabled = bool(pseudo_cfg.mix_zero_below_enabled)
    mix_zero_below_thr = float(np.clip(pseudo_cfg.mix_zero_below_thr, 0.0, 1.0))
    mix_zero_before_nnz = 0
    mix_zero_after_nnz = 0
    if mix_zero_below_enabled and mix_zero_below_thr > 0.0:
        mix_zero_before_nnz = int(np.count_nonzero(probs > 0.0))
        probs = np.where(probs >= mix_zero_below_thr, probs, 0.0).astype(np.float32)
        mix_zero_after_nnz = int(np.count_nonzero(probs > 0.0))
        merged.loc[:, primary_labels] = probs

    valid_row = np.ones(len(merged), dtype=bool)

    row_conf = np.max(probs, axis=1).astype(np.float32)
    file_conf_df = pd.DataFrame(
        {
            "filename": merged["filename"].astype(str).to_numpy(),
            "row_conf": row_conf,
            "valid_row": valid_row.astype(bool),
        }
    )
    file_conf = (
        file_conf_df.loc[file_conf_df["valid_row"]]
        .groupby("filename", sort=False)["row_conf"]
        .max()
    )
    file_keep = np.zeros(len(merged), dtype=bool)
    stage1_file_set: set[str] = set()
    stage2_file_set: set[str] = set()
    if bool(pseudo_cfg.stage1_enabled):
        q1 = float(np.clip(pseudo_cfg.stage1_min_conf_quantile, 0.0, 1.0))
        thr1 = float(np.quantile(row_conf[valid_row], q1)) if valid_row.any() else 1.1
        stage1_file_set = set(file_conf.index[file_conf.to_numpy(dtype=np.float32) >= thr1].tolist())
        file_keep |= merged["filename"].astype(str).isin(stage1_file_set).to_numpy()
    if bool(pseudo_cfg.stage2_enabled):
        q2 = float(np.clip(pseudo_cfg.stage2_min_conf_quantile, 0.0, 1.0))
        thr2 = float(np.quantile(row_conf[valid_row], q2)) if valid_row.any() else 1.1
        keep_files_s2 = set(file_conf.index[file_conf.to_numpy(dtype=np.float32) >= thr2].tolist())
        stage2_file_set = keep_files_s2.difference(stage1_file_set)
        file_keep |= merged["filename"].astype(str).isin(stage2_file_set).to_numpy()

    merged_kept = merged.loc[file_keep].reset_index(drop=True)
    b_first_enabled = bool(pseudo_cfg.b_first_enabled)
    b_first_applied = False
    if (
        b_first_enabled
        and train_class_present is not None
        and perch_class_mapped is not None
    ):
        # B-first is applied on the larger valid pool (before stage truncation)
        # to avoid D-dominated stage pre-filter starving B candidates.
        merged_pool = merged.loc[valid_row].reset_index(drop=True)
        if not merged_pool.empty:
            target_rows = int(pseudo_cfg.pseudo_max_rows)
            if target_rows <= 0:
                target_rows = int(len(merged_pool))
            ratio_b = float(np.clip(pseudo_cfg.b_first_b_max_ratio, 0.0, 1.0))
            ratio_c = float(np.clip(pseudo_cfg.b_first_c_max_ratio, 0.0, 1.0))
            b_budget = int(round(target_rows * ratio_b))
            c_budget = int(round(target_rows * ratio_c))
            b_conf_min = float(np.clip(pseudo_cfg.b_first_b_conf_min, 0.0, 1.0))
            c_conf_min = float(np.clip(pseudo_cfg.b_first_c_conf_min, 0.0, 1.0))
            d_conf_min = float(np.clip(pseudo_cfg.b_first_d_conf_min, 0.0, 1.0))

            conf_by_file = (
                merged_pool.assign(_row_conf=np.max(merged_pool[primary_labels].to_numpy(dtype=np.float32), axis=1))
                .groupby("filename", sort=False)["_row_conf"]
                .max()
            )
            row_count_by_file = merged_pool.groupby("filename", sort=False).size().astype(int)
            per_file_cls = merged_pool.groupby("filename", sort=False)[primary_labels].max()
            dom_cls_idx = np.argmax(per_file_cls.to_numpy(dtype=np.float32), axis=1).astype(np.int32)
            present = np.asarray(train_class_present, dtype=bool).reshape(-1)
            mapped = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
            if present.shape[0] != len(primary_labels) or mapped.shape[0] != len(primary_labels):
                raise ValueError("train_class_present/perch_class_mapped length must match primary_labels.")
            grp_code_by_cls = present.astype(np.int8) * 2 + mapped.astype(np.int8)  # A=0,B=1,C=2,D=3
            grp_name = np.array(["A", "B", "C", "D"], dtype=object)
            file_groups = pd.Series(grp_name[grp_code_by_cls[dom_cls_idx]], index=per_file_cls.index, dtype=object)

            selected_files: list[str] = []
            selected_set: set[str] = set()
            selected_rows = 0

            def _pick_files(candidates: list[str], budget_rows: int) -> int:
                nonlocal selected_rows
                added = 0
                for f in candidates:
                    if f in selected_set:
                        continue
                    n_rows = int(row_count_by_file.get(f, 0))
                    if n_rows <= 0:
                        continue
                    if added + n_rows > budget_rows and added > 0:
                        continue
                    selected_files.append(str(f))
                    selected_set.add(str(f))
                    added += n_rows
                    selected_rows += n_rows
                    if added >= budget_rows:
                        break
                return added

            b_files = file_groups.index[file_groups.to_numpy() == "B"].tolist()
            b_files = [f for f in b_files if float(conf_by_file.get(f, 0.0)) >= b_conf_min]
            b_files = sorted(b_files, key=lambda x: float(conf_by_file.get(x, -1.0)), reverse=True)
            _pick_files(b_files, b_budget)

            if selected_rows < target_rows and c_budget > 0:
                c_files = file_groups.index[file_groups.to_numpy() == "C"].tolist()
                c_files = [f for f in c_files if float(conf_by_file.get(f, 0.0)) >= c_conf_min]
                c_files = sorted(c_files, key=lambda x: float(conf_by_file.get(x, -1.0)), reverse=True)
                _pick_files(c_files, c_budget)

            if selected_rows < target_rows:
                d_files = file_groups.index[file_groups.to_numpy() == "D"].tolist()
                d_files = [f for f in d_files if float(conf_by_file.get(f, 0.0)) >= d_conf_min]
                d_files = sorted(d_files, key=lambda x: float(conf_by_file.get(x, -1.0)), reverse=True)
                _pick_files(d_files, target_rows - selected_rows)

            if selected_rows < target_rows:
                all_files = conf_by_file.sort_values(ascending=False, kind="mergesort").index.tolist()
                _pick_files(all_files, target_rows - selected_rows)

            if selected_files:
                merged_kept = merged.loc[merged["filename"].astype(str).isin(selected_files)].reset_index(drop=True)
                b_first_applied = True

                # Rebuild stage file sets inside B-first selected pool for stage weighting semantics.
                probs_sel = merged_kept[primary_labels].fillna(0.0).to_numpy(dtype=np.float32)
                row_conf_sel = np.max(probs_sel, axis=1).astype(np.float32)
                valid_sel = np.ones(len(merged_kept), dtype=bool)
                file_conf_sel = (
                    merged_kept.loc[valid_sel].assign(_row_conf=row_conf_sel[valid_sel])
                    .groupby("filename", sort=False)["_row_conf"]
                    .max()
                )
                stage1_file_set = set()
                stage2_file_set = set()
                if bool(pseudo_cfg.stage1_enabled) and np.any(valid_sel):
                    q1 = float(np.clip(pseudo_cfg.stage1_min_conf_quantile, 0.0, 1.0))
                    thr1 = float(np.quantile(row_conf_sel[valid_sel], q1))
                    stage1_file_set = set(file_conf_sel.index[file_conf_sel.to_numpy(dtype=np.float32) >= thr1].tolist())
                if bool(pseudo_cfg.stage2_enabled) and np.any(valid_sel):
                    q2 = float(np.clip(pseudo_cfg.stage2_min_conf_quantile, 0.0, 1.0))
                    thr2 = float(np.quantile(row_conf_sel[valid_sel], q2))
                    keep_s2 = set(file_conf_sel.index[file_conf_sel.to_numpy(dtype=np.float32) >= thr2].tolist())
                    stage2_file_set = keep_s2.difference(stage1_file_set)

    if merged_kept.empty:
        raise ValueError("Pseudo curriculum filtering produced 0 rows; relax CFG.pseudo thresholds.")
    max_rows = int(pseudo_cfg.pseudo_max_rows)
    if max_rows > 0 and len(merged_kept) > max_rows:
        # Keep full files to preserve ProtoSSM 12-window temporal consistency.
        # Priority: stage1 files first, then stage2 files by confidence.
        conf_by_file = (
            merged_kept.assign(_row_conf=np.max(merged_kept[primary_labels].to_numpy(dtype=np.float32), axis=1))
            .groupby("filename", sort=False)["_row_conf"]
            .max()
        )
        row_count_by_file = merged_kept.groupby("filename", sort=False).size().astype(int)
        stage1_sorted = conf_by_file.loc[conf_by_file.index.isin(stage1_file_set)].sort_values(
            ascending=False, kind="mergesort"
        )
        stage2_sorted = conf_by_file.loc[conf_by_file.index.isin(stage2_file_set)].sort_values(
            ascending=False, kind="mergesort"
        )
        ordered_files = stage1_sorted.index.tolist() + stage2_sorted.index.tolist()
        selected_files: list[str] = []
        acc_rows = 0
        for fname in ordered_files:
            n_rows = int(row_count_by_file.get(fname, 0))
            if n_rows <= 0:
                continue
            if acc_rows + n_rows > max_rows and selected_files:
                continue
            selected_files.append(str(fname))
            acc_rows += n_rows
            if acc_rows >= max_rows:
                break
        if not selected_files and len(ordered_files) > 0:
            selected_files = [str(ordered_files[0])]
        merged_kept = merged_kept.loc[merged_kept["filename"].astype(str).isin(selected_files)].reset_index(drop=True)
        selected_file_set = set(merged_kept["filename"].astype(str).unique().tolist())
        stage1_file_set = stage1_file_set.intersection(selected_file_set)
        stage2_file_set = stage2_file_set.intersection(selected_file_set)
    probs_kept = merged_kept[primary_labels].to_numpy(dtype=np.float32)
    row_weights = _resolve_pseudo_row_weights(merged_kept, primary_labels, pseudo_cfg=pseudo_cfg)
    is_stage1 = merged_kept["filename"].astype(str).isin(stage1_file_set).to_numpy(dtype=bool)
    stage1_rows = int(np.sum(is_stage1))
    stage2_rows = int(len(merged_kept) - stage1_rows)
    stage_scale = np.where(
        is_stage1,
        float(pseudo_cfg.stage1_weight_scale),
        float(pseudo_cfg.stage2_weight_scale),
    ).astype(np.float32)
    row_weights = np.clip(
        row_weights * stage_scale,
        float(pseudo_cfg.row_weight_min),
        float(pseudo_cfg.row_weight_max),
    ).astype(np.float32)

    idx_keep = merged_kept["meta_idx"].to_numpy(dtype=np.int64)
    pseudo_meta = nl_meta.iloc[idx_keep].reset_index(drop=True)
    pseudo_emb = nl_emb[idx_keep].astype(np.float32)
    pseudo_logits = nl_logits[idx_keep].astype(np.float32)
    pseudo_labels = probs_kept.astype(np.float32)
    pseudo_masks = row_weights.reshape(-1, 1).astype(np.float32)

    if log_fn is not None:
        matched = int(np.sum(merged["row_id"].notna().to_numpy()))
        log_fn(
            f"[pseudo] aligned by (filename, window_idx): matched={matched}/{len(nl_meta)} "
            f"({matched / max(len(nl_meta), 1):.2%}) from {Path(pseudo_csv_path).name}"
        )
        if mix_zero_below_enabled and mix_zero_below_thr > 0.0:
            dropped = max(mix_zero_before_nnz - mix_zero_after_nnz, 0)
            drop_ratio = (dropped / max(mix_zero_before_nnz, 1)) if mix_zero_before_nnz > 0 else 0.0
            log_fn(
                f"[pseudo] mix_zero_below applied: thr={mix_zero_below_thr:.4f} "
                f"nnz={mix_zero_before_nnz}->{mix_zero_after_nnz} drop={drop_ratio:.2%}"
            )
    return pseudo_meta, pseudo_emb, pseudo_logits, pseudo_labels, pseudo_masks, idx_keep, stage1_rows, stage2_rows


def log_pseudo_merge_diagnostics(
    *,
    tr_meta_base: pd.DataFrame,
    tr_meta_proto: pd.DataFrame,
    tr_meta_probe: pd.DataFrame,
    pseudo_meta: pd.DataFrame,
    pseudo_labels: np.ndarray,
    pseudo_masks: np.ndarray,
    use_pseudo_for_proto: bool,
    use_pseudo_for_probe: bool,
    stage1_rows: int,
    stage2_rows: int,
    train_class_present_base: np.ndarray,
    perch_class_mapped: np.ndarray,
    pseudo_cfg: type[BaseCFG.pseudo],
    log_fn: Callable[..., None] | None = None,
) -> None:
    """Log pseudo merge diagnostics for branch usage, class-group mix, and C-group confidence."""
    if log_fn is None:
        return

    base_file_count = int(tr_meta_base["filename"].nunique()) if "filename" in tr_meta_base.columns else int(len(tr_meta_base))
    pseudo_file_count = int(pseudo_meta["filename"].nunique()) if "filename" in pseudo_meta.columns else 0
    base_row_count = int(len(tr_meta_base))
    pseudo_row_count = int(len(pseudo_meta))
    proto_total_rows = int(len(tr_meta_proto))
    probe_total_rows = int(len(tr_meta_probe))
    pseudo_ratio_vs_base_rows = float(pseudo_row_count / max(base_row_count, 1))
    pseudo_ratio_in_proto_rows = float(pseudo_row_count / max(proto_total_rows, 1)) if use_pseudo_for_proto else 0.0
    pseudo_ratio_in_probe_rows = float(pseudo_row_count / max(probe_total_rows, 1)) if use_pseudo_for_probe else 0.0
    pseudo_ratio_vs_base_files = float(pseudo_file_count / max(base_file_count, 1))

    # Group pseudo rows by dominant class group (A/B/C/D) for quick distribution diagnostics.
    mapped_cls = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
    present_cls = np.asarray(train_class_present_base, dtype=bool).reshape(-1)
    cls_group_code = (
        present_cls.astype(np.int8) * 2 + mapped_cls.astype(np.int8)
    )  # A=0(no/no), B=1(no/perch), C=2(train/no), D=3(train/perch)
    pseudo_group_rows = {"A": 0, "B": 0, "C": 0, "D": 0}
    pseudo_group_unique_classes = {"B": 0, "D": 0}
    c_group_positive_rate = 0.0
    c_group_mean_prob = 0.0
    if pseudo_row_count > 0:
        pseudo_probs = np.asarray(pseudo_labels, dtype=np.float32)
        dom_cls = np.argmax(pseudo_probs, axis=1)
        dom_code = cls_group_code[dom_cls]
        pseudo_group_rows["A"] = int(np.sum(dom_code == 0))
        pseudo_group_rows["B"] = int(np.sum(dom_code == 1))
        pseudo_group_rows["C"] = int(np.sum(dom_code == 2))
        pseudo_group_rows["D"] = int(np.sum(dom_code == 3))
        pseudo_group_unique_classes["B"] = int(np.unique(dom_cls[dom_code == 1]).shape[0])
        pseudo_group_unique_classes["D"] = int(np.unique(dom_cls[dom_code == 3]).shape[0])

        # C-group pseudo diagnostics:
        # - positive rate: share of (row, class) entries above fixed threshold 0.01 for C-group classes
        # - mean prob: average predicted probability over all C-group entries
        c_cls_mask = cls_group_code == 2
        c_cols = np.where(c_cls_mask)[0]
        if c_cols.size > 0:
            c_probs = pseudo_probs[:, c_cols]
            c_pos_thr = 0.5
            c_group_positive_rate = float(np.mean(c_probs > c_pos_thr))
            c_group_mean_prob = float(np.mean(c_probs))

    log_fn(
        f"[pseudo] branch usage: proto={use_pseudo_for_proto}, probe={use_pseudo_for_probe}; "
        f"pseudo_rows={len(pseudo_meta)}, row_w_mean={float(np.mean(pseudo_masks)):.4f}, "
        f"row_w_p10={float(np.quantile(pseudo_masks, 0.10)):.4f}, row_w_p90={float(np.quantile(pseudo_masks, 0.90)):.4f}"
    )
    log_fn(
        f"[pseudo] files base={base_file_count}, pseudo={pseudo_file_count}, "
        f"pseudo/base_files={pseudo_ratio_vs_base_files:.2%}; rows base={base_row_count}, pseudo={pseudo_row_count}, "
        f"pseudo/base_rows={pseudo_ratio_vs_base_rows:.2%}"
    )
    log_fn(
        f"[pseudo] mix ratio in training rows: proto={pseudo_ratio_in_proto_rows:.2%}, probe={pseudo_ratio_in_probe_rows:.2%}; "
        f"stage1_rows={stage1_rows}, stage2_rows={stage2_rows}"
    )
    log_fn(
        f"[pseudo] mixed rows by dominant class group: "
        f"A={pseudo_group_rows['A']} B={pseudo_group_rows['B']} "
        f"C={pseudo_group_rows['C']} D={pseudo_group_rows['D']}"
    )
    log_fn(
        f"[pseudo] selected dominant classes in groups: "
        f"B_unique_classes={pseudo_group_unique_classes['B']} "
        f"D_unique_classes={pseudo_group_unique_classes['D']}"
    )
    log_fn(
        f"[pseudo] C-group pseudo stats: "
        f"positive_rate@>0.5="
        f"{c_group_positive_rate:.4f} "
        f"mean_prob={c_group_mean_prob:.6f}"
    )
