from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bc2026_utils import PERCH_MODEL_DIR, build_train_perch_class_groups  # type: ignore
import env_utils
from fold_data_prep import load_perch_cache, resolve_cache_file  # type: ignore


@dataclass
class ExtractCfg:
    # Base vertical keep ratio per class before reliability adjustment.
    q_base: float = 0.20
    # Reliability-to-ratio slope for vertical filtering.
    # Higher k_r => stronger adaptation by class reliability r(c).
    k_r: float = 0.25
    # Lower bound of per-class vertical keep ratio q_c.
    q_min: float = 0.1
    # Upper bound of per-class vertical keep ratio q_c.
    q_max: float = 0.3
    # Extra floor for no-train classes (A/B groups) to prevent over-pruning.
    q_no_train_floor: float = 0.1
    # Reliability mapping lower bound: r(c) in [r_min, r_max].
    r_min: float = 0.6
    # Reliability mapping upper bound: r(c) in [r_min, r_max].
    r_max: float = 1.2
    # Numerical stability epsilon used in divisions/normalization.
    eps: float = 1e-6
    # Final optional confidence gate after vertical+horizontal filtering:
    # approximate de-bias from file-level top1-mean style post-processing.
    recover_gate_enabled: bool = True
    # Recovery mode:
    # - file_class: per (file, class) inverse recovery using sqrt(max_post(file,class))
    # - class_global: per-class multiplicative recovery using global class factor
    recover_gate_mode: str = "class_global"
    # Vertical probability threshold after recovery.
    # Final keep requires BOTH percentile keep and recovered prob >= min_prob_keep.
    min_prob_keep: float = 0.80
    # Final pseudo label value mode written to output:
    # - post: keep original post-processed probabilities
    # - recovered: keep recovered probabilities from recover_gate_mode
    # - blend: lambda * recovered + (1-lambda) * post
    pseudo_output_mode: str = "recovered"
    pseudo_blend_lambda: float = 0.7
    # Optional soft backfill after hard filtering:
    # for entries pruned by vertical filter (+recover gate),
    # restore recovered probability if it is above this threshold.
    backfill_enabled: bool = True
    backfill_min_prob: float = 0.10


def _runtime_paths() -> tuple[Path, Path, Path]:
    """Align BASE/DATA_CACHE_DIR/OUTPUT_DIR with train-infer script semantics."""
    base = Path("/kaggle/input/competitions/birdclef-2026")
    data_cache_dir = Path("/kaggle/input/datasets/shane18/birdclef2026-cache")
    output_dir = Path("/kaggle/working")
    if not env_utils.IS_KAGGLE:
        base = ROOT_DIR / "data"
        data_cache_dir = ROOT_DIR / "outputs" / "birdclef2026_cache"
        output_dir = ROOT_DIR / "outputs" / "vnew"
    return base, data_cache_dir, output_dir


def _resolve_output_dir() -> Path:
    # Reuse runtime path contract from train-infer.
    _base, _cache, out_dir = _runtime_paths()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _rank_pct_1d(x: np.ndarray) -> np.ndarray:
    n = int(x.shape[0])
    if n <= 1:
        return np.zeros_like(x, dtype=np.float32)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(n, dtype=np.float32) / float(n - 1)
    return ranks


def _safe_minmax_norm(x: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo = float(np.min(x))
    hi = float(np.max(x))
    if hi - lo <= eps:
        return np.zeros_like(x, dtype=np.float32)
    return (x - lo) / float(hi - lo + eps)


def _parse_row_id(row_id: str) -> tuple[str, int]:
    s = str(row_id)
    p = s.rfind("_")
    if p <= 0:
        return s, 0
    stem = s[:p]
    try:
        end_sec = int(s[p + 1 :])
        win = max(0, (end_sec // 5) - 1)
    except Exception:
        win = 0
    return stem, win


def _build_train_presence_and_groups(primary_labels: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    n_classes = len(primary_labels)
    base, data_cache_dir, _out = _runtime_paths()
    tr_meta_path = resolve_cache_file([data_cache_dir / "soundscapes_meta.parquet"], "train meta parquet")
    tr_npz_path = resolve_cache_file([data_cache_dir / "soundscapes_perch_cache.npz"], "train perch cache npz")
    _tr_meta, _tr_emb, _tr_logits, tr_labels, tr_masks = load_perch_cache(tr_meta_path, tr_npz_path)
    mask_col = tr_masks.reshape(-1, 1).astype(np.float32)
    train_class_present = ((tr_labels.astype(np.float32) * mask_col).sum(axis=0) > 0.0).astype(bool)

    taxonomy_csv = base / "taxonomy.csv"
    taxonomy_df = pd.read_csv(taxonomy_csv)

    # Robust Perch mapping for both local/Kaggle:
    # do not rely on IS_IN_LOCAL env; explicitly resolve labels.csv candidates.
    labels_candidates = [
        ROOT_DIR / "data" / "perch_v2_labels.csv",  # local project copy
        Path(PERCH_MODEL_DIR) / "assets" / "labels.csv",  # Kaggle Perch model assets
    ]
    labels_path = None
    for p in labels_candidates:
        if p.exists():
            labels_path = p
            break

    if labels_path is None:
        perch_class_mapped = np.zeros(n_classes, dtype=bool)
    else:
        bc_labels = pd.read_csv(labels_path).reset_index().rename(
            columns={"index": "bc_index", "inat2024_fsd50k": "scientific_name"}
        )
        no_label_index = len(bc_labels)
        tax = taxonomy_df[["primary_label", "scientific_name"]].copy()
        tax["scientific_name"] = tax["scientific_name"].astype(str)
        bc_lookup = bc_labels[["bc_index", "scientific_name"]].copy()
        bc_lookup["scientific_name"] = bc_lookup["scientific_name"].astype(str)
        mapping = tax.merge(bc_lookup, on="scientific_name", how="left")
        mapping["bc_index"] = mapping["bc_index"].fillna(no_label_index).astype(int)
        label_to_bc = mapping.set_index("primary_label")["bc_index"]
        bc_indices = np.array(
            [int(label_to_bc.get(c, no_label_index)) for c in primary_labels],
            dtype=np.int32,
        )
        perch_class_mapped = (bc_indices != no_label_index)

    groups = build_train_perch_class_groups(train_class_present, perch_class_mapped)
    return train_class_present, perch_class_mapped, groups


def _build_r_from_auc(primary_labels: list[str], output_dir: Path, cfg: ExtractCfg) -> tuple[np.ndarray, np.ndarray]:
    n_classes = len(primary_labels)
    r_auc = np.full(n_classes, np.nan, dtype=np.float32)
    available = np.zeros(n_classes, dtype=bool)

    def _apply_auc_series(auc_by_label: dict[str, float]) -> None:
        vals: list[float] = []
        idxs: list[int] = []
        for ci, lb in enumerate(primary_labels):
            if lb in auc_by_label:
                v = float(auc_by_label[lb])
                if np.isfinite(v):
                    vals.append(v)
                    idxs.append(ci)
        if not vals:
            return
        arr = np.asarray(vals, dtype=np.float32)
        lo = float(np.quantile(arr, 0.05))
        hi = float(np.quantile(arr, 0.95))
        arr_clip = np.clip(arr, lo, hi)
        auc_norm = _safe_minmax_norm(arr_clip, cfg.eps)
        mapped = (cfg.r_min + (cfg.r_max - cfg.r_min) * auc_norm).astype(np.float32)
        for ci, rv in zip(idxs, mapped):
            r_auc[int(ci)] = rv
            available[int(ci)] = True

    diag_path = output_dir / "stacking_class_diagnostics.csv"
    if diag_path.exists():
        d = pd.read_csv(diag_path)
        if "class_idx" in d.columns:
            auc_col = "class_auc_stacked" if "class_auc_stacked" in d.columns else (
                "class_auc_baseline" if "class_auc_baseline" in d.columns else None
            )
            if auc_col is not None:
                valid = d[["class_idx", auc_col]].dropna()
                if not valid.empty:
                    auc_map = {
                        str(primary_labels[int(ci)]): float(v)
                        for ci, v in zip(valid["class_idx"].astype(int).tolist(), valid[auc_col].astype(float).tolist())
                        if 0 <= int(ci) < n_classes and np.isfinite(float(v))
                    }
                    _apply_auc_series(auc_map)

    # Fallback: labels_auc.csv (wide format with metric row + class columns).
    if not bool(available.any()):
        labels_auc_path = output_dir / "labels_auc.csv"
        if labels_auc_path.exists():
            la = pd.read_csv(labels_auc_path)
            if "metric" in la.columns:
                metric_priority = ["auc_fused", "auc_proto", "auc_cab", "auc_perch"]
                auc_map: dict[str, float] = {}
                for m in metric_priority:
                    mrow = la.loc[la["metric"] == m]
                    if mrow.empty:
                        continue
                    row = mrow.iloc[0]
                    for lb in primary_labels:
                        if lb in row.index:
                            v = row[lb]
                            if pd.notna(v) and np.isfinite(float(v)):
                                auc_map[lb] = float(v)
                    if auc_map:
                        break
                if auc_map:
                    _apply_auc_series(auc_map)
    return r_auc, available


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract pseudo labels from nolabels predictions.")
    parser.add_argument("--input-csv", type=str, default="", help="Path to nolabels predictions CSV.")
    parser.add_argument("--output-dir", type=str, default="", help="Override OUTPUT_DIR.")
    parser.add_argument(
        "--preserve-input-probs",
        action="store_true",
        help="Use input probabilities as output values by disabling recovery and setting output mode to post.",
    )
    args = parser.parse_args()

    cfg = ExtractCfg()
    if bool(args.preserve_input_probs):
        cfg.recover_gate_enabled = False
        cfg.pseudo_output_mode = "post"
    output_dir = Path(args.output_dir) if args.output_dir else _resolve_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    input_csv = Path(args.input_csv) if args.input_csv else (output_dir / "nolabels_preds.csv")
    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {input_csv}")

    pred_df = pd.read_csv(input_csv)
    if "row_id" not in pred_df.columns:
        raise ValueError("Input CSV must contain row_id column.")
    class_cols = [c for c in pred_df.columns if c != "row_id"]
    if not class_cols:
        raise ValueError("Input CSV has no class probability columns.")

    probs = pred_df[class_cols].to_numpy(dtype=np.float32)
    n_rows, n_classes = probs.shape
    row_ids = pred_df["row_id"].astype(str).to_numpy()
    filenames: list[str] = []
    win_idx: list[int] = []
    file_to_rows: dict[str, list[int]] = {}
    for i, rid in enumerate(row_ids.tolist()):
        fn, wi = _parse_row_id(rid)
        filenames.append(fn)
        win_idx.append(wi)
        file_to_rows.setdefault(fn, []).append(i)

    train_class_present, _perch_class_mapped, group_idx_map = _build_train_presence_and_groups(class_cols)
    class_group = np.full(n_classes, "D", dtype=object)
    for g_name, idx in group_idx_map.items():
        class_group[np.asarray(idx, dtype=np.int32)] = g_name
    # Early probability recovery (single pass): recover first, then filter.
    recovered_scores = probs.copy().astype(np.float32)
    if bool(cfg.recover_gate_enabled):
        mode = str(cfg.recover_gate_mode).strip().lower()
        if mode == "file_class":
            for _fn, idxs in file_to_rows.items():
                ii = np.asarray(idxs, dtype=np.int32)
                if ii.size == 0:
                    continue
                block = probs[ii, :]  # post-processed probabilities
                max_post = np.max(block, axis=0)
                max_raw_hat = np.sqrt(np.maximum(max_post, float(cfg.eps))).astype(np.float32)
                p_raw_hat = block / np.maximum(max_raw_hat[None, :], float(cfg.eps))
                recovered_scores[ii, :] = np.clip(p_raw_hat, 0.0, 1.0).astype(np.float32)
        elif mode == "class_global":
            class_factor = np.max(probs, axis=0).astype(np.float32)
            class_factor = np.sqrt(np.maximum(class_factor, float(cfg.eps))).astype(np.float32)
            p_raw_hat = probs / np.maximum(class_factor[None, :], float(cfg.eps))
            recovered_scores = np.clip(p_raw_hat, 0.0, 1.0).astype(np.float32)
        else:
            raise ValueError(
                f"Unsupported recover_gate_mode={cfg.recover_gate_mode!r}; "
                "use 'file_class' or 'class_global'."
            )
    probs_work = recovered_scores if bool(cfg.recover_gate_enabled) else probs

    u = np.zeros_like(probs_work, dtype=np.float32)
    s2 = np.zeros(n_classes, dtype=np.float32)
    for c in range(n_classes):
        col = probs_work[:, c]
        u[:, c] = _rank_pct_1d(col)
        p95 = float(np.quantile(col, 0.95))
        p50 = float(np.quantile(col, 0.50))
        s2[c] = max(0.0, p95 - p50)
    s2_rank = _rank_pct_1d(s2)

    r_auc, has_auc = _build_r_from_auc(class_cols, output_dir, cfg)
    r_proxy = (cfg.r_min + (cfg.r_max - cfg.r_min) * s2_rank).astype(np.float32)
    r = np.where(has_auc, r_auc, r_proxy).astype(np.float32)
    fallback_mask = ~np.isfinite(r)
    if bool(fallback_mask.any()):
        r[fallback_mask] = 1.0

    q = np.clip(cfg.q_base - cfg.k_r * (r - 1.0), cfg.q_min, cfg.q_max).astype(np.float32)
    ab_mask = ~train_class_present
    q[ab_mask] = np.maximum(q[ab_mask], float(cfg.q_no_train_floor))

    u_keep = u >= (1.0 - q[None, :])
    u_after_v = np.where(u_keep, u, 0.0).astype(np.float32)

    # Vertical-only filtering with added recovered-prob threshold.
    prob_keep = probs_work >= float(np.clip(cfg.min_prob_keep, 0.0, 1.0))
    final_keep = u_keep & prob_keep
    post_recover_drop_rate = 0.0
    recover_gate_all_dropped_fallback = False

    output_mode = str(cfg.pseudo_output_mode).strip().lower()
    if output_mode == "post":
        probs_for_output = probs.astype(np.float32)
    elif output_mode == "recovered":
        probs_for_output = recovered_scores.astype(np.float32)
    elif output_mode == "blend":
        lam = float(np.clip(cfg.pseudo_blend_lambda, 0.0, 1.0))
        probs_for_output = (lam * recovered_scores + (1.0 - lam) * probs).astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported pseudo_output_mode={cfg.pseudo_output_mode!r}; use 'post', 'recovered', or 'blend'."
        )

    pseudo_probs = np.where(final_keep, probs_for_output, 0.0).astype(np.float32)
    pseudo_mask = (final_keep.sum(axis=1) > 0).astype(np.int8)

    # Drop entire files where all 12 windows are filtered out (all-zero windows).
    # Keep per-file temporal consistency for remaining files.
    file_keep = pd.Series(pseudo_mask, index=np.asarray(filenames, dtype=object)).groupby(level=0).max()
    keep_file_set = set(file_keep.index[file_keep.values > 0].tolist())
    keep_rows = np.asarray([fn in keep_file_set for fn in filenames], dtype=bool)
    # Additional compaction: remove all-zero rows (pseudo_mask == 0) to reduce output size.
    keep_rows = keep_rows & (pseudo_mask > 0)

    row_ids = row_ids[keep_rows]
    filenames = [fn for fn, kf in zip(filenames, keep_rows.tolist()) if kf]
    win_idx = np.asarray(win_idx, dtype=np.int32)[keep_rows]
    pseudo_probs = pseudo_probs[keep_rows]
    pseudo_mask = pseudo_mask[keep_rows]
    final_keep = final_keep[keep_rows]
    u_after_v = u_after_v[keep_rows]
    n_rows_out = int(keep_rows.sum())

    # Keep all class columns (including all-zero columns) for stable schema.
    keep_class_mask = np.ones(n_classes, dtype=bool)
    class_cols_out = [c for c, kf in zip(class_cols, keep_class_mask.tolist()) if kf]
    pseudo_probs_out = pseudo_probs[:, keep_class_mask]
    recovered_scores_out = recovered_scores[keep_rows][:, keep_class_mask]

    # Optional soft backfill at final export stage:
    # only adjust zeroed values, never change row/column selection (shape invariant).
    backfill_restore_rate = 0.0
    backfill_filled_entries = 0
    backfill_floor_zeroed_entries = 0
    thr = float(np.clip(cfg.backfill_min_prob, 0.0, 1.0))
    if bool(cfg.backfill_enabled):
        zero_mask_out = pseudo_probs_out <= float(cfg.eps)
        fill_mask_out = zero_mask_out & (recovered_scores_out >= thr)
        if bool(fill_mask_out.any()):
            pseudo_probs_out = np.where(fill_mask_out, recovered_scores_out, pseudo_probs_out).astype(np.float32)
            backfill_filled_entries = int(fill_mask_out.sum())
        backfill_restore_rate = float(backfill_filled_entries / max(int(pseudo_probs_out.size), 1))
    # Enforce a consistent final export floor regardless of backfill switch:
    # all non-zero probabilities must be >= backfill_min_prob.
    below_floor_mask = (pseudo_probs_out > float(cfg.eps)) & (pseudo_probs_out < thr)
    if bool(below_floor_mask.any()):
        pseudo_probs_out = np.where(below_floor_mask, 0.0, pseudo_probs_out).astype(np.float32)
        backfill_floor_zeroed_entries = int(below_floor_mask.sum())

    out_df = pd.DataFrame(pseudo_probs_out, columns=class_cols_out)
    out_df.insert(0, "pseudo_mask", pseudo_mask.astype(np.int8))
    out_df.insert(0, "window_idx", win_idx.astype(np.int32))
    out_df.insert(0, "row_id", row_ids)
    out_path = output_dir / "pseudo_labels_probs.csv"
    out_df.to_csv(out_path, index=False)

    # Additional export: keep only files with complete 12-window slices.
    out_df_full_tmp = out_df.copy()
    out_df_full_tmp["_filename"] = np.asarray(filenames, dtype=object)
    full_counts = out_df_full_tmp.groupby("_filename", sort=False).size()
    full_files = set(full_counts[full_counts == 12].index.tolist())
    full_df = out_df_full_tmp.loc[out_df_full_tmp["_filename"].isin(full_files)].drop(columns=["_filename"])
    full_out_path = output_dir / "full_pseudo_labels_probs.csv"
    full_df.to_csv(full_out_path, index=False)

    labels_per_row = final_keep.sum(axis=1).astype(np.int32)
    kept_rows = labels_per_row > 0
    topn_trunc_rate = 0.0
    second_drop_rate = 0.0
    group_counts = {}
    sel_counts = final_keep.sum(axis=0).astype(np.int64)
    total_sel = int(sel_counts.sum())
    for g_name in ("A", "B", "C", "D"):
        idx = np.where(class_group == g_name)[0]
        g_cnt = int(sel_counts[idx].sum()) if len(idx) > 0 else 0
        group_counts[g_name] = float(g_cnt / max(total_sel, 1))

    window_keep_ratio = float(kept_rows.mean()) if labels_per_row.size > 0 else 0.0
    file_keep_ratio = (
        float(pd.Series(pseudo_mask, index=filenames).groupby(level=0).max().mean())
        if len(filenames) > 0
        else 0.0
    )
    labels_per_window_p50 = float(np.quantile(labels_per_row, 0.5)) if labels_per_row.size > 0 else 0.0
    labels_per_window_p90 = float(np.quantile(labels_per_row, 0.9)) if labels_per_row.size > 0 else 0.0

    summary: dict[str, Any] = {
        "input_csv": str(input_csv),
        "output_csv": str(out_path),
        "full_output_csv": str(full_out_path),
        "n_rows_input": int(n_rows),
        "n_rows_output": int(n_rows_out),
        "n_files_output": int(len(set(filenames))),
        "n_rows_full_output": int(len(full_df)),
        "n_files_full_output": int(len(full_files)),
        "n_classes": int(n_classes),
        "n_classes_output": int(len(class_cols_out)),
        "window_keep_ratio": window_keep_ratio,
        "file_keep_ratio": file_keep_ratio,
        "mean_labels_per_kept_window": float(labels_per_row[kept_rows].mean()) if bool(kept_rows.any()) else 0.0,
        "labels_per_window_p50": labels_per_window_p50,
        "labels_per_window_p90": labels_per_window_p90,
        "topn_truncation_rate": topn_trunc_rate,
        "second_filter_drop_rate": second_drop_rate,
        "post_recover_drop_rate": post_recover_drop_rate,
        "recover_gate_all_dropped_fallback": bool(recover_gate_all_dropped_fallback),
        "backfill_restore_rate": backfill_restore_rate,
        "backfill_filled_entries": int(backfill_filled_entries),
        "backfill_floor_zeroed_entries": int(backfill_floor_zeroed_entries),
        "group_share": group_counts,
        "reliability_fallback_class_count": int(np.sum(fallback_mask)),
        "config": cfg.__dict__,
    }
    summary_path = output_dir / "pseudo_diag_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    by_class = pd.DataFrame(
        {
            "class_idx": np.arange(n_classes, dtype=np.int32),
            "primary_label": np.asarray(class_cols, dtype=object),
            "group": class_group,
            "train_class_present": train_class_present.astype(np.int8),
            "r": r,
            "q_c": q,
            "s2_rank": s2_rank,
            "has_auc": has_auc.astype(np.int8),
            "class_nonzero_count": sel_counts,
            "class_keep_ratio": (sel_counts / float(n_rows)).astype(np.float32),
        }
    )
    by_class_path = output_dir / "pseudo_diag_by_class.csv"
    by_class.to_csv(by_class_path, index=False)

    print(f"[pseudo] saved: {out_path}")
    print(f"[pseudo] diagnostics: {summary_path}, {by_class_path}")


if __name__ == "__main__":
    main()

