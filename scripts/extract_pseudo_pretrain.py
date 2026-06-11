"""
Extract a pseudo-pretrain subset from nolabels prediction CSV.

Pipeline:
1. Load nolabels_preds CSV (default: outputs/birdclef2026_cache/nolabels_preds_v251.csv).
2. Per-class percentile rank normalization across all rows (rank space).
3. Per (site, date, hour): keep at most N recordings spread across distinct times in that hour.
4. Per exact time: keep top-K files when multiple recordings share the same timestamp.
5. Per (site, calendar month 01-12, exact time): keep at most M recordings spread across dates (any year).
6. Export all window rows for selected files to outputs/pseudo_pretrain/pseudo_labels.csv.
7. Copy matching soundscapes from data/train_soundscapes to pseudo_soundscapes/.
   By default the output soundscapes folder is cleared before copy (use --no-clean-audio to keep incremental behavior).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import env_utils  # noqa: E402

N_WINDOWS = 12


def _default_paths() -> tuple[Path, Path, Path]:
    """Resolve default input CSV, output dir, and train soundscapes dir."""
    if env_utils.IS_KAGGLE:
        data_cache_dir = Path("/kaggle/input/datasets/shane18/birdclef2026-cache")
        base = Path("/kaggle/input/competitions/birdclef-2026")
        output_dir = Path("/kaggle/working/pseudo_pretrain")
    else:
        data_cache_dir = ROOT_DIR / "outputs" / "birdclef2026_cache"
        base = ROOT_DIR / "data"
        output_dir = ROOT_DIR / "outputs" / "pseudo_pretrain"
    input_csv = data_cache_dir / "nolabels_preds_v251.csv"
    soundscapes_dir = base / "train_soundscapes"
    return input_csv, output_dir, soundscapes_dir


def _parse_row_id(row_id: str) -> tuple[str, int]:
    """Parse row_id into (filename_stem, window_idx)."""
    s = str(row_id).strip()
    p = s.rfind("_")
    if p <= 0:
        return s, -1
    stem = s[:p]
    try:
        end_sec = int(s[p + 1 :])
    except ValueError:
        return stem, -1
    window_idx = max(0, int(end_sec // 5) - 1)
    return stem, window_idx


def time_hhmmss_to_seconds(time_utc: str) -> int:
    """Parse HHMMSS (or shorter) UTC time token into seconds since midnight."""
    t = str(time_utc).strip().zfill(6)
    if len(t) < 6 or not t.isdigit():
        return 0
    hours = int(t[0:2])
    minutes = int(t[2:4])
    seconds = int(t[4:6])
    return hours * 3600 + minutes * 60 + seconds


def time_to_hour_id(time_utc: str) -> str:
    """Hour bucket (00-23) from HHMMSS time token."""
    t = str(time_utc).strip().zfill(6)
    if len(t) < 2 or not t.isdigit():
        return "00"
    return t[0:2]


def date_to_calendar_month(date_yyyymmdd: str) -> str:
    """Seasonal month bucket MM (01-12) from YYYYMMDD; year is ignored."""
    d = str(date_yyyymmdd).strip()
    if len(d) >= 6 and d.isdigit():
        return d[4:6]
    return "00"


def _parse_soundscape_key(filename_stem: str) -> tuple[str, str, str] | None:
    """
    Parse BC2026_Train_<id>_<site>_<date>_<time> stem into (site, date, time).
    Returns None when the pattern does not match.
    """
    parts = str(filename_stem).split("_")
    if len(parts) < 6:
        return None
    if parts[0] != "BC2026" or parts[1] not in ("Train", "Test"):
        return None
    site = parts[3]
    date = parts[4]
    time_utc = parts[5]
    return site, date, time_utc


def rerank_soft_targets(probs: np.ndarray, *, rank_eps: float) -> np.ndarray:
    """Per-class percentile rank in (0, 1) across all rows (same as bc2026-pseudo-train)."""
    flat = np.asarray(probs, dtype=np.float32).reshape(-1, probs.shape[-1])
    eps_v = float(np.clip(rank_eps, 1e-7, 0.49))
    ranked = (
        pd.DataFrame(flat)
        .rank(axis=0, method="average", pct=True)
        .to_numpy(dtype=np.float32)
    )
    return np.clip(ranked, eps_v, 1.0 - eps_v).astype(np.float32)


def _build_file_table(
    row_ids: np.ndarray,
    rank_probs: np.ndarray,
    *,
    require_full_windows: bool,
) -> pd.DataFrame:
    """Aggregate per-file max rank and grouping keys."""
    filenames: list[str] = []
    window_idxs: list[int] = []
    sites: list[str] = []
    dates: list[str] = []
    times: list[str] = []
    file_max_rank: list[float] = []

    file_to_rows: dict[str, list[int]] = {}
    for i, rid in enumerate(row_ids.tolist()):
        stem, win = _parse_row_id(rid)
        if win < 0:
            continue
        fn = f"{stem}.ogg"
        filenames.append(fn)
        window_idxs.append(win)
        file_to_rows.setdefault(fn, []).append(i)
        key = _parse_soundscape_key(stem)
        if key is None:
            sites.append("")
            dates.append("")
            times.append("")
        else:
            sites.append(key[0])
            dates.append(key[1])
            times.append(key[2])

    row_max_rank = np.max(rank_probs, axis=1).astype(np.float32)
    records: list[dict[str, Any]] = []
    for fn, idxs in file_to_rows.items():
        ii = np.asarray(idxs, dtype=np.int32)
        n_win = int(len(ii))
        if require_full_windows and n_win != N_WINDOWS:
            continue
        stem = fn[:-4] if fn.endswith(".ogg") else fn
        key = _parse_soundscape_key(stem)
        if key is None:
            continue
        site, date, time_utc = key
        records.append(
            {
                "filename": fn,
                "site": site,
                "date": date,
                "time": time_utc,
                "time_sec": time_hhmmss_to_seconds(time_utc),
                "site_date_key": f"{site}_{date}",
                "n_windows": n_win,
                "file_max_rank": float(np.max(row_max_rank[ii])),
            }
        )
    if not records:
        return pd.DataFrame(
            columns=[
                "filename",
                "site",
                "date",
                "time",
                "time_sec",
                "site_date_key",
                "n_windows",
                "file_max_rank",
            ]
        )
    return pd.DataFrame.from_records(records)


def select_spread_uniform_rows(ordered_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Pick k rows from a sorted table with evenly spaced indices (maximize range coverage)."""
    if ordered_df.empty:
        return ordered_df.copy()
    pick_k = max(1, int(k))
    n = int(len(ordered_df))
    if n <= pick_k:
        return ordered_df.copy()
    if pick_k == 1:
        return ordered_df.iloc[[n // 2]].copy()
    pick_idx = [int(round(i * (n - 1) / (pick_k - 1))) for i in range(pick_k)]
    pick_idx = sorted(set(pick_idx))
    return ordered_df.iloc[pick_idx].copy()


def select_spread_time_slots(time_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Pick k time slots with representative times spread across the available range."""
    if time_df.empty:
        return time_df.copy()
    ordered = time_df.sort_values("time_sec_rep", kind="mergesort").reset_index(drop=True)
    return select_spread_uniform_rows(ordered, k)


def select_files_two_tier(
    file_df: pd.DataFrame,
    *,
    max_per_hour: int,
    top_k: int,
) -> pd.DataFrame:
    """
    Two-tier selection:

    1. (site, date, hour): spread-pick at most max_per_hour distinct exact times.
    2. (site, date, exact time): keep top_k files by file_max_rank.
    """
    if file_df.empty:
        return file_df.copy()

    work = file_df.copy()
    work["hour"] = work["time"].astype(str).map(time_to_hour_id)
    work["site_date_hour_key"] = (
        work["site"].astype(str) + "_" + work["date"].astype(str) + "_" + work["hour"].astype(str)
    )

    selected_parts: list[pd.DataFrame] = []
    for _hour_key, hour_grp in work.groupby("site_date_hour_key", sort=False):
        time_summ = (
            hour_grp.groupby("time", sort=False)
            .agg(
                time_sec_rep=("time_sec", "first"),
                slot_max_rank=("file_max_rank", "max"),
            )
            .reset_index()
        )
        picked_times = select_spread_time_slots(time_summ, max_per_hour)
        keep_times = set(picked_times["time"].astype(str).tolist())
        hour_sel = hour_grp.loc[hour_grp["time"].astype(str).isin(keep_times)]

        for _exact_time, time_grp in hour_sel.groupby("time", sort=False):
            selected_parts.append(
                time_grp.sort_values("file_max_rank", ascending=False).head(max(1, int(top_k)))
            )

    if not selected_parts:
        return file_df.iloc[0:0].copy()
    return pd.concat(selected_parts, axis=0, ignore_index=True)


def select_files_site_month_time_spread(
    file_df: pd.DataFrame,
    *,
    max_per_site_month_time: int,
) -> pd.DataFrame:
    """
    Third-tier selection after hour/time filtering:

    Group by (site, calendar month MM, exact time) without year in the bucket key.
    Dates from different years in the same month share one quota (seasonality only).
    """
    if file_df.empty:
        return file_df.copy()

    work = file_df.copy()
    work["date_ord"] = pd.to_numeric(work["date"], errors="coerce").fillna(0).astype(np.int64)
    work["cal_month"] = work["date"].astype(str).map(date_to_calendar_month)
    work["site_month_time_key"] = (
        work["site"].astype(str) + "_" + work["cal_month"].astype(str) + "_" + work["time"].astype(str)
    )

    selected_parts: list[pd.DataFrame] = []
    for _slot, slot_grp in work.groupby("site_month_time_key", sort=False):
        date_rows = (
            slot_grp.sort_values("file_max_rank", ascending=False)
            .drop_duplicates(subset=["date"], keep="first")
            .sort_values("date_ord", kind="mergesort")
            .reset_index(drop=True)
        )
        selected_parts.append(select_spread_uniform_rows(date_rows, max_per_site_month_time))

    if not selected_parts:
        return file_df.iloc[0:0].copy()
    return pd.concat(selected_parts, axis=0, ignore_index=True)


def select_files_pipeline(
    file_df: pd.DataFrame,
    *,
    max_per_hour: int,
    top_k: int,
    max_per_site_month_time: int,
) -> pd.DataFrame:
    """Run hour/time tier selection, optionally site+month+time date-spread selection."""
    tier12 = select_files_two_tier(file_df, max_per_hour=max_per_hour, top_k=top_k)
    if int(max_per_site_month_time) <= 0:
        return tier12
    return select_files_site_month_time_spread(
        tier12,
        max_per_site_month_time=max_per_site_month_time,
    )


def clear_soundscapes_dir(dst_dir: Path) -> int:
    """Remove all files under pseudo_soundscapes; return count of removed entries."""
    if not dst_dir.exists():
        dst_dir.mkdir(parents=True, exist_ok=True)
        return 0
    removed = 0
    for p in dst_dir.iterdir():
        if p.is_file():
            p.unlink()
            removed += 1
        elif p.is_dir():
            shutil.rmtree(p)
            removed += 1
    return removed


def copy_soundscape_files(
    filenames: list[str],
    *,
    src_dir: Path,
    dst_dir: Path,
    skip_existing: bool,
) -> tuple[int, list[str]]:
    """Copy .ogg files into dst_dir; return (copied_count, missing_list)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    missing: list[str] = []
    for fn in sorted(set(filenames)):
        src = src_dir / fn
        dst = dst_dir / fn
        if not src.exists():
            missing.append(fn)
            continue
        if skip_existing and dst.exists():
            copied += 1
            continue
        shutil.copy2(src, dst)
        copied += 1
    return copied, missing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract pseudo-pretrain subset: rank-normalize, group-select top files, export CSV and audio."
    )
    default_input, default_output, default_soundscapes = _default_paths()
    parser.add_argument("--input-csv", type=str, default=str(default_input), help="Input nolabels predictions CSV.")
    parser.add_argument("--output-dir", type=str, default=str(default_output), help="Output directory.")
    parser.add_argument(
        "--max-per-hour",
        type=int,
        default=3,
        help="Max recordings per (site, date, hour); spread across distinct times within the hour.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Max files to keep when multiple recordings share the same exact time.",
    )
    parser.add_argument(
        "--max-per-site-month-time",
        type=int,
        default=3,
        help=(
            "Max recordings per (site, calendar month 01-12, exact time); spread across dates in that month "
            "(any year, seasonal bucket). Set to 0 to disable this tier."
        ),
    )
    parser.add_argument("--rank-eps", type=float, default=1e-5, help="Clip epsilon for rank normalization.")
    parser.add_argument(
        "--soundscapes-dir",
        type=str,
        default=str(default_soundscapes),
        help="Source train_soundscapes directory.",
    )
    parser.add_argument(
        "--no-copy-audio",
        action="store_true",
        help="Skip copying .ogg files to pseudo_soundscapes.",
    )
    parser.add_argument(
        "--no-clean-audio",
        action="store_true",
        help="Do not clear pseudo_soundscapes before copy; skip files that already exist.",
    )
    parser.add_argument(
        "--allow-partial-windows",
        action="store_true",
        help="Include files with fewer than 12 windows (default: require exactly 12).",
    )
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    soundscapes_dir = Path(args.soundscapes_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = output_dir / "pseudo_labels.csv"
    soundscapes_out = output_dir / "pseudo_soundscapes"
    summary_path = output_dir / "pseudo_pretrain_extract_summary.json"

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {input_csv}")

    pred_df = pd.read_csv(input_csv)
    if "row_id" not in pred_df.columns:
        raise ValueError("Input CSV must contain row_id column.")
    class_cols = [c for c in pred_df.columns if c != "row_id"]
    if not class_cols:
        raise ValueError("Input CSV has no class probability columns.")

    raw_probs = pred_df[class_cols].to_numpy(dtype=np.float32)
    rank_probs = rerank_soft_targets(raw_probs, rank_eps=float(args.rank_eps))

    file_df = _build_file_table(
        pred_df["row_id"].to_numpy(),
        rank_probs,
        require_full_windows=not bool(args.allow_partial_windows),
    )
    if file_df.empty:
        raise RuntimeError("No valid files after parsing; check row_id / filename format.")

    selected_files = select_files_pipeline(
        file_df,
        max_per_hour=int(args.max_per_hour),
        top_k=int(args.top_k),
        max_per_site_month_time=int(args.max_per_site_month_time),
    )
    keep_set = set(selected_files["filename"].astype(str).tolist())

    row_ids = pred_df["row_id"].astype(str).to_numpy()
    keep_mask = np.zeros(len(row_ids), dtype=bool)
    window_idxs = np.full(len(row_ids), -1, dtype=np.int32)
    filenames: list[str] = []
    for i, rid in enumerate(row_ids.tolist()):
        stem, win = _parse_row_id(rid)
        if win < 0:
            continue
        fn = f"{stem}.ogg"
        filenames.append(fn)
        window_idxs[i] = win
        if fn in keep_set:
            keep_mask[i] = True

    out_df = pd.DataFrame(rank_probs[keep_mask], columns=class_cols)
    out_df.insert(0, "row_id", row_ids[keep_mask])
    out_df.insert(1, "window_idx", window_idxs[keep_mask])
    out_df.to_csv(labels_path, index=False)

    copied = 0
    missing_audio: list[str] = []
    audio_removed = 0
    if not bool(args.no_copy_audio):
        if not bool(args.no_clean_audio):
            audio_removed = clear_soundscapes_dir(soundscapes_out)
        copied, missing_audio = copy_soundscape_files(
            selected_files["filename"].astype(str).tolist(),
            src_dir=soundscapes_dir,
            dst_dir=soundscapes_out,
            skip_existing=bool(args.no_clean_audio),
        )

    n_site_dates = int(file_df["site_date_key"].nunique())
    hour_keys = (
        file_df["site"].astype(str)
        + "_"
        + file_df["date"].astype(str)
        + "_"
        + file_df["time"].astype(str).map(time_to_hour_id)
    )
    n_site_date_hours = int(hour_keys.nunique()) if not file_df.empty else 0
    if not file_df.empty:
        month_keys = (
            file_df["site"].astype(str)
            + "_"
            + file_df["date"].astype(str).map(date_to_calendar_month)
            + "_"
            + file_df["time"].astype(str)
        )
        n_site_season_month_times = int(month_keys.nunique())
    else:
        n_site_season_month_times = 0
    n_files_in = int(len(file_df))
    n_files_out = int(len(selected_files))
    n_rows_out = int(keep_mask.sum())

    summary: dict[str, Any] = {
        "input_csv": str(input_csv),
        "output_csv": str(labels_path),
        "soundscapes_out": str(soundscapes_out),
        "max_per_hour": int(args.max_per_hour),
        "top_k_same_time": int(args.top_k),
        "max_per_site_month_time": int(args.max_per_site_month_time),
        "rank_eps": float(args.rank_eps),
        "require_full_windows": not bool(args.allow_partial_windows),
        "n_rows_input": int(len(pred_df)),
        "n_rows_output": n_rows_out,
        "n_files_input_complete": n_files_in,
        "n_files_output": n_files_out,
        "n_site_dates": n_site_dates,
        "n_site_date_hours": n_site_date_hours,
        "n_site_season_month_times": n_site_season_month_times,
        "n_classes": len(class_cols),
        "audio_clean_before_copy": not bool(args.no_clean_audio),
        "audio_removed_before_copy": int(audio_removed),
        "audio_copied": int(copied),
        "audio_missing_count": len(missing_audio),
        "audio_missing_sample": missing_audio[:20],
        "selected_files_preview": selected_files.head(50).to_dict(orient="records"),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[pseudo_pretrain] saved labels: {labels_path} ({n_rows_out} rows, {n_files_out} files)")
    if not bool(args.no_copy_audio):
        if not bool(args.no_clean_audio):
            print(f"[pseudo_pretrain] cleared audio dir: removed {audio_removed} entries from {soundscapes_out}")
        print(f"[pseudo_pretrain] copied audio: {copied} files -> {soundscapes_out}")
        if missing_audio:
            print(f"[pseudo_pretrain][warn] missing audio: {len(missing_audio)} (see summary JSON)")
    print(f"[pseudo_pretrain] summary: {summary_path}")


if __name__ == "__main__":
    main()
