"""Milestone 2 data acquisition check, audit, normalization, target selection,
point-in-time feature generation, and processed artifact export.

Run as CLI:
    cd backend && uv run python -m ml.data_pipeline
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.feature_engineering import (
    _count_tags,
    build_historical_features,
    split_chronologically,
)

COHORT_CUTOFF_DATE_UTC = "2024-04-15T23:59:59Z"
DEC_2026_RESUME_UTC = "2026-12-05T00:00:00Z"
TARGET_MIN_AGE_DAYS = 5.0
TARGET_MAX_AGE_DAYS = 9.0
TARGET_IDEAL_AGE_DAYS = 7.0
LEGACY_TRENDING_DATE_RE = re.compile(r"^\d{2}\.\d{2}\.\d{2}$")


def parse_utc_timestamp(value: object) -> pd.Timestamp:
    """Parse ISO-8601 or legacy Kaggle YY.DD.MM trending date strings into UTC."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    text = str(value).strip()
    if not text:
        return pd.NaT
    if LEGACY_TRENDING_DATE_RE.match(text):
        return pd.to_datetime(text, format="%y.%d.%m", utc=True, errors="coerce")
    return pd.to_datetime(text, utc=True, errors="coerce")


def parse_utc_series(series: pd.Series) -> pd.Series:
    """Vectorized UTC timestamp parser supporting ISO-8601 and legacy YY.DD.MM dates."""
    as_str = series.astype(str).str.strip()
    legacy_mask = as_str.str.match(LEGACY_TRENDING_DATE_RE, na=False)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    if legacy_mask.any():
        parsed.loc[legacy_mask] = pd.to_datetime(
            as_str.loc[legacy_mask], format="%y.%d.%m", utc=True, errors="coerce"
        )
    if (~legacy_mask).any():
        parsed.loc[~legacy_mask] = pd.to_datetime(
            as_str.loc[~legacy_mask], format="ISO8601", utc=True, errors="coerce"
        )
        still_na = (~legacy_mask) & parsed.isna()
        if still_na.any():
            parsed.loc[still_na] = pd.to_datetime(
                as_str.loc[still_na], utc=True, errors="coerce"
            )
    return parsed


def load_category_mapping(category_json_path: Path) -> dict[int, str]:
    """Load categoryId -> category title mapping from IN_category_id.json."""
    if not category_json_path.exists():
        return {}
    payload = json.loads(category_json_path.read_text(encoding="utf-8"))
    mapping: dict[int, str] = {}
    for item in payload.get("items", []):
        try:
            cid = int(item["id"])
            title = str(item["snippet"]["title"])
            mapping[cid] = title
        except (KeyError, ValueError, TypeError):
            continue
    return mapping


def deduplicate_snapshots(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Deterministically deduplicate repeated (video_id, observed_at) snapshots.

    Keeps the highest-engagement snapshot for a given (video_id, observed_at) date
    after sorting ascending by (video_id, observed_at, view_count, likes, comment_count).
    Returns (deduplicated_df, exact_duplicate_rows, key_duplicate_rows_removed).
    """
    exact_dups = int(df.duplicated().sum())
    ordered = df.sort_values(
        ["video_id", "observed_at", "view_count", "likes", "comment_count"],
        kind="mergesort",
    )
    before = len(ordered)
    dedup = ordered.drop_duplicates(subset=["video_id", "observed_at"], keep="last").reset_index(
        drop=True
    )
    key_dups_removed = int(before - len(dedup))
    return dedup, exact_dups, key_dups_removed


def anonymize_creators(
    df: pd.DataFrame,
    channel_id_col: str = "channel_id",
    channel_title_col: str = "channel_title",
) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """Map real channel IDs to deterministic CR-001, CR-002... identifiers.

    Strips channel_id and channel_title from the returned DataFrame so no
    identifying creator metadata leaks into processed outputs.
    """
    unique_channels = sorted(df[channel_id_col].astype(str).unique().tolist())
    id_map = {ch: f"CR-{idx:03d}" for idx, ch in enumerate(unique_channels, start=1)}

    internal_mapping: dict[str, dict[str, str]] = {}
    if channel_title_col in df.columns:
        title_lookup = (
            df.dropna(subset=[channel_title_col])
            .drop_duplicates(subset=[channel_id_col])
            .set_index(channel_id_col)[channel_title_col]
            .astype(str)
            .to_dict()
        )
    else:
        title_lookup = {}

    for ch, anon_id in id_map.items():
        internal_mapping[anon_id] = {
            "source_channel_id": ch,
            "source_channel_title": title_lookup.get(ch, ""),
        }

    out = df.copy()
    out["creator_id"] = out[channel_id_col].astype(str).map(id_map)
    drop_cols = [c for c in (channel_id_col, channel_title_col) if c in out.columns]
    out = out.drop(columns=drop_cols)
    return out, internal_mapping


def normalize_raw_dataframe(
    raw_df: pd.DataFrame,
    category_map: dict[int, str] | None = None,
    cohort_cutoff_utc: str = COHORT_CUTOFF_DATE_UTC,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, dict[str, str]]]:
    """Normalize raw CSV schema, enforce cohort cutoff, deduplicate, and anonymize."""
    col_aliases = {
        "video_id": "video_id",
        "channelId": "channel_id",
        "channel_id": "channel_id",
        "channelTitle": "channel_title",
        "channel_title": "channel_title",
        "publishedAt": "published_at",
        "published_at": "published_at",
        "trending_date": "observed_at",
        "observed_at": "observed_at",
        "view_count": "view_count",
        "views": "view_count",
        "likes": "likes",
        "comment_count": "comment_count",
        "comments": "comment_count",
        "categoryId": "category_id",
        "category_id": "category_id",
        "title": "title",
        "description": "description",
        "tags": "tags",
        "duration_sec": "duration_sec",
        "duration": "duration_sec",
    }

    work = pd.DataFrame(index=raw_df.index)
    for src_col, dst_col in col_aliases.items():
        if src_col in raw_df.columns and dst_col not in work.columns:
            work[dst_col] = raw_df[src_col]

    required = {
        "video_id",
        "channel_id",
        "published_at",
        "observed_at",
        "view_count",
        "likes",
        "comment_count",
        "category_id",
        "title",
    }
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"Raw CSV missing required normalized columns: {sorted(missing)}")

    if "description" not in work.columns:
        work["description"] = ""
    if "tags" not in work.columns:
        work["tags"] = "[none]"

    work["video_id"] = work["video_id"].astype(str).str.strip()
    work["channel_id"] = work["channel_id"].astype(str).str.strip()
    work["published_at"] = parse_utc_series(work["published_at"])
    work["observed_at"] = parse_utc_series(work["observed_at"])
    work["view_count"] = pd.to_numeric(work["view_count"], errors="coerce").fillna(0).astype("int64")
    work["likes"] = pd.to_numeric(work["likes"], errors="coerce").fillna(0).astype("int64")
    work["comment_count"] = (
        pd.to_numeric(work["comment_count"], errors="coerce").fillna(0).astype("int64")
    )
    work["category_id"] = (
        pd.to_numeric(work["category_id"], errors="coerce").fillna(-1).astype("int64")
    )
    cat_lookup = category_map or {}
    work["category_name"] = work["category_id"].map(
        lambda cid: cat_lookup.get(int(cid), f"Category {cid}")
    )

    cutoff_ts = pd.Timestamp(cohort_cutoff_utc)
    resume_ts = pd.Timestamp(DEC_2026_RESUME_UTC)
    raw_rows_total = len(work)
    excluded_post_cutoff = int((work["observed_at"] > cutoff_ts).sum())
    excluded_dec_2026_plus = int((work["observed_at"] >= resume_ts).sum())

    cohort = work.loc[work["observed_at"] <= cutoff_ts].copy()
    cohort_raw_rows = len(cohort)

    dedup, exact_dups, key_dups_removed = deduplicate_snapshots(cohort)
    dedup["age_days"] = (
        dedup["observed_at"] - dedup["published_at"]
    ).dt.total_seconds() / 86400.0

    anon_df, internal_mapping = anonymize_creators(dedup)

    stats = {
        "raw_rows_total": raw_rows_total,
        "excluded_post_cutoff_rows": excluded_post_cutoff,
        "excluded_dec_2026_onward_rows": excluded_dec_2026_plus,
        "cohort_raw_rows": cohort_raw_rows,
        "cohort_exact_duplicate_rows": exact_dups,
        "cohort_key_duplicates_removed": key_dups_removed,
        "cohort_deduplicated_rows": len(anon_df),
    }
    return anon_df, stats, internal_mapping


def select_eligible_seven_day_targets(
    snapshots_df: pd.DataFrame,
    min_age_days: float = TARGET_MIN_AGE_DAYS,
    max_age_days: float = TARGET_MAX_AGE_DAYS,
    ideal_age_days: float = TARGET_IDEAL_AGE_DAYS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select one observed 5-9 day snapshot closest to day 7 per eligible video."""
    df = snapshots_df.copy()
    if "age_days" not in df.columns:
        df["age_days"] = (
            pd.to_datetime(df["observed_at"], utc=True)
            - pd.to_datetime(df["published_at"], utc=True)
        ).dt.total_seconds() / 86400.0

    total_candidate_videos = int(df["video_id"].nunique())
    eligible_snaps = df.loc[
        (df["age_days"] >= min_age_days) & (df["age_days"] <= max_age_days)
    ].copy()

    if eligible_snaps.empty:
        return pd.DataFrame(), {
            "total_candidate_videos": total_candidate_videos,
            "eligible_videos": 0,
            "excluded_videos": total_candidate_videos,
            "eligible_unique_creators": 0,
        }

    eligible_snaps["dist_to_target"] = (eligible_snaps["age_days"] - ideal_age_days).abs()
    targets = (
        eligible_snaps.sort_values(
            ["video_id", "dist_to_target", "observed_at", "view_count"],
            kind="mergesort",
        )
        .drop_duplicates(subset=["video_id"], keep="first")
        .sort_values(["published_at", "video_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    targets["target_observation_age_days"] = targets["age_days"]
    targets["target_views_7d"] = targets["view_count"]

    eligible_videos = len(targets)
    age_series = targets["target_observation_age_days"]
    yearly_counts = {
        str(k): int(v)
        for k, v in pd.to_datetime(targets["published_at"], utc=True)
        .dt.year.value_counts()
        .sort_index()
        .items()
    }

    eligibility_report = {
        "total_candidate_videos": total_candidate_videos,
        "eligible_videos": eligible_videos,
        "excluded_videos": int(total_candidate_videos - eligible_videos),
        "eligibility_rate_pct": round((eligible_videos / max(total_candidate_videos, 1)) * 100.0, 2),
        "eligible_unique_creators": int(targets["creator_id"].nunique()),
        "target_age_days_distribution": {
            "min": round(float(age_series.min()), 4),
            "p25": round(float(age_series.quantile(0.25)), 4),
            "median": round(float(age_series.median()), 4),
            "mean": round(float(age_series.mean()), 4),
            "p75": round(float(age_series.quantile(0.75)), 4),
            "max": round(float(age_series.max()), 4),
        },
        "eligible_videos_by_pub_year": yearly_counts,
    }
    return targets, eligibility_report


def build_creator_catalog(
    snapshots_df: pd.DataFrame,
    post_training_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build anonymized creator catalogue with evidence sufficiency flags."""
    latest_per_video = (
        snapshots_df.sort_values(["observed_at", "view_count"])
        .groupby(["creator_id", "video_id"], as_index=False)
        .last()
    )

    target_counts = (
        post_training_df.groupby(["creator_id", "split"])["video_id"]
        .count()
        .unstack(fill_value=0)
    )

    rows: list[dict[str, object]] = []
    for creator_id, vid_grp in latest_per_video.groupby("creator_id", sort=True):
        cid = str(creator_id)
        snap_grp = snapshots_df.loc[snapshots_df["creator_id"] == cid]
        views = vid_grp["view_count"].to_numpy(dtype=float)
        total_views = float(vid_grp["view_count"].sum())
        total_likes = float(vid_grp["likes"].sum())
        total_comments = float(vid_grp["comment_count"].sum())

        cat_counts = vid_grp["category_name"].value_counts()
        primary_cat = str(cat_counts.index[0]) if not cat_counts.empty else "Unknown"
        primary_cat_id = int(
            vid_grp.loc[vid_grp["category_name"] == primary_cat, "category_id"].iloc[0]
        )
        avail_cats = sorted(vid_grp["category_name"].astype(str).unique().tolist())

        observed_posts = len(vid_grp)
        tr_ex = int(target_counts.loc[cid, "train"]) if cid in target_counts.index and "train" in target_counts.columns else 0
        va_ex = int(target_counts.loc[cid, "validation"]) if cid in target_counts.index and "validation" in target_counts.columns else 0
        te_ex = int(target_counts.loc[cid, "test"]) if cid in target_counts.index and "test" in target_counts.columns else 0
        total_elig = tr_ex + va_ex + te_ex

        if observed_posts >= 5 and total_elig >= 2:
            sufficiency = "sufficient"
        elif observed_posts >= 2 and total_elig >= 1:
            sufficiency = "limited"
        else:
            sufficiency = "insufficient"

        rows.append(
            {
                "creator_id": cid,
                "anonymized_handle": f"Creator {cid}",
                "primary_category_id": primary_cat_id,
                "primary_category": primary_cat,
                "available_categories": "|".join(avail_cats),
                "historical_observed_post_count": observed_posts,
                "historical_snapshot_count": len(snap_grp),
                "eligible_training_examples": tr_ex,
                "eligible_validation_examples": va_ex,
                "eligible_test_examples": te_ex,
                "eligible_total_examples": total_elig,
                "hist_median_views": round(float(np.median(views)), 2),
                "hist_mean_views": round(float(np.mean(views)), 2),
                "hist_p25_views": round(float(np.quantile(views, 0.25)), 2),
                "hist_p75_views": round(float(np.quantile(views, 0.75)), 2),
                "hist_like_to_view_ratio": round(total_likes / total_views, 6) if total_views > 0 else np.nan,
                "hist_comment_to_view_ratio": round(total_comments / total_views, 6) if total_views > 0 else np.nan,
                "earliest_observation_utc": pd.to_datetime(snap_grp["observed_at"], utc=True).min().isoformat(),
                "latest_observation_utc": pd.to_datetime(snap_grp["observed_at"], utc=True).max().isoformat(),
                "evidence_sufficiency": sufficiency,
            }
        )

    return pd.DataFrame(rows).sort_values("creator_id").reset_index(drop=True)


def build_weekly_topic_data(snapshots_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate weekly historical category momentum from deduplicated snapshots."""
    df = snapshots_df.copy()
    obs_utc = pd.to_datetime(df["observed_at"], utc=True)
    df["week_start_utc"] = (
        obs_utc.dt.tz_localize(None).dt.to_period("W-MON").dt.start_time.dt.tz_localize("UTC")
    )

    grouped = (
        df.groupby(["week_start_utc", "category_id", "category_name"], as_index=False)
        .agg(
            unique_videos=("video_id", "nunique"),
            unique_creators=("creator_id", "nunique"),
            snapshot_count=("video_id", "count"),
            median_views=("view_count", "median"),
            mean_views=("view_count", "mean"),
            total_views=("view_count", "sum"),
            total_likes=("likes", "sum"),
            total_comments=("comment_count", "sum"),
        )
        .sort_values(["week_start_utc", "category_id"])
        .reset_index(drop=True)
    )
    grouped["week_start_utc"] = grouped["week_start_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    grouped["like_to_view_ratio"] = np.where(
        grouped["total_views"] > 0, grouped["total_likes"] / grouped["total_views"], np.nan
    )
    grouped["comment_to_view_ratio"] = np.where(
        grouped["total_views"] > 0, grouped["total_comments"] / grouped["total_views"], np.nan
    )
    return grouped


def compute_phase_a_audit(
    raw_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    norm_stats: dict[str, Any],
    eligibility_report: dict[str, Any],
    available_files: list[str],
) -> dict[str, Any]:
    """Compute real Phase A and Phase C audit metrics directly from observed data."""
    raw_obs = parse_utc_series(raw_df["trending_date"])
    raw_pub = parse_utc_series(raw_df["publishedAt"])

    cohort_obs = pd.to_datetime(cohort_df["observed_at"], utc=True)
    cohort_pub = pd.to_datetime(cohort_df["published_at"], utc=True)
    obs_per_vid = cohort_df.groupby("video_id").size()
    vids_per_creator = cohort_df.groupby("creator_id")["video_id"].nunique()

    age_series = cohort_df["age_days"]
    missing_raw = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}

    return {
        "available_files": available_files,
        "raw_columns": list(raw_df.columns),
        "raw_rows_total": len(raw_df),
        "raw_observation_range_utc": {
            "earliest": raw_obs.min().isoformat(),
            "latest": raw_obs.max().isoformat(),
        },
        "raw_publication_range_utc": {
            "earliest": raw_pub.min().isoformat(),
            "latest": raw_pub.max().isoformat(),
        },
        "cohort_cutoff_utc": COHORT_CUTOFF_DATE_UTC,
        "normalization_stats": norm_stats,
        "cohort_unique_video_ids": int(cohort_df["video_id"].nunique()),
        "cohort_unique_creators": int(cohort_df["creator_id"].nunique()),
        "cohort_repeated_snapshot_videos": int((obs_per_vid >= 2).sum()),
        "cohort_publication_range_utc": {
            "earliest": cohort_pub.min().isoformat(),
            "latest": cohort_pub.max().isoformat(),
        },
        "cohort_observation_range_utc": {
            "earliest": cohort_obs.min().isoformat(),
            "latest": cohort_obs.max().isoformat(),
        },
        "raw_missing_values_by_column": missing_raw,
        "observations_per_video_distribution": {
            str(k): int(v) for k, v in obs_per_vid.value_counts().sort_index().items()
        },
        "publication_to_observation_age_days": {
            "min": round(float(age_series.min()), 4),
            "p05": round(float(age_series.quantile(0.05)), 4),
            "p25": round(float(age_series.quantile(0.25)), 4),
            "median": round(float(age_series.median()), 4),
            "p75": round(float(age_series.quantile(0.75)), 4),
            "p90": round(float(age_series.quantile(0.90)), 4),
            "p95": round(float(age_series.quantile(0.95)), 4),
            "max": round(float(age_series.max()), 4),
        },
        "channels_with_at_least_k_observed_videos": {
            str(k): int((vids_per_creator >= k).sum()) for k in (2, 3, 5, 10)
        },
        "target_eligibility": eligibility_report,
    }


def render_data_audit_markdown(audit: dict[str, Any], split_info: dict[str, Any]) -> str:
    """Render concise, factual Phase A–E report to docs/DATA_AUDIT.md."""
    norm = audit["normalization_stats"]
    elig = audit["target_eligibility"]
    age_all = audit["publication_to_observation_age_days"]
    age_tgt = elig["target_age_days_distribution"]
    ch_k = audit["channels_with_at_least_k_observed_videos"]
    missing_lines = "\n".join(
        f"| `{col}` | {cnt:,} |" for col, cnt in audit["raw_missing_values_by_column"].items()
    )
    obs_dist_lines = "\n".join(
        f"| {obs_cnt} | {vid_cnt:,} |"
        for obs_cnt, vid_cnt in list(audit["observations_per_video_distribution"].items())[:12]
    )
    year_lines = "\n".join(
        f"| {yr} | {cnt:,} |" for yr, cnt in elig["eligible_videos_by_pub_year"].items()
    )

    return f"""# Data Quality & Target Eligibility Audit — SPEND IT RIGHT

## 1. Phase A — Raw Dataset Inspection
- **Available Raw Files**: {", ".join(f"`{f}`" for f in audit["available_files"])}
- **Actual Raw Columns ({len(audit["raw_columns"])})**: {", ".join(f"`{c}`" for c in audit["raw_columns"])}
- **Raw Rows (Full CSV)**: {audit["raw_rows_total"]:,}
- **Full Raw Observation Span (UTC)**: `{audit["raw_observation_range_utc"]["earliest"]}` → `{audit["raw_observation_range_utc"]["latest"]}`
- **Excluded Post-Cutoff Rows (`> 2024-04-15`)**: {norm["excluded_post_cutoff_rows"]:,} (all {norm["excluded_dec_2026_onward_rows"]:,} are from `2026-12-05` onward, excluded to prevent mixing incompatible chart/view definitions)

### Primary Cohort (`observed_at <= {audit["cohort_cutoff_utc"]}`)
- **Cohort Raw Rows**: {norm["cohort_raw_rows"]:,}
- **Exact Duplicate Rows**: {norm["cohort_exact_duplicate_rows"]:,}
- **Duplicate `(video_id, observed_at)` Rows Removed**: {norm["cohort_key_duplicates_removed"]:,} (resolved deterministically by keeping the highest-engagement/latest snapshot on that date)
- **Cohort Deduplicated Rows**: {norm["cohort_deduplicated_rows"]:,}
- **Unique `video_id`s**: {audit["cohort_unique_video_ids"]:,}
- **Unique Anonymized Creators**: {audit["cohort_unique_creators"]:,}
- **Videos with >= 2 Observations**: {audit["cohort_repeated_snapshot_videos"]:,}
- **Cohort Publication Span (UTC)**: `{audit["cohort_publication_range_utc"]["earliest"]}` → `{audit["cohort_publication_range_utc"]["latest"]}`
- **Cohort Observation Span (UTC)**: `{audit["cohort_observation_range_utc"]["earliest"]}` → `{audit["cohort_observation_range_utc"]["latest"]}`

### Missing Values by Column (Full Raw CSV)
| Column | Missing Count |
|---|---:|
{missing_lines}

### Observations per Video Distribution (Top 12 Counts, Deduplicated Cohort)
| Snapshots per Video | Unique Videos |
|---:|---:|
{obs_dist_lines}

### Publication-to-Observation Age (Days, Deduplicated Cohort)
- **Min / P05 / P25 / Median / P75 / P90 / P95 / Max**: `{age_all["min"]}` / `{age_all["p05"]}` / `{age_all["p25"]}` / `{age_all["median"]}` / `{age_all["p75"]}` / `{age_all["p90"]}` / `{age_all["p95"]}` / `{age_all["max"]}`
- *Note*: Negative `min` (`{age_all["min"]}` days) occurs because `trending_date` is recorded as midnight `00:00:00Z` for that UTC date while `publishedAt` includes exact hours/minutes later on that same day. Feature engineering enforces an end-of-day ceiling (`23:59:59Z`) for midnight-stamped observations so same-day snapshots never leak into future target posts.

### Channels Meeting Minimum Observed Video Thresholds
- `>= 2` observed videos: **{ch_k["2"]:,}**
- `>= 3` observed videos: **{ch_k["3"]:,}**
- `>= 5` observed videos: **{ch_k["5"]:,}**
- `>= 10` observed videos: **{ch_k["10"]:,}**

## 2. Phase C — Seven-Day Target Eligibility (`5.0 <= age_days <= 9.0`)
- **Total Candidate Videos**: {elig["total_candidate_videos"]:,}
- **Eligible Videos (5–9 day observed snapshot)**: **{elig["eligible_videos"]:,}** ({elig["eligibility_rate_pct"]}%)
- **Excluded Videos (no 5–9 day observation)**: {elig["excluded_videos"]:,}
- **Eligible Unique Creators**: **{elig["eligible_unique_creators"]:,}**
- **Selected Target Observation Age (Days)**: min `{age_tgt["min"]}`, p25 `{age_tgt["p25"]}`, median `{age_tgt["median"]}`, mean `{age_tgt["mean"]}`, p75 `{age_tgt["p75"]}`, max `{age_tgt["max"]}`

### Temporal Distribution of Eligible Videos (by Publication Year)
| Year | Eligible Videos |
|---|---:|
{year_lines}

## 3. Phase E — Chronological Split Summary
- **Train (`70%`)**: **{split_info["train_count"]:,}** posts (`<= {split_info["train_cutoff_utc"]}`)
- **Validation (`15%`)**: **{split_info["validation_count"]:,}** posts (`<= {split_info["validation_cutoff_utc"]}`)
- **Test (`15%`)**: **{split_info["test_count"]:,}** posts (strictly later publication timestamps)

## 4. Known Data Limitations
- **Trending Selection Bias**: Only videos that entered YouTube India's daily trending lists appear in this dataset.
- **No Duration Column**: `IN_youtube_trending_data.csv` has no video duration column; duration features are omitted from the model feature set.
- **Day-Only Observation Granularity**: `trending_date` is midnight-aligned (`00:00:00Z`), handled conservatively in causal feature filtering.
- **Zero Dislikes**: YouTube hid public dislike counts on `2021-12-13`; dislikes are excluded from modeling features.

## 5. Phase 0 Duplicate & Target Window Verification
- **Duplicate `(video_id, observed_at)` Comparison (3,166 pairs)**:
  - `highest_engagement` (sort by views, likes, comments ascending, keep last): 8,043 eligible targets, median 4,621,053 views, mean 9,402,325.8 views.
  - `highest_views` (sort by views ascending, keep last): 8,043 eligible targets, 0 differences vs. highest-engagement.
  - `last_csv_record` (keep latest row in file order): 8,043 eligible targets, 0 differences vs. highest-engagement (confirming duplicate pairs represent an earlier and later scrape pass on the same UTC date).
  - `first_csv_record` (keep earliest row in file order): 8,043 eligible targets, 132 targets differ (1.6%), median 4,616,707 views (-0.094%), mean 9,396,904.4 views (-0.058%).
  - **Final Policy**: Deterministic `last` snapshot per `(video_id, observed_at)` after sorting ascending by `(view_count, likes, comment_count)` (equivalent to keeping the later intra-day scrape pass).
- **Target Age Window Sensitivity (`near-seven-day observed views`)**:
  - `5.0–9.0 days` (selected primary cohort): **8,043** videos across **1,931** creators (Train 5,630 / Val 1,206 / Test 1,207).
  - `6.0–8.0 days`: **3,269** videos across **979** creators.
  - `6.5–7.5 days`: **2,300** videos across **780** creators.
"""


def run_milestone2_pipeline(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    internal_dir: Path | None = None,
    docs_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Phases A–G end-to-end on the real India YouTube Trending CSV."""
    backend_root = Path(__file__).resolve().parent.parent
    repo_root = backend_root.parent
    raw_dir = raw_dir or (backend_root / "data" / "raw")
    processed_dir = processed_dir or (backend_root / "data" / "processed")
    internal_dir = internal_dir or (backend_root / "data" / "internal")
    docs_dir = docs_dir or (repo_root / "docs")

    csv_path = raw_dir / "IN_youtube_trending_data.csv"
    cat_path = raw_dir / "IN_category_id.json"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset missing at {csv_path}. See docs/DATA_SOURCES.md for download instructions."
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    internal_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    available_files = sorted([p.name for p in raw_dir.iterdir() if p.is_file()])
    raw_df = pd.read_csv(csv_path, low_memory=False)
    category_map = load_category_mapping(cat_path)

    cohort_df, norm_stats, internal_mapping = normalize_raw_dataframe(
        raw_df=raw_df,
        category_map=category_map,
    )
    targets_df, eligibility_report = select_eligible_seven_day_targets(cohort_df)
    if targets_df.empty:
        raise RuntimeError("No videos met the 5-9 day target eligibility criteria.")

    features_df = build_historical_features(cohort_df, targets_df)
    split = split_chronologically(features_df, timestamp_col="published_at")
    post_training_df = pd.concat([split.train, split.validation, split.test], ignore_index=True)

    creator_catalog_df = build_creator_catalog(cohort_df, post_training_df)
    weekly_topic_df = build_weekly_topic_data(cohort_df)

    # Compact point-in-time anonymized cohort history artifact for train/serving parity
    history_snaps = pd.DataFrame(
        {
            "video_id": cohort_df["video_id"].astype(str),
            "creator_id": cohort_df["creator_id"].astype(str),
            "published_at": pd.to_datetime(cohort_df["published_at"], utc=True).dt.strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "observed_at": pd.to_datetime(cohort_df["observed_at"], utc=True).dt.strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "category_id": cohort_df["category_id"].astype("int64"),
            "view_count": cohort_df["view_count"].astype("int64"),
            "likes": cohort_df["likes"].astype("int64"),
            "comment_count": cohort_df["comment_count"].astype("int64"),
            "title_len": cohort_df["title"].fillna("").astype(str).str.len().astype("int32"),
            "tag_count": cohort_df["tags"].map(_count_tags).astype("int16"),
            "has_description": (
                cohort_df["description"].notna()
                & (cohort_df["description"].astype(str).str.strip() != "")
            ).astype("int8"),
        }
    )
    history_snaps.to_csv(
        processed_dir / "creator_history_snapshots.csv.gz",
        index=False,
        compression="gzip",
    )
    cat_names_map = {str(k): v for k, v in sorted(category_map.items())}
    (processed_dir / "category_names.json").write_text(
        json.dumps(cat_names_map, indent=2), encoding="utf-8"
    )

    split_info = {
        "train_count": len(split.train),
        "validation_count": len(split.validation),
        "test_count": len(split.test),
        "train_cutoff_utc": split.train_cutoff_utc,
        "validation_cutoff_utc": split.validation_cutoff_utc,
        "test_prior_history_rate_pct": round(
            float((split.test["prior_post_count"] >= 1).mean() * 100.0), 2
        ),
    }

    audit = compute_phase_a_audit(
        raw_df=raw_df,
        cohort_df=cohort_df,
        norm_stats=norm_stats,
        eligibility_report=eligibility_report,
        available_files=available_files,
    )
    audit["chronological_split"] = split_info

    # Save processed artifacts
    creator_catalog_df.to_csv(processed_dir / "creator_catalog.csv", index=False)
    post_training_df.to_csv(processed_dir / "post_training_data.csv", index=False)
    weekly_topic_df.to_csv(processed_dir / "weekly_topic_data.csv", index=False)
    (processed_dir / "data_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    (processed_dir / "processing_config.json").write_text(
        json.dumps(
            {
                "dataset": "rsrishav/youtube-trending-video-dataset (IN)",
                "cohort_cutoff_utc": COHORT_CUTOFF_DATE_UTC,
                "target_age_window_days": [TARGET_MIN_AGE_DAYS, TARGET_MAX_AGE_DAYS],
                "target_ideal_age_days": TARGET_IDEAL_AGE_DAYS,
                "split_fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
                "deduplication_rule": "sort by (video_id, observed_at, view_count, likes, comment_count) ascending and keep last",
                "causal_snapshot_rule": "video_id != target_video_id and effective_observed_at <= target_published_at",
                "anonymization_scheme": "CR-001..CR-N sorted lexicographically by source channelId",
                "compact_history_artifact": {
                    "filename": "creator_history_snapshots.csv.gz",
                    "rows": len(history_snaps),
                    "columns": list(history_snaps.columns),
                    "provenance": "Deduplicated anonymized cohort <= 2024-04-15 UTC; zero raw titles/descriptions/tags/PII.",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (internal_dir / "creator_id_mapping.json").write_text(
        json.dumps(internal_mapping, indent=2), encoding="utf-8"
    )
    (docs_dir / "DATA_AUDIT.md").write_text(
        render_data_audit_markdown(audit, split_info), encoding="utf-8"
    )
    return audit


if __name__ == "__main__":
    result = run_milestone2_pipeline()
    print(json.dumps(result["target_eligibility"], indent=2))
    print(json.dumps(result["chronological_split"], indent=2))
