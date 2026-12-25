"""Reproducible strict pre-publication point-in-time feature engineering & chronological splitting.

Strict leakage guarantee:
1. Features computed for any target post published at timestamp t_pub MUST ONLY
   use snapshots of prior videos (video_id != target_video_id) whose effective
   observation timestamp is strictly <= t_pub. For date-only midnight timestamps
   (00:00:00Z), the effective observation bound is end-of-day (23:59:59Z) so a
   snapshot collected on the target's publication date can never leak.
2. Strict pre-publication policy (Milestone 6 Phase 1 audit):
   Target-post title, tags, description, assigned category, and actual publish
   hour/weekday/month are EXCLUDED from STRICT_FEATURE_COLUMNS and replaced with
   historical creator distributions observed strictly prior to forecast time.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STRICT_FEATURE_COLUMNS: tuple[str, ...] = (
    "prior_post_count",
    "prior_snapshot_count",
    "has_prior_history",
    "prev_5_median_views",
    "prev_5_mean_views",
    "prev_all_median_views",
    "prev_5_std_views",
    "prev_5_cv_views",
    "prev_5_median_likes",
    "prev_5_median_comments",
    "hist_like_to_view_ratio",
    "hist_comment_to_view_ratio",
    "days_since_last_prior_post",
    "prior_posts_30d",
    "prior_posts_90d",
    "prev_mean_title_len",
    "prev_mean_tag_count",
    "prev_has_description_rate",
    "hist_primary_category_id",
    "hist_primary_category_share",
    "hist_unique_categories_count",
    "hist_mean_pub_hour_utc",
    "hist_std_pub_hour_utc",
    "hist_mode_pub_dayofweek_utc",
    "hist_mean_posting_interval_days",
)

# Alias used across strict pipeline & tests
FEATURE_COLUMNS: tuple[str, ...] = STRICT_FEATURE_COLUMNS

FEATURE_DEFINITIONS: dict[str, tuple[str, str]] = {
    "prior_post_count": ("Count of creator's distinct prior videos observed strictly before forecast time", "pre_publication_creator_history"),
    "prior_snapshot_count": ("Count of creator's prior trending snapshots observed strictly before forecast time", "pre_publication_creator_history"),
    "has_prior_history": ("Binary indicator (1 if prior_post_count > 0 else 0)", "pre_publication_creator_history"),
    "prev_5_median_views": ("Median latest observed views across up to 5 most recent prior posts", "pre_publication_creator_history"),
    "prev_5_mean_views": ("Mean latest observed views across up to 5 most recent prior posts", "pre_publication_creator_history"),
    "prev_all_median_views": ("Median latest observed views across all prior observed posts", "pre_publication_creator_history"),
    "prev_5_std_views": ("Sample standard deviation of views across up to 5 most recent prior posts (NaN if <2)", "pre_publication_creator_history"),
    "prev_5_cv_views": ("Coefficient of variation (std/mean) across up to 5 most recent prior posts", "pre_publication_creator_history"),
    "prev_5_median_likes": ("Median latest observed likes across up to 5 most recent prior posts", "pre_publication_creator_history"),
    "prev_5_median_comments": ("Median latest observed comments across up to 5 most recent prior posts", "pre_publication_creator_history"),
    "hist_like_to_view_ratio": ("Sum of prior likes divided by sum of prior views across prior posts", "pre_publication_creator_history"),
    "hist_comment_to_view_ratio": ("Sum of prior comments divided by sum of prior views across prior posts", "pre_publication_creator_history"),
    "days_since_last_prior_post": ("Days elapsed from creator's latest prior observed post to forecast reference time", "conditional_forecast_reference_time"),
    "prior_posts_30d": ("Count of creator's prior observed posts published in the 30 days before forecast time", "conditional_forecast_reference_time"),
    "prior_posts_90d": ("Count of creator's prior observed posts published in the 90 days before forecast time", "conditional_forecast_reference_time"),
    "prev_mean_title_len": ("Mean title character length across creator's prior observed posts", "pre_publication_creator_history"),
    "prev_mean_tag_count": ("Mean tag count across creator's prior observed posts", "pre_publication_creator_history"),
    "prev_has_description_rate": ("Share of creator's prior observed posts with non-empty description", "pre_publication_creator_history"),
    "hist_primary_category_id": ("Creator's modal YouTube category ID across prior observed posts (-1 if cold-start)", "pre_publication_creator_history"),
    "hist_primary_category_share": ("Share of creator's prior observed posts in their modal historical category", "pre_publication_creator_history"),
    "hist_unique_categories_count": ("Count of distinct YouTube categories observed across creator's prior posts", "pre_publication_creator_history"),
    "hist_mean_pub_hour_utc": ("Mean UTC publication hour (0-23) across creator's prior observed posts", "pre_publication_creator_history"),
    "hist_std_pub_hour_utc": ("Sample std of UTC publication hour across creator's prior observed posts (NaN if <2)", "pre_publication_creator_history"),
    "hist_mode_pub_dayofweek_utc": ("Modal UTC weekday (0=Mon..6=Sun) across creator's prior observed posts", "pre_publication_creator_history"),
    "hist_mean_posting_interval_days": ("Mean days between consecutive prior observed posts (NaN if <2)", "pre_publication_creator_history"),
}


@dataclass(frozen=True)
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_cutoff_utc: str
    validation_cutoff_utc: str


def compute_effective_observation_time(obs_dt: pd.Series) -> pd.Series:
    """Return effective observation ceiling timestamp in UTC.

    Midnight (00:00:00) timestamps in daily trending snapshots only identify the
    collection calendar date, so their effective ceiling is 23:59:59 of that date.
    Sub-day timestamps with non-zero time components are kept exact.
    """
    obs_utc = pd.to_datetime(obs_dt, utc=True)
    is_midnight = (
        (obs_utc.dt.hour == 0)
        & (obs_utc.dt.minute == 0)
        & (obs_utc.dt.second == 0)
        & (obs_utc.dt.microsecond == 0)
    )
    return obs_utc.where(~is_midnight, obs_utc + pd.Timedelta(hours=23, minutes=59, seconds=59))


def _count_tags(tags_value: object) -> int:
    if tags_value is None or (isinstance(tags_value, float) and np.isnan(tags_value)):
        return 0
    text = str(tags_value).strip()
    if not text or text.lower() == "[none]":
        return 0
    return len([part for part in text.split("|") if part.strip()])


def compute_creator_features_from_prior_snapshots(
    prior_snaps: pd.DataFrame,
    reference_ts: pd.Timestamp,
) -> dict[str, Any]:
    """Compute the canonical 25 strict pre-publication features from prior snapshots.

    Shared by BOTH offline training (`build_historical_features`) and live serving /
    portfolio backtesting (`build_as_of_creator_features`) to guarantee zero feature
    calculation divergence. Preserves missing history strictly as NaN.
    """
    prior_snapshot_count = len(prior_snaps)
    if prior_snapshot_count > 0:
        eff_col = (
            "effective_observed_at"
            if "effective_observed_at" in prior_snaps.columns
            else "_eff_obs"
        )
        pub_col = "_pub_ts" if "_pub_ts" in prior_snaps.columns else "published_at"
        prior_posts = (
            prior_snaps.sort_values([eff_col, "view_count"])
            .groupby("video_id", as_index=False, sort=False)
            .last()
            .sort_values([pub_col, eff_col])
        )
        prior_post_count = len(prior_posts)
    else:
        prior_posts = pd.DataFrame()
        prior_post_count = 0

    if prior_post_count > 0:
        pub_col = "_pub_ts" if "_pub_ts" in prior_posts.columns else "published_at"
        title_len_col = "title_len"
        tag_col = "tag_count_val" if "tag_count_val" in prior_posts.columns else "tag_count"
        desc_col = "has_desc_val" if "has_desc_val" in prior_posts.columns else "has_description"

        recent_5 = prior_posts.tail(5)
        views_5 = recent_5["view_count"].to_numpy(dtype=float)
        views_all = prior_posts["view_count"].to_numpy(dtype=float)
        likes_5 = recent_5["likes"].to_numpy(dtype=float)
        comments_5 = recent_5["comment_count"].to_numpy(dtype=float)

        prev_5_median_views = float(np.median(views_5))
        prev_5_mean_views = float(np.mean(views_5))
        prev_all_median_views = float(np.median(views_all))
        if len(views_5) >= 2:
            prev_5_std_views = float(np.std(views_5, ddof=1))
            prev_5_cv_views = (
                float(prev_5_std_views / prev_5_mean_views)
                if prev_5_mean_views > 0
                else np.nan
            )
        else:
            prev_5_std_views = np.nan
            prev_5_cv_views = np.nan

        prev_5_median_likes = float(np.median(likes_5))
        prev_5_median_comments = float(np.median(comments_5))

        total_views = float(prior_posts["view_count"].sum())
        total_likes = float(prior_posts["likes"].sum())
        total_comments = float(prior_posts["comment_count"].sum())
        hist_like_to_view = float(total_likes / total_views) if total_views > 0 else np.nan
        hist_comment_to_view = (
            float(total_comments / total_views) if total_views > 0 else np.nan
        )

        prior_pub_dt = pd.to_datetime(prior_posts[pub_col], utc=True)
        last_prior_pub = pd.Timestamp(prior_pub_dt.iloc[-1])
        days_since_last = float((reference_ts - last_prior_pub).total_seconds() / 86400.0)
        prior_posts_30d = int((prior_pub_dt >= (reference_ts - pd.Timedelta(days=30))).sum())
        prior_posts_90d = int((prior_pub_dt >= (reference_ts - pd.Timedelta(days=90))).sum())

        prev_mean_title_len = (
            float(prior_posts[title_len_col].mean())
            if title_len_col in prior_posts.columns and prior_posts[title_len_col].notna().any()
            else np.nan
        )
        prev_mean_tag_count = (
            float(prior_posts[tag_col].mean())
            if tag_col in prior_posts.columns and prior_posts[tag_col].notna().any()
            else np.nan
        )
        prev_has_desc_rate = (
            float(prior_posts[desc_col].mean())
            if desc_col in prior_posts.columns and prior_posts[desc_col].notna().any()
            else np.nan
        )

        cat_vc = prior_posts["category_id"].value_counts()
        hist_primary_category_id = int(cat_vc.index[0])
        hist_primary_category_share = float(cat_vc.iloc[0] / prior_post_count)
        hist_unique_categories_count = int(cat_vc.shape[0])

        hours = prior_pub_dt.dt.hour.to_numpy(dtype=float)
        hist_mean_pub_hour_utc = float(np.mean(hours))
        hist_std_pub_hour_utc = float(np.std(hours, ddof=1)) if len(hours) >= 2 else np.nan
        dow_vc = prior_pub_dt.dt.day_of_week.value_counts()
        hist_mode_pub_dayofweek_utc = float(dow_vc.index[0])

        if prior_post_count >= 2:
            diffs_days = prior_pub_dt.diff().dropna().dt.total_seconds() / 86400.0
            hist_mean_posting_interval_days = float(diffs_days.mean())
        else:
            hist_mean_posting_interval_days = np.nan
    else:
        prev_5_median_views = np.nan
        prev_5_mean_views = np.nan
        prev_all_median_views = np.nan
        prev_5_std_views = np.nan
        prev_5_cv_views = np.nan
        prev_5_median_likes = np.nan
        prev_5_median_comments = np.nan
        hist_like_to_view = np.nan
        hist_comment_to_view = np.nan
        days_since_last = np.nan
        prior_posts_30d = 0
        prior_posts_90d = 0
        prev_mean_title_len = np.nan
        prev_mean_tag_count = np.nan
        prev_has_desc_rate = np.nan
        hist_primary_category_id = -1
        hist_primary_category_share = np.nan
        hist_unique_categories_count = 0
        hist_mean_pub_hour_utc = np.nan
        hist_std_pub_hour_utc = np.nan
        hist_mode_pub_dayofweek_utc = np.nan
        hist_mean_posting_interval_days = np.nan

    return {
        "prior_post_count": prior_post_count,
        "prior_snapshot_count": prior_snapshot_count,
        "has_prior_history": int(prior_post_count > 0),
        "prev_5_median_views": prev_5_median_views,
        "prev_5_mean_views": prev_5_mean_views,
        "prev_all_median_views": prev_all_median_views,
        "prev_5_std_views": prev_5_std_views,
        "prev_5_cv_views": prev_5_cv_views,
        "prev_5_median_likes": prev_5_median_likes,
        "prev_5_median_comments": prev_5_median_comments,
        "hist_like_to_view_ratio": hist_like_to_view,
        "hist_comment_to_view_ratio": hist_comment_to_view,
        "days_since_last_prior_post": days_since_last,
        "prior_posts_30d": prior_posts_30d,
        "prior_posts_90d": prior_posts_90d,
        "prev_mean_title_len": prev_mean_title_len,
        "prev_mean_tag_count": prev_mean_tag_count,
        "prev_has_description_rate": prev_has_desc_rate,
        "hist_primary_category_id": hist_primary_category_id,
        "hist_primary_category_share": hist_primary_category_share,
        "hist_unique_categories_count": hist_unique_categories_count,
        "hist_mean_pub_hour_utc": hist_mean_pub_hour_utc,
        "hist_std_pub_hour_utc": hist_std_pub_hour_utc,
        "hist_mode_pub_dayofweek_utc": hist_mode_pub_dayofweek_utc,
        "hist_mean_posting_interval_days": hist_mean_posting_interval_days,
    }


def build_historical_features(
    snapshots_df: pd.DataFrame,
    targets_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal pre-publication features for each target post.

    Missing history is preserved as NaN (never fabricated as 0 views/ratios),
    alongside explicit evidence counts (`prior_post_count`, `prior_snapshot_count`).
    """
    required_snap_cols = {
        "video_id",
        "creator_id",
        "published_at",
        "observed_at",
        "category_id",
        "view_count",
        "likes",
        "comment_count",
        "title",
        "tags",
        "description",
    }
    missing_snap = required_snap_cols - set(snapshots_df.columns)
    if missing_snap:
        raise ValueError(f"snapshots_df missing required columns: {sorted(missing_snap)}")

    snaps = snapshots_df.copy()
    snaps["published_at"] = pd.to_datetime(snaps["published_at"], utc=True)
    snaps["observed_at"] = pd.to_datetime(snaps["observed_at"], utc=True)
    snaps["effective_observed_at"] = compute_effective_observation_time(snaps["observed_at"])
    snaps["title_str"] = snaps["title"].fillna("").astype(str)
    snaps["title_len"] = snaps["title_str"].str.len().astype(float)
    snaps["tag_count_val"] = snaps["tags"].map(_count_tags).astype(float)
    snaps["has_desc_val"] = (
        snaps["description"].notna() & (snaps["description"].astype(str).str.strip() != "")
    ).astype(float)

    creator_groups: dict[str, pd.DataFrame] = {
        str(cid): grp.sort_values(
            ["effective_observed_at", "published_at", "video_id"]
        ).reset_index(drop=True)
        for cid, grp in snaps.groupby("creator_id", sort=False)
    }

    tdf = targets_df.copy()
    tdf["published_at"] = pd.to_datetime(tdf["published_at"], utc=True)
    tdf["observed_at"] = pd.to_datetime(tdf["observed_at"], utc=True)

    feature_rows: list[dict[str, object]] = []
    for row in tdf.itertuples(index=False):
        cid = str(row.creator_id)
        t_pub = pd.Timestamp(row.published_at)
        t_vid = str(row.video_id)
        t_cat = int(row.category_id)

        c_snaps = creator_groups.get(cid)
        if c_snaps is not None and not c_snaps.empty:
            causal_mask = (c_snaps["video_id"] != t_vid) & (
                c_snaps["effective_observed_at"] <= t_pub
            )
            prior_snaps = c_snaps.loc[causal_mask]
        else:
            prior_snaps = pd.DataFrame()

        strict_feats = compute_creator_features_from_prior_snapshots(prior_snaps, t_pub)
        feature_rows.append(
            {
                "video_id": t_vid,
                "creator_id": cid,
                "published_at": t_pub.isoformat(),
                "target_observed_at": pd.Timestamp(row.observed_at).isoformat(),
                "target_observation_age_days": float(row.target_observation_age_days),
                "target_views_7d": int(row.target_views_7d),
                "category_id": t_cat,
                "category_name": str(getattr(row, "category_name", f"Category {t_cat}")),
                **strict_feats,
            }
        )

    return pd.DataFrame(feature_rows)


def split_chronologically(
    df: pd.DataFrame,
    timestamp_col: str = "published_at",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> ChronologicalSplit:
    """Split dataset strictly chronologically without shuffling across time.

    Guarantees max(train[timestamp]) < min(validation[timestamp]) and
    max(validation[timestamp]) < min(test[timestamp]) by moving cutoffs away from
    identical timestamp ties.
    """
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if not (0.0 < train_frac < 1.0) or not (0.0 < val_frac < 1.0) or (train_frac + val_frac >= 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0.")

    ordered = df.copy()
    ordered["_ts_sort"] = pd.to_datetime(ordered[timestamp_col], utc=True)
    sort_cols = ["_ts_sort", "video_id"] if "video_id" in ordered.columns else ["_ts_sort"]
    ordered = ordered.sort_values(sort_cols).reset_index(drop=True)

    n = len(ordered)
    if n < 3:
        raise ValueError("Need at least 3 rows for train/validation/test chronological split.")

    tr_end = max(1, int(n * train_frac))
    va_end = max(tr_end + 1, int(n * (train_frac + val_frac)))
    if va_end >= n:
        va_end = n - 1

    while (
        tr_end < va_end - 1
        and ordered.loc[tr_end - 1, "_ts_sort"] == ordered.loc[tr_end, "_ts_sort"]
    ):
        tr_end += 1
    while (
        va_end < n - 1
        and ordered.loc[va_end - 1, "_ts_sort"] == ordered.loc[va_end, "_ts_sort"]
    ):
        va_end += 1

    train_df = ordered.iloc[:tr_end].drop(columns=["_ts_sort"]).copy()
    val_df = ordered.iloc[tr_end:va_end].drop(columns=["_ts_sort"]).copy()
    test_df = ordered.iloc[va_end:].drop(columns=["_ts_sort"]).copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    train_cutoff = pd.to_datetime(train_df[timestamp_col], utc=True).max().isoformat()
    val_cutoff = pd.to_datetime(val_df[timestamp_col], utc=True).max().isoformat()

    return ChronologicalSplit(
        train=train_df,
        validation=val_df,
        test=test_df,
        train_cutoff_utc=train_cutoff,
        validation_cutoff_utc=val_cutoff,
    )


def compute_creator_recent_average_baseline(
    snapshots_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    window_size: int = 5,
    min_age_days: float = 5.0,
    max_age_days: float = 9.0,
    ideal_age_days: float = 7.0,
) -> pd.DataFrame:
    """Compute strictly causal Creator Recent Average baseline respecting the 5-9d target window.

    For each target post `(video_id, creator_id, published_at)`:
    1. Consider only snapshots belonging to `creator_id` with `video_id != target.video_id`.
    2. Enforce both `snap.published_at <= target.published_at` and
       `compute_effective_observation_time(snap.observed_at) <= target.published_at`
       (midnight `00:00:00Z` observation dates are clamped to `23:59:59Z` so same-day
       snapshots cannot leak into posts published earlier that calendar date).
    3. Restrict candidate snapshots to the target observation window `[min_age_days, max_age_days]`,
       selecting per prior video the snapshot closest to `ideal_age_days` strictly among
       snapshots already observable at `target.published_at`.
    4. Sort eligible historical posts chronologically and take the arithmetic mean of up to
       the `window_size` (default 5) most recent post outcomes.
    5. When zero eligible historical 5-9d outcomes exist, leave the prediction `NaN` and mark
       `baseline_available = False` (never substitute global averages).
    """
    if window_size < 1:
        raise ValueError("window_size must be >= 1.")

    required_snap_cols = {"video_id", "creator_id", "published_at", "observed_at", "view_count"}
    missing_snap = required_snap_cols - set(snapshots_df.columns)
    if missing_snap:
        raise ValueError(f"snapshots_df missing required columns: {sorted(missing_snap)}")

    required_tgt_cols = {"video_id", "creator_id", "published_at"}
    missing_tgt = required_tgt_cols - set(targets_df.columns)
    if missing_tgt:
        raise ValueError(f"targets_df missing required columns: {sorted(missing_tgt)}")

    if targets_df.empty:
        return pd.DataFrame(
            columns=[
                "video_id",
                "creator_id",
                "baseline_predicted_views",
                "baseline_available",
                "baseline_history_post_count",
                "baseline_exclusion_reason",
            ]
        )

    snaps = snapshots_df.copy()
    snaps["_vid"] = snaps["video_id"].astype(str)
    snaps["_cid"] = snaps["creator_id"].astype(str)
    snaps["_pub_ts"] = pd.to_datetime(snaps["published_at"], utc=True)
    snaps["_obs_ts"] = pd.to_datetime(snaps["observed_at"], utc=True)
    snaps["_eff_obs"] = compute_effective_observation_time(snaps["_obs_ts"])
    snaps["_age_days"] = (snaps["_obs_ts"] - snaps["_pub_ts"]).dt.total_seconds() / 86400.0
    snaps["_views"] = pd.to_numeric(snaps["view_count"], errors="coerce")

    valid_all_snaps = snaps.loc[snaps["_views"].notna()].copy()
    all_by_creator: dict[str, pd.DataFrame] = {
        str(cid): grp.sort_values(["_eff_obs", "_pub_ts", "_vid"]).reset_index(drop=True)
        for cid, grp in valid_all_snaps.groupby("_cid", sort=False)
    }

    win_snaps = valid_all_snaps.loc[
        (valid_all_snaps["_age_days"] >= min_age_days)
        & (valid_all_snaps["_age_days"] <= max_age_days)
    ].copy()
    win_snaps["_dist_to_target"] = (win_snaps["_age_days"] - ideal_age_days).abs()
    win_by_creator: dict[str, pd.DataFrame] = {
        str(cid): grp.reset_index(drop=True)
        for cid, grp in win_snaps.groupby("_cid", sort=False)
    }

    out_rows: list[dict[str, Any]] = []
    tgt_pub_series = pd.to_datetime(targets_df["published_at"], utc=True)

    for raw_vid, raw_cid, raw_pub in zip(
        targets_df["video_id"],
        targets_df["creator_id"],
        tgt_pub_series,
        strict=True,
    ):
        t_vid = str(raw_vid)
        cid = str(raw_cid)
        t_pub = pd.Timestamp(raw_pub)

        c_win = win_by_creator.get(cid)
        if c_win is not None and not c_win.empty:
            elig_snaps = c_win.loc[
                (c_win["_vid"] != t_vid)
                & (c_win["_pub_ts"] <= t_pub)
                & (c_win["_eff_obs"] <= t_pub)
            ]
        else:
            elig_snaps = pd.DataFrame()

        if not elig_snaps.empty:
            per_vid = (
                elig_snaps.sort_values(
                    ["_vid", "_dist_to_target", "_obs_ts", "_views"],
                    kind="mergesort",
                )
                .drop_duplicates(subset=["_vid"], keep="first")
                .sort_values(["_pub_ts", "_eff_obs", "_vid"], kind="mergesort")
            )
            recent = per_vid.tail(window_size)
            pred_val = float(np.mean(recent["_views"].to_numpy(dtype=float)))
            out_rows.append(
                {
                    "video_id": t_vid,
                    "creator_id": cid,
                    "baseline_predicted_views": pred_val,
                    "baseline_available": True,
                    "baseline_history_post_count": len(recent),
                    "baseline_exclusion_reason": None,
                }
            )
        else:
            c_all = all_by_creator.get(cid)
            has_any_prior_snap = bool(
                c_all is not None
                and not c_all.loc[
                    (c_all["_vid"] != t_vid)
                    & (c_all["_pub_ts"] <= t_pub)
                    & (c_all["_eff_obs"] <= t_pub)
                ].empty
            )
            reason = (
                "prior_snapshots_lack_observable_5_to_9d_outcome"
                if has_any_prior_snap
                else "no_prior_observed_posts"
            )
            out_rows.append(
                {
                    "video_id": t_vid,
                    "creator_id": cid,
                    "baseline_predicted_views": np.nan,
                    "baseline_available": False,
                    "baseline_history_post_count": 0,
                    "baseline_exclusion_reason": reason,
                }
            )

    return pd.DataFrame(out_rows)


def dataset_exists(data_dir: Path) -> bool:
    """Check whether the processed historical YouTube dataset artifact exists."""
    return (
        (data_dir / "processed" / "post_training_data.csv").exists()
        or (data_dir / "youtube_posts_processed.parquet").exists()
        or (data_dir / "youtube_posts_processed.csv").exists()
    )
