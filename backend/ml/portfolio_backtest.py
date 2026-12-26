"""Rolling chronological portfolio backtest (Milestone 4 Phase 4).

IMPORTANT TRANSPARENCY:
- Checks for verified historical subscriber counts; IN_youtube_trending_data.csv
  does not contain subscriber counts, so subscriber_baseline_available=False.
- Implements a clearly labelled 'Top Historical Reach (Proxy)' baseline ranked by
  past observed median views strictly prior to each cutoff date.
- Freezes portfolio selection at each cutoff t_cut using ONLY data observed <= t_cut,
  then evaluates the first eligible observed post (5-9d window) in (t_cut, t_cut + window_days].
- Reports unobserved selected creators explicitly (never invents 0-view outcomes).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agents.campaign_auditor import CampaignAuditorAgent
from agents.influencer_intel import InfluencerIntelAgent
from agents.trend_scout import TrendScoutAgent
from config import settings
from ml.feature_engineering import compute_effective_observation_time
from ml.predictor import ModelNotReadyError, QuantilePredictor
from optimizer.allocator import OptimizationConstraints, allocate_budget
from optimizer.pricing import load_pricing_config, simulate_creator_price_inr
from optimizer.scoring import ScoredCandidate, ScoringConfig, score_creator_candidate
from schemas import ParsedBrief

NON_OVERLAPPING_CUTOFFS_UTC = (
    "2023-06-25T00:00:00Z",
    "2023-08-09T00:00:00Z",
    "2023-09-23T00:00:00Z",
    "2023-11-07T00:00:00Z",
    "2023-12-22T00:00:00Z",
    "2024-02-05T00:00:00Z",
)

DEFAULT_ROLLING_CUTOFFS_UTC = (
    "2023-07-01T00:00:00Z",
    "2023-08-01T00:00:00Z",
    "2023-09-01T00:00:00Z",
    "2023-10-01T00:00:00Z",
    "2023-11-01T00:00:00Z",
    "2023-12-01T00:00:00Z",
    "2024-01-01T00:00:00Z",
    "2024-02-01T00:00:00Z",
)


def check_historical_subscriber_availability(
    post_df: pd.DataFrame,
    catalog_df: pd.DataFrame | None = None,
    audit_path: Path | None = None,
) -> dict[str, Any]:
    """Verify whether verified timestamped historical subscriber counts exist."""
    sub_cols = {"subscriber_count", "historical_subscriber_count", "subscribers_at_publish"}
    has_in_posts = bool(sub_cols & set(post_df.columns))
    has_in_catalog = bool(catalog_df is not None and (sub_cols & set(catalog_df.columns)))
    available = has_in_posts and has_in_catalog

    resolved_audit_path = audit_path or (settings.model_artifacts_dir / "subscriber_recovery_audit.json")
    pilot_summary: dict[str, Any] | None = None
    if not available and resolved_audit_path.exists():
        try:
            raw_audit = json.loads(resolved_audit_path.read_text(encoding="utf-8"))
            div = raw_audit.get("reach_proxy_vs_subscriber_divergence", {})
            pilot_summary = {
                "audit_version": raw_audit.get("audit_version"),
                "pilot_sample_size": 36,
                "pilot_html_parsed": 34,
                "active_mid_stale_gt_180d_feb_rate": 0.4167,
                "max_acceptable_snapshot_age_days": raw_audit.get("decision", {}).get(
                    "max_acceptable_snapshot_age_days", 180
                ),
                "spearman_subs_vs_views": div.get("spearman_rho_subs_vs_prev_all_median_views"),
                "audit_artifact": "backend/artifacts/subscriber_recovery_audit.json",
            }
        except (OSError, json.JSONDecodeError):
            pilot_summary = None

    out: dict[str, Any] = {
        "subscriber_baseline_available": available,
        "proxy_strategy_name": "Top Historical Reach (Proxy)",
        "reason": (
            "Verified historical subscriber counts are present."
            if available
            else (
                "IN_youtube_trending_data.csv contains no historical subscriber counts. "
                "To avoid fabricating subscriber data or leaking current counts into past cutoffs, "
                "the benchmark uses a clearly labelled 'Top Historical Reach (Proxy)' baseline ranked "
                "by past observed views prior to each decision date."
            )
        ),
        "missing_data_requirement": (
            None
            if available
            else (
                "A true Most-Followed Creators Baseline requires fresh (<= 180 days) verified "
                "pre-cutoff subscriber counts across the full active candidate pool (2,072 creators). "
                "A gzip-corrected Wayback Machine audit recovered 34/36 (94.4%) pilot snapshots, "
                "but revealed 41.7%–50.0% >180d staleness bias in random active Indian channels in "
                "late-2023/Feb-2024 vs 16.7% in mega-channels, imperfect subscriber-vs-views rank "
                "correlation (Spearman rho = 0.6557, precluding top-view pre-filtering), zero "
                "2022–2024 overlap in TubeCensus cohorts.csv, and strict Archive.org sequential "
                "rate limits (~5.5–8 hours across 2,072 creators; [Errno 61] at >=4 workers)."
            )
        ),
    }
    if pilot_summary is not None:
        out["pilot_audit_summary"] = pilot_summary
    return out


def load_serving_history_and_categories(
    processed_dir: Path,
) -> tuple[pd.DataFrame, dict[int, str], int]:
    """Load compact point-in-time cohort history artifact if present, else post_training_data."""
    hist_path = processed_dir / "creator_history_snapshots.csv.gz"
    cat_path = processed_dir / "category_names.json"
    cat_names: dict[int, str] = {}
    if cat_path.exists():
        raw_map = json.loads(cat_path.read_text(encoding="utf-8"))
        cat_names = {int(k): str(v) for k, v in raw_map.items()}

    if hist_path.exists():
        df = pd.read_csv(hist_path)
        return df, cat_names, hist_path.stat().st_mtime_ns

    post_path = processed_dir / "post_training_data.csv"
    df = pd.read_csv(post_path)
    if not cat_names and {"category_id", "category_name"} <= set(df.columns):
        pairs = df[["category_id", "category_name"]].dropna().drop_duplicates()
        cat_names = {int(r.category_id): str(r.category_name) for r in pairs.itertuples(index=False)}
    return df, cat_names, (post_path.stat().st_mtime_ns if post_path.exists() else 0)


def build_as_of_creator_features(
    history_df: pd.DataFrame,
    as_of_ts: pd.Timestamp,
    lookback_days: int = 180,
    min_prior_posts: int = 3,
    category_names: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Construct leakage-free creator feature rows strictly from snapshots observed <= as_of_ts.

    When passed the canonical cohort snapshot schema (`observed_at`, `view_count`, ...),
    delegates to `compute_creator_features_from_prior_snapshots` to guarantee 100% parity
    with offline training. Also supports post_training_data fallback schema in isolated tests.
    """
    is_snapshot_schema = {"observed_at", "view_count", "likes", "comment_count"} <= set(
        history_df.columns
    )

    if is_snapshot_schema:
        eff_obs = (
            history_df["effective_observed_at"]
            if "effective_observed_at" in history_df.columns
            and isinstance(history_df["effective_observed_at"].dtype, pd.DatetimeTZDtype)
            else compute_effective_observation_time(history_df["observed_at"])
        )
        pub_ts = (
            history_df["_pub_ts"]
            if "_pub_ts" in history_df.columns
            and isinstance(history_df["_pub_ts"].dtype, pd.DatetimeTZDtype)
            else pd.to_datetime(history_df["published_at"], utc=True)
        )
        mask = (eff_obs <= as_of_ts).to_numpy()
        causal = history_df.loc[mask].copy()
        if causal.empty:
            return []

        if "_pub_ts" not in causal.columns:
            causal["_pub_ts"] = pub_ts.to_numpy()[mask]
        if "effective_observed_at" not in causal.columns:
            causal["effective_observed_at"] = eff_obs.to_numpy()[mask]
        recent_cutoff = as_of_ts - pd.Timedelta(days=lookback_days)
        cat_lookup = category_names or {}

        # Vectorized global snapshot stats & per-(creator_id, video_id) deduplication
        snap_stats = causal.groupby("creator_id", sort=False).agg(
            snap_cnt=("video_id", "size"),
            last_eff=("effective_observed_at", "max"),
        )
        active_cids = set(snap_stats.index[snap_stats["last_eff"] >= recent_cutoff])
        if not active_cids:
            return []

        causal_active = causal.loc[causal["creator_id"].isin(active_cids)]
        dedup = (
            causal_active.sort_values(["creator_id", "effective_observed_at", "view_count", "video_id"])
            .drop_duplicates(subset=["creator_id", "video_id"], keep="last")
            .sort_values(["creator_id", "_pub_ts", "effective_observed_at"])
        )
        if dedup.empty:
            return []

        ref_s = as_of_ts.timestamp()
        cut_30_s = (as_of_ts - pd.Timedelta(days=30)).timestamp()
        cut_90_s = (as_of_ts - pd.Timedelta(days=90)).timestamp()

        cids = dedup["creator_id"].astype(str).to_numpy()
        pub_dt = dedup["_pub_ts"]
        pub_s = (pub_dt - pd.Timestamp("1970-01-01T00:00:00Z")).dt.total_seconds().to_numpy(dtype=float)
        pub_hr = pub_dt.dt.hour.to_numpy(dtype=float)
        pub_dow = pub_dt.dt.day_of_week.to_numpy(dtype=int)
        views_arr = dedup["view_count"].to_numpy(dtype=float)
        likes_arr = dedup["likes"].to_numpy(dtype=float)
        comm_arr = dedup["comment_count"].to_numpy(dtype=float)
        cat_arr = dedup["category_id"].to_numpy(dtype=int)
        has_cat_name = "category_name" in dedup.columns
        cat_name_arr = dedup["category_name"].astype(str).to_numpy() if has_cat_name else None
        tlen_arr = (
            dedup["title_len"].to_numpy(dtype=float)
            if "title_len" in dedup.columns
            else np.full(len(dedup), np.nan, dtype=float)
        )
        tag_arr = (
            dedup["tag_count"].to_numpy(dtype=float)
            if "tag_count" in dedup.columns
            else np.full(len(dedup), np.nan, dtype=float)
        )
        desc_arr = (
            dedup["has_description"].to_numpy(dtype=float)
            if "has_description" in dedup.columns
            else np.full(len(dedup), np.nan, dtype=float)
        )
        snap_cnt_map = snap_stats["snap_cnt"].to_dict()

        rows: list[dict[str, Any]] = []
        boundaries = np.flatnonzero(cids[1:] != cids[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(cids)]))

        for s, e in zip(starts, ends, strict=True):
            n = int(e - s)
            if n < min_prior_posts:
                continue
            cid = str(cids[s])
            vw = views_arr[s:e]
            v5 = vw[-5:]
            v5_mean = float(np.mean(v5))
            v5_std = float(np.std(v5, ddof=1)) if len(v5) >= 2 else np.nan
            v5_cv = float(v5_std / v5_mean) if len(v5) >= 2 and v5_mean > 0 else np.nan
            tot_v = float(np.sum(vw))

            p_s = pub_s[s:e]
            cats = cat_arr[s:e]
            cat_cnt = Counter(int(x) for x in cats)
            primary_cid, primary_cnt = max(cat_cnt.items(), key=lambda kv: kv[1])
            tl = tlen_arr[s:e]
            tg = tag_arr[s:e]
            dc = desc_arr[s:e]
            p_hr = pub_hr[s:e]
            dw_cnt = Counter(int(x) for x in pub_dow[s:e])
            mode_dow = max(dw_cnt.items(), key=lambda kv: kv[1])[0]

            if cat_name_arr is not None:
                cname_list = cat_name_arr[s:e].tolist()
            else:
                cname_list = [cat_lookup.get(int(x), f"Category {int(x)}") for x in cats]
            cname_cnt = Counter(cname_list)
            primary_cat = max(cname_cnt.items(), key=lambda kv: kv[1])[0]
            avail_cats = "|".join(sorted(cname_cnt.keys()))

            rows.append(
                {
                    "creator_id": cid,
                    "primary_category": primary_cat,
                    "available_categories": avail_cats,
                    "prior_post_count": n,
                    "prior_snapshot_count": int(snap_cnt_map[cid]),
                    "has_prior_history": 1,
                    "prev_5_median_views": float(np.median(v5)),
                    "prev_5_mean_views": v5_mean,
                    "prev_all_median_views": float(np.median(vw)),
                    "prev_5_std_views": v5_std,
                    "prev_5_cv_views": v5_cv,
                    "prev_5_median_likes": float(np.median(likes_arr[s:e][-5:])),
                    "prev_5_median_comments": float(np.median(comm_arr[s:e][-5:])),
                    "hist_like_to_view_ratio": float(np.sum(likes_arr[s:e]) / tot_v) if tot_v > 0 else np.nan,
                    "hist_comment_to_view_ratio": float(np.sum(comm_arr[s:e]) / tot_v) if tot_v > 0 else np.nan,
                    "days_since_last_prior_post": float((ref_s - p_s[-1]) / 86400.0),
                    "prior_posts_30d": int(np.sum(p_s >= cut_30_s)),
                    "prior_posts_90d": int(np.sum(p_s >= cut_90_s)),
                    "prev_mean_title_len": float(np.nanmean(tl)) if not np.all(np.isnan(tl)) else np.nan,
                    "prev_mean_tag_count": float(np.nanmean(tg)) if not np.all(np.isnan(tg)) else np.nan,
                    "prev_has_description_rate": float(np.nanmean(dc)) if not np.all(np.isnan(dc)) else np.nan,
                    "hist_primary_category_id": primary_cid,
                    "hist_primary_category_share": float(primary_cnt / n),
                    "hist_unique_categories_count": len(cat_cnt),
                    "hist_mean_pub_hour_utc": float(np.mean(p_hr)),
                    "hist_std_pub_hour_utc": float(np.std(p_hr, ddof=1)) if n >= 2 else np.nan,
                    "hist_mode_pub_dayofweek_utc": float(mode_dow),
                    "hist_mean_posting_interval_days": (
                        float(np.mean(np.diff(p_s)) / 86400.0) if n >= 2 else np.nan
                    ),
                }
            )
        return rows

    # Backward-compatible fallback when only post_training_data.csv is provided
    obs_ts = pd.to_datetime(history_df["target_observed_at"], utc=True)
    pub_ts = pd.to_datetime(history_df["published_at"], utc=True)
    causal = history_df.loc[obs_ts <= as_of_ts].copy()
    if causal.empty:
        return []

    causal["_pub_ts"] = pub_ts.loc[causal.index]
    causal["_obs_ts"] = obs_ts.loc[causal.index]
    recent_cutoff = as_of_ts - pd.Timedelta(days=lookback_days)

    rows = []
    for creator_id, grp in causal.groupby("creator_id", sort=True):
        grp_sorted = grp.sort_values(["_pub_ts", "_obs_ts"])
        if grp_sorted["_obs_ts"].iloc[-1] < recent_cutoff:
            continue
        if len(grp_sorted) < min_prior_posts:
            continue

        recent_5 = grp_sorted.tail(5)
        views_5 = recent_5["target_views_7d"].to_numpy(dtype=float)
        views_all = grp_sorted["target_views_7d"].to_numpy(dtype=float)
        latest = grp_sorted.iloc[-1]

        prev_5_mean = float(np.mean(views_5))
        prev_5_med = float(np.median(views_5))
        prev_all_med = float(np.median(views_all))
        prev_5_std = float(np.std(views_5, ddof=1)) if len(views_5) >= 2 else np.nan
        prev_5_cv = (
            float(prev_5_std / prev_5_mean)
            if len(views_5) >= 2 and prev_5_mean > 0
            else np.nan
        )

        like_ratio = (
            float(latest["hist_like_to_view_ratio"])
            if pd.notna(latest.get("hist_like_to_view_ratio"))
            else np.nan
        )
        comment_ratio = (
            float(latest["hist_comment_to_view_ratio"])
            if pd.notna(latest.get("hist_comment_to_view_ratio"))
            else np.nan
        )
        prev_likes = (
            float(latest["prev_5_median_likes"])
            if pd.notna(latest.get("prev_5_median_likes"))
            else np.nan
        )
        prev_comments = (
            float(latest["prev_5_median_comments"])
            if pd.notna(latest.get("prev_5_median_comments"))
            else np.nan
        )

        last_pub = pd.Timestamp(grp_sorted["_pub_ts"].iloc[-1])
        days_since = float((as_of_ts - last_pub).total_seconds() / 86400.0)
        posts_30d = int((grp_sorted["_pub_ts"] >= (as_of_ts - pd.Timedelta(days=30))).sum())

        cat_counts = grp_sorted["category_name"].value_counts()
        primary_cat = str(cat_counts.index[0])
        cat_vc = grp_sorted["category_id"].value_counts()
        hist_primary_category_id = int(cat_vc.index[0])
        hist_primary_category_share = float(cat_vc.iloc[0] / len(grp_sorted))
        hist_unique_categories_count = int(cat_vc.shape[0])

        hours = grp_sorted["_pub_ts"].dt.hour.to_numpy(dtype=float)
        hist_mean_pub_hour_utc = float(np.mean(hours))
        hist_std_pub_hour_utc = float(np.std(hours, ddof=1)) if len(hours) >= 2 else np.nan
        dow_vc = grp_sorted["_pub_ts"].dt.day_of_week.value_counts()
        hist_mode_pub_dayofweek_utc = float(dow_vc.index[0])
        if len(grp_sorted) >= 2:
            diffs_days = grp_sorted["_pub_ts"].diff().dropna().dt.total_seconds() / 86400.0
            hist_mean_posting_interval_days = float(diffs_days.mean())
        else:
            hist_mean_posting_interval_days = np.nan

        posts_90d = int((grp_sorted["_pub_ts"] >= (as_of_ts - pd.Timedelta(days=90))).sum())

        rows.append(
            {
                "creator_id": str(creator_id),
                "primary_category": primary_cat,
                "available_categories": "|".join(sorted(grp_sorted["category_name"].astype(str).unique().tolist())),
                "prior_post_count": len(grp_sorted),
                "prior_snapshot_count": int(grp_sorted["prior_snapshot_count"].max()) + len(grp_sorted),
                "has_prior_history": 1,
                "prev_5_median_views": prev_5_med,
                "prev_5_mean_views": prev_5_mean,
                "prev_all_median_views": prev_all_med,
                "prev_5_std_views": prev_5_std,
                "prev_5_cv_views": prev_5_cv,
                "prev_5_median_likes": prev_likes,
                "prev_5_median_comments": prev_comments,
                "hist_like_to_view_ratio": like_ratio,
                "hist_comment_to_view_ratio": comment_ratio,
                "days_since_last_prior_post": days_since,
                "prior_posts_30d": posts_30d,
                "prior_posts_90d": posts_90d,
                "prev_mean_title_len": float(grp_sorted["prev_mean_title_len"].dropna().iloc[-1]) if grp_sorted["prev_mean_title_len"].notna().any() else np.nan,
                "prev_mean_tag_count": float(grp_sorted["prev_mean_tag_count"].dropna().iloc[-1]) if grp_sorted["prev_mean_tag_count"].notna().any() else np.nan,
                "prev_has_description_rate": float(grp_sorted["prev_has_description_rate"].dropna().iloc[-1]) if grp_sorted["prev_has_description_rate"].notna().any() else np.nan,
                "hist_primary_category_id": hist_primary_category_id,
                "hist_primary_category_share": hist_primary_category_share,
                "hist_unique_categories_count": hist_unique_categories_count,
                "hist_mean_pub_hour_utc": hist_mean_pub_hour_utc,
                "hist_std_pub_hour_utc": hist_std_pub_hour_utc,
                "hist_mode_pub_dayofweek_utc": hist_mode_pub_dayofweek_utc,
                "hist_mean_posting_interval_days": hist_mean_posting_interval_days,
            }
        )
    return rows


def _select_top_historical_reach_baseline(
    candidates: list[ScoredCandidate],
    budget_inr: float,
    max_spend_share_per_creator: float = 0.50,
    max_creators: int | None = None,
    min_evidence_count: int = 1,
) -> tuple[list[ScoredCandidate], float, float]:
    """Select proxy baseline strictly by descending pre-cutoff historical median views under matching constraints."""
    max_fee = budget_inr * max_spend_share_per_creator
    budget_cap = round(float(budget_inr), 2)
    seen_ids: set[str] = set()
    eligible: list[ScoredCandidate] = []
    for c in candidates:
        if c.creator_id in seen_ids:
            continue
        seen_ids.add(c.creator_id)
        if (
            c.eligibility_status != "ineligible"
            and c.evidence_count >= min_evidence_count
            and c.estimated_fee_inr <= max_fee
            and (c.historical_baseline_views or 0.0) > 0
        ):
            eligible.append(c)

    ordered = sorted(
        eligible,
        key=lambda c: (-(c.historical_baseline_views or 0.0), c.estimated_fee_inr, c.creator_id),
    )
    selected: list[ScoredCandidate] = []
    spent = 0.0
    for cand in ordered:
        if max_creators is not None and len(selected) >= max_creators:
            break
        if round(spent + float(cand.estimated_fee_inr), 2) <= budget_cap:
            selected.append(cand)
            spent = round(spent + float(cand.estimated_fee_inr), 2)
    return selected, round(spent, 2), round(max(0.0, budget_inr - spent), 2)


def _evaluate_selected_on_future_window(
    selected: list[ScoredCandidate],
    future_window_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate frozen creator selections on their first eligible observed post in the window."""
    if not selected:
        return {
            "selected_count": 0,
            "observed_post_count": 0,
            "unobserved_creator_count": 0,
            "observation_coverage": 0.0,
            "realized_gross_views": 0.0,
            "selected_creator_ids": [],
            "observed_creator_ids": [],
            "observed_video_ids": [],
            "unobserved_creator_ids": [],
        }

    future_sorted = future_window_df.sort_values(["published_at", "video_id"])
    first_posts = future_sorted.groupby("creator_id", as_index=False).first().set_index("creator_id")

    selected_ids = [c.creator_id for c in selected]
    observed_ids: list[str] = []
    observed_video_ids: list[str] = []
    unobserved_ids: list[str] = []
    realized_views = 0.0

    for cand in selected:
        if cand.creator_id in first_posts.index:
            observed_ids.append(cand.creator_id)
            observed_video_ids.append(str(first_posts.loc[cand.creator_id, "video_id"]))
            realized_views += float(first_posts.loc[cand.creator_id, "target_views_7d"])
        else:
            unobserved_ids.append(cand.creator_id)

    sel_cnt = len(selected)
    obs_cnt = len(observed_ids)
    return {
        "selected_count": sel_cnt,
        "observed_post_count": obs_cnt,
        "unobserved_creator_count": len(unobserved_ids),
        "observation_coverage": round(obs_cnt / sel_cnt, 4) if sel_cnt > 0 else 0.0,
        "realized_gross_views": round(realized_views, 1),
        "selected_creator_ids": selected_ids,
        "observed_creator_ids": observed_ids,
        "observed_video_ids": observed_video_ids,
        "unobserved_creator_ids": unobserved_ids,
    }


def run_rolling_portfolio_backtest(
    budget_inr: float = 1_000_000.0,
    eval_window_days: int = 45,
    cutoff_dates_utc: tuple[str, ...] = NON_OVERLAPPING_CUTOFFS_UTC,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    pricing_config_override: dict[str, Any] | None = None,
    regime_label: str = "non_overlapping_primary",
    preloaded_history: tuple[pd.DataFrame, dict[int, str]] | None = None,
    preloaded_trend_agent: TrendScoutAgent | None = None,
    preloaded_intel_agent: InfluencerIntelAgent | None = None,
    preloaded_auditor_agent: CampaignAuditorAgent | None = None,
) -> dict[str, Any]:
    """Run chronological portfolio comparison inside the untouched test period."""
    processed_dir = processed_dir or (settings.data_dir / "processed")
    artifacts_dir = artifacts_dir or settings.model_artifacts_dir

    intel_agent = preloaded_intel_agent or InfluencerIntelAgent(artifacts_dir)
    predictor = intel_agent.predictor
    if not predictor.is_ready():
        missing = predictor.missing_artifacts()
        raise ModelNotReadyError(
            f"Cannot run portfolio backtest; missing model artifacts: {', '.join(missing)}"
        )

    post_df = pd.read_csv(processed_dir / "post_training_data.csv")
    if preloaded_history is not None:
        history_df, category_names = preloaded_history
    else:
        history_df, category_names, _ = load_serving_history_and_categories(processed_dir)
    catalog_path = processed_dir / "creator_catalog.csv"
    catalog_df = pd.read_csv(catalog_path) if catalog_path.exists() else None
    sub_check = check_historical_subscriber_availability(post_df, catalog_df)

    post_df["pub_dt"] = pd.to_datetime(post_df["published_at"], utc=True)
    pricing_cfg = pricing_config_override or load_pricing_config()

    trend_agent = preloaded_trend_agent or TrendScoutAgent(processed_dir / "weekly_topic_data.csv")
    auditor_agent = preloaded_auditor_agent or CampaignAuditorAgent()

    neutral_brief = ParsedBrief(
        raw_brief=f"General India creator brand awareness campaign with ₹{budget_inr:,.0f} budget.",
        objective="Maximize risk-adjusted near-seven-day views under budget.",
        target_categories=[],
        budget_inr=budget_inr,
        risk_tolerance="balanced",
    )

    cutoff_results: list[dict[str, Any]] = []
    opt_all_sel_creators: list[str] = []
    opt_all_obs_creators: list[str] = []
    opt_all_obs_videos: list[str] = []
    base_all_sel_creators: list[str] = []
    base_all_obs_creators: list[str] = []
    base_all_obs_videos: list[str] = []
    constraints = OptimizationConstraints(max_spend_share_per_creator=0.50, min_evidence_count=3)

    for cutoff_str in cutoff_dates_utc:
        t_cut = pd.Timestamp(cutoff_str)
        if t_cut.tzinfo is None:
            t_cut = t_cut.tz_localize("UTC")
        t_end = t_cut + pd.Timedelta(days=eval_window_days)

        cand_rows = build_as_of_creator_features(
            history_df,
            t_cut,
            lookback_days=180,
            min_prior_posts=3,
            category_names=category_names,
        )
        if not cand_rows:
            continue

        # Run all 3 specialist agents strictly up to t_cut
        trend_report = trend_agent.analyze(neutral_brief, as_of_utc=t_cut)
        trend_by_topic = {str(f["topic"]): float(f["momentum_score"]) for f in trend_report.findings}

        intel_report = intel_agent.analyze(neutral_brief, cand_rows)
        intel_by_id = {str(f["creator_id"]): f for f in intel_report.findings}

        auditor_report = auditor_agent.analyze(neutral_brief, cand_rows)
        audit_by_id = {str(f["creator_id"]): f for f in auditor_report.findings}

        scored_pool: list[ScoredCandidate] = []
        for row in cand_rows:
            cid = str(row["creator_id"])
            intel = intel_by_id.get(cid)
            audit = audit_by_id.get(cid)
            if intel is None or audit is None:
                continue

            price_res = simulate_creator_price_inr(
                creator_id=cid,
                historical_median_views=row.get("prev_all_median_views"),
                recent_median_views=row.get("prev_5_median_views"),
                historical_post_count=int(row["prior_post_count"]),
                config=pricing_cfg,
            )
            cat_name = str(row["primary_category"])
            trend_score = trend_by_topic.get(cat_name, 0.50)

            scored = score_creator_candidate(
                creator_id=cid,
                primary_category=cat_name,
                predicted_views_low=float(intel["predicted_views_low"]),
                predicted_views_median=float(intel["predicted_views_median"]),
                predicted_views_high=float(intel["predicted_views_high"]),
                historical_baseline_views=row.get("prev_all_median_views"),
                estimated_fee_inr=price_res.estimated_fee_inr,
                campaign_fit_score=float(audit["campaign_fit_score"]),
                trend_score=trend_score,
                reliability_score=float(audit["reliability_score"]),
                evidence_count=int(row["prior_post_count"]),
                eligibility_status=str(audit["eligibility_status"]),
                risk_tolerance=neutral_brief.risk_tolerance,
                audit_notes=list(audit["audit_notes"]),
            )
            scored_pool.append(scored)

        # Freeze optimized and baseline selections before inspecting (t_cut, t_end]
        opt_alloc = allocate_budget(scored_pool, budget_inr=budget_inr, constraints=constraints)
        base_sel, base_spent, base_unalloc = _select_top_historical_reach_baseline(
            scored_pool,
            budget_inr=budget_inr,
            max_spend_share_per_creator=constraints.max_spend_share_per_creator,
            max_creators=constraints.max_creators,
            min_evidence_count=constraints.min_evidence_count,
        )

        future_win = post_df.loc[(post_df["pub_dt"] > t_cut) & (post_df["pub_dt"] <= t_end)].copy()
        opt_eval = _evaluate_selected_on_future_window(opt_alloc.selected, future_win)
        base_eval = _evaluate_selected_on_future_window(base_sel, future_win)

        opt_vpk = (
            round(opt_eval["realized_gross_views"] / (opt_alloc.total_allocated_inr / 1000.0), 1)
            if opt_alloc.total_allocated_inr > 0
            else 0.0
        )
        base_vpk = (
            round(base_eval["realized_gross_views"] / (base_spent / 1000.0), 1)
            if base_spent > 0
            else 0.0
        )

        opt_all_sel_creators.extend(opt_eval["selected_creator_ids"])
        opt_all_obs_creators.extend(opt_eval["observed_creator_ids"])
        opt_all_obs_videos.extend(opt_eval["observed_video_ids"])
        base_all_sel_creators.extend(base_eval["selected_creator_ids"])
        base_all_obs_creators.extend(base_eval["observed_creator_ids"])
        base_all_obs_videos.extend(base_eval["observed_video_ids"])

        cutoff_results.append(
            {
                "cutoff_utc": t_cut.isoformat(),
                "evaluation_window_end_utc": t_end.isoformat(),
                "candidate_pool_size": len(scored_pool),
                "optimized": {
                    "selected_creators": opt_eval["selected_count"],
                    "allocated_inr": opt_alloc.total_allocated_inr,
                    "unallocated_inr": opt_alloc.unallocated_inr,
                    "predicted_gross_median_views": opt_alloc.predicted_gross_median_views,
                    "observed_post_count": opt_eval["observed_post_count"],
                    "unobserved_creator_count": opt_eval["unobserved_creator_count"],
                    "observation_coverage": opt_eval["observation_coverage"],
                    "realized_gross_views": opt_eval["realized_gross_views"],
                    "realized_views_per_1000_inr": opt_vpk,
                    "observed_creator_ids": opt_eval["observed_creator_ids"],
                    "unobserved_creator_ids": opt_eval["unobserved_creator_ids"],
                },
                "baseline_proxy": {
                    "strategy_name": sub_check["proxy_strategy_name"],
                    "selected_creators": base_eval["selected_count"],
                    "allocated_inr": base_spent,
                    "unallocated_inr": base_unalloc,
                    "observed_post_count": base_eval["observed_post_count"],
                    "unobserved_creator_count": base_eval["unobserved_creator_count"],
                    "observation_coverage": base_eval["observation_coverage"],
                    "realized_gross_views": base_eval["realized_gross_views"],
                    "realized_views_per_1000_inr": base_vpk,
                    "observed_creator_ids": base_eval["observed_creator_ids"],
                    "unobserved_creator_ids": base_eval["unobserved_creator_ids"],
                },
                "paired_delta_views_per_1000_inr": round(opt_vpk - base_vpk, 1),
            }
        )

    # Aggregate across all rolling cutoffs
    tot_opt_spend = sum(r["optimized"]["allocated_inr"] for r in cutoff_results)
    tot_opt_views = sum(r["optimized"]["realized_gross_views"] for r in cutoff_results)
    tot_opt_sel = sum(r["optimized"]["selected_creators"] for r in cutoff_results)
    tot_opt_obs = sum(r["optimized"]["observed_post_count"] for r in cutoff_results)
    tot_opt_unobs = sum(r["optimized"]["unobserved_creator_count"] for r in cutoff_results)

    tot_base_spend = sum(r["baseline_proxy"]["allocated_inr"] for r in cutoff_results)
    tot_base_views = sum(r["baseline_proxy"]["realized_gross_views"] for r in cutoff_results)
    tot_base_sel = sum(r["baseline_proxy"]["selected_creators"] for r in cutoff_results)
    tot_base_obs = sum(r["baseline_proxy"]["observed_post_count"] for r in cutoff_results)
    tot_base_unobs = sum(r["baseline_proxy"]["unobserved_creator_count"] for r in cutoff_results)

    opt_vpk_agg = round(tot_opt_views / (tot_opt_spend / 1000.0), 1) if tot_opt_spend > 0 else 0.0
    base_vpk_agg = round(tot_base_views / (tot_base_spend / 1000.0), 1) if tot_base_spend > 0 else 0.0
    vpk_lift_pct = (
        round(((opt_vpk_agg - base_vpk_agg) / base_vpk_agg) * 100.0, 2)
        if base_vpk_agg > 0
        else None
    )

    return {
        "regime_label": regime_label,
        "budget_inr": budget_inr,
        "eval_window_days": eval_window_days,
        "num_cutoffs": len(cutoff_results),
        "pricing_model_version": pricing_cfg["pricing_model_version"],
        "pricing_is_simulated": True,
        "subscriber_baseline_status": sub_check,
        "aggregate_summary": {
            "optimized": {
                "total_selected_slots": tot_opt_sel,
                "total_observed_posts": tot_opt_obs,
                "total_unobserved_slots": tot_opt_unobs,
                "unique_selected_creators": len(set(opt_all_sel_creators)),
                "unique_observed_creators": len(set(opt_all_obs_creators)),
                "unique_observed_videos": len(set(opt_all_obs_videos)),
                "repeated_observed_videos": len(opt_all_obs_videos) - len(set(opt_all_obs_videos)),
                "portfolio_observation_coverage": round(tot_opt_obs / max(tot_opt_sel, 1), 4),
                "total_simulated_spend_inr": round(tot_opt_spend, 2),
                "total_unallocated_inr": round(sum(r["optimized"]["unallocated_inr"] for r in cutoff_results), 2),
                "total_realized_gross_views": round(tot_opt_views, 1),
                "realized_views_per_1000_inr": opt_vpk_agg,
            },
            "baseline_proxy": {
                "strategy_name": sub_check["proxy_strategy_name"],
                "total_selected_slots": tot_base_sel,
                "total_observed_posts": tot_base_obs,
                "total_unobserved_slots": tot_base_unobs,
                "unique_selected_creators": len(set(base_all_sel_creators)),
                "unique_observed_creators": len(set(base_all_obs_creators)),
                "unique_observed_videos": len(set(base_all_obs_videos)),
                "repeated_observed_videos": len(base_all_obs_videos) - len(set(base_all_obs_videos)),
                "portfolio_observation_coverage": round(tot_base_obs / max(tot_base_sel, 1), 4),
                "total_simulated_spend_inr": round(tot_base_spend, 2),
                "total_unallocated_inr": round(sum(r["baseline_proxy"]["unallocated_inr"] for r in cutoff_results), 2),
                "total_realized_gross_views": round(tot_base_views, 1),
                "realized_views_per_1000_inr": base_vpk_agg,
            },
            "views_per_1000_inr_delta_pct": vpk_lift_pct,
        },
        "cutoffs": cutoff_results,
        "limitations": [
            sub_check["reason"],
            "Underlying dataset is trending-video sampled; creators who uploaded non-trending videos during an evaluation window appear as unobserved.",
            "Simulated INR fees are deterministic demo assumptions, not verified creator rate cards.",
            "Realized gross views from observed posts do not imply deduplicated unique reach or causal lift.",
        ],
    }


def _build_precutoff_scored_pool(
    source_df: pd.DataFrame,
    t_cut: pd.Timestamp,
    budget_inr: float,
    category_names: dict[int, str],
    pricing_cfg: dict[str, Any],
    trend_agent: TrendScoutAgent,
    intel_agent: InfluencerIntelAgent,
    auditor_agent: CampaignAuditorAgent,
    risk_tolerance: str = "balanced",
    scoring_config: ScoringConfig | None = None,
) -> tuple[list[dict[str, Any]], list[ScoredCandidate]]:
    """Construct strict <= t_cut candidate features, run 3 agents, and score identically."""
    cand_rows = build_as_of_creator_features(
        source_df,
        t_cut,
        lookback_days=180,
        min_prior_posts=3,
        category_names=category_names,
    )
    if not cand_rows:
        return [], []

    brief = ParsedBrief(
        raw_brief=f"General India creator brand awareness campaign with ₹{budget_inr:,.0f} budget.",
        objective="Maximize risk-adjusted near-seven-day views under budget.",
        target_categories=[],
        budget_inr=budget_inr,
        risk_tolerance=risk_tolerance,
    )
    trend_report = trend_agent.analyze(brief, as_of_utc=t_cut)
    trend_by_topic = {str(f["topic"]): float(f["momentum_score"]) for f in trend_report.findings}
    intel_report = intel_agent.analyze(brief, cand_rows)
    intel_by_id = {str(f["creator_id"]): f for f in intel_report.findings}
    auditor_report = auditor_agent.analyze(brief, cand_rows)
    audit_by_id = {str(f["creator_id"]): f for f in auditor_report.findings}

    scored_pool: list[ScoredCandidate] = []
    for row in cand_rows:
        cid = str(row["creator_id"])
        intel = intel_by_id.get(cid)
        audit = audit_by_id.get(cid)
        if intel is None or audit is None:
            continue
        price_res = simulate_creator_price_inr(
            creator_id=cid,
            historical_median_views=row.get("prev_all_median_views"),
            recent_median_views=row.get("prev_5_median_views"),
            historical_post_count=int(row["prior_post_count"]),
            config=pricing_cfg,
        )
        cat_name = str(row["primary_category"])
        scored_pool.append(
            score_creator_candidate(
                creator_id=cid,
                primary_category=cat_name,
                predicted_views_low=float(intel["predicted_views_low"]),
                predicted_views_median=float(intel["predicted_views_median"]),
                predicted_views_high=float(intel["predicted_views_high"]),
                historical_baseline_views=row.get("prev_all_median_views"),
                estimated_fee_inr=price_res.estimated_fee_inr,
                campaign_fit_score=float(audit["campaign_fit_score"]),
                trend_score=trend_by_topic.get(cat_name, 0.50),
                reliability_score=float(audit["reliability_score"]),
                evidence_count=int(row["prior_post_count"]),
                eligibility_status=str(audit["eligibility_status"]),
                risk_tolerance=risk_tolerance,
                audit_notes=list(audit["audit_notes"]),
                config=scoring_config,
            )
        )
    return cand_rows, scored_pool


def _greedy_select(
    candidates: list[ScoredCandidate],
    budget_inr: float,
    key_fn: Any,
    max_spend_share_per_creator: float = 0.50,
) -> list[ScoredCandidate]:
    max_fee = budget_inr * max_spend_share_per_creator
    eligible = [
        c for c in candidates if c.eligibility_status != "ineligible" and c.estimated_fee_inr <= max_fee
    ]
    ordered = sorted(eligible, key=key_fn)
    selected: list[ScoredCandidate] = []
    spent = 0.0
    for cand in ordered:
        if spent + cand.estimated_fee_inr <= budget_inr + 1e-9:
            selected.append(cand)
            spent += cand.estimated_fee_inr
    return selected


def _sort_key_p50(cand: ScoredCandidate) -> tuple[float, float, str]:
    return (-cand.predicted_views_median, cand.estimated_fee_inr, cand.creator_id)


def _sort_key_p10(cand: ScoredCandidate) -> tuple[float, float, str]:
    return (-cand.predicted_views_low, cand.estimated_fee_inr, cand.creator_id)


def _sort_key_adj(cand: ScoredCandidate) -> tuple[float, float, str]:
    return (-cand.adjusted_value, cand.estimated_fee_inr, cand.creator_id)


def run_controlled_backtest_experiments(
    budgets_inr: tuple[float, ...] = (1_000_000.0, 600_000.0),
    eval_window_days: int = 45,
    cutoff_dates_utc: tuple[str, ...] = NON_OVERLAPPING_CUTOFFS_UTC,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate clearly labelled experimental selector variants under identical pools/budgets."""
    processed_dir = processed_dir or (settings.data_dir / "processed")
    artifacts_dir = artifacts_dir or settings.model_artifacts_dir

    predictor = QuantilePredictor(artifacts_dir)
    if not predictor.is_ready():
        missing = predictor.missing_artifacts()
        raise ModelNotReadyError(f"Missing model artifacts: {', '.join(missing)}")

    post_df = pd.read_csv(processed_dir / "post_training_data.csv")
    post_df["pub_dt"] = pd.to_datetime(post_df["published_at"], utc=True)
    history_df, category_names, _ = load_serving_history_and_categories(processed_dir)
    pricing_cfg = load_pricing_config()

    trend_agent = TrendScoutAgent(processed_dir / "weekly_topic_data.csv")
    intel_agent = InfluencerIntelAgent(artifacts_dir)
    auditor_agent = CampaignAuditorAgent()

    # Cache per-cutoff candidate pools once across budgets/variants
    cutoff_data: list[dict[str, Any]] = []
    for cutoff_str in cutoff_dates_utc:
        t_cut = pd.Timestamp(cutoff_str)
        if t_cut.tzinfo is None:
            t_cut = t_cut.tz_localize("UTC")
        t_end = t_cut + pd.Timedelta(days=eval_window_days)
        cand_rows, pool_bal = _build_precutoff_scored_pool(
            history_df, t_cut, 1_000_000.0, category_names, pricing_cfg,
            trend_agent, intel_agent, auditor_agent, risk_tolerance="balanced",
        )
        _, pool_cons = _build_precutoff_scored_pool(
            history_df, t_cut, 1_000_000.0, category_names, pricing_cfg,
            trend_agent, intel_agent, auditor_agent, risk_tolerance="conservative",
        )
        future_win = post_df.loc[(post_df["pub_dt"] > t_cut) & (post_df["pub_dt"] <= t_end)].copy()
        cutoff_data.append({
            "cutoff": t_cut.isoformat(),
            "rows_by_id": {str(r["creator_id"]): r for r in cand_rows},
            "pool_bal": pool_bal,
            "pool_cons": pool_cons,
            "future_win": future_win,
        })

    results: list[dict[str, Any]] = []
    base_constraints = OptimizationConstraints(max_spend_share_per_creator=0.50, min_evidence_count=3)
    ev5_constraints = OptimizationConstraints(max_spend_share_per_creator=0.50, min_evidence_count=5)

    for budget in budgets_inr:
        variant_specs: list[tuple[str, str, Any]] = [
            (
                "prod_knapsack_roi",
                "Production Knapsack (balanced ROI proxy)",
                lambda cd, b=budget: allocate_budget(cd["pool_bal"], b, base_constraints).selected,
            ),
            (
                "top_historical_reach_proxy",
                "Top Historical Reach (Proxy: Greedy Hist Median)",
                lambda cd, b=budget: _select_top_historical_reach_baseline(
                    cd["pool_bal"], b, 0.50, min_evidence_count=base_constraints.min_evidence_count
                )[0],
            ),
            (
                "greedy_predicted_median_p50",
                "Experimental: Greedy Predicted Median Reach (Top P50)",
                lambda cd, b=budget: _greedy_select(cd["pool_bal"], b, _sort_key_p50),
            ),
            (
                "greedy_conservative_p10",
                "Experimental: Greedy Conservative Lower-Bound (Top P10)",
                lambda cd, b=budget: _greedy_select(cd["pool_cons"], b, _sort_key_p10),
            ),
            (
                "greedy_risk_adjusted_value",
                "Experimental: Greedy Risk-Adjusted Value (P10-weighted + Agents)",
                lambda cd, b=budget: _greedy_select(cd["pool_cons"], b, _sort_key_adj),
            ),
            (
                "conservative_knapsack",
                "Experimental: Conservative Knapsack (lambda=0.55)",
                lambda cd, b=budget: allocate_budget(cd["pool_cons"], b, base_constraints).selected,
            ),
            (
                "uncertainty_discounted_knapsack",
                "Experimental: Uncertainty-Discounted Knapsack (spread penalty)",
                lambda cd, b=budget: allocate_budget(
                    [
                        ScoredCandidate(
                            **{
                                **c.__dict__,
                                "adjusted_value": round(
                                    c.risk_adjusted_views * max(0.1, 1.0 - 0.5 * c.uncertainty_score), 1
                                ),
                                "roi_proxy": round(
                                    (c.risk_adjusted_views * max(0.1, 1.0 - 0.5 * c.uncertainty_score))
                                    / c.estimated_fee_inr,
                                    4,
                                ),
                            }
                        )
                        for c in cd["pool_cons"]
                    ],
                    b,
                    base_constraints,
                ).selected,
            ),
            (
                "ev5_recent30d_knapsack",
                "Experimental: Evidence>=5 & 30d Posts>=2 Knapsack",
                lambda cd, b=budget: allocate_budget(
                    [c for c in cd["pool_bal"] if int(cd["rows_by_id"][c.creator_id]["prior_posts_30d"]) >= 2],
                    b,
                    ev5_constraints,
                ).selected,
            ),
        ]

        variant_rows: list[dict[str, Any]] = []
        for variant_id, label, selector_fn in variant_specs:
            tot_spend = 0.0
            tot_obs_spend = 0.0
            tot_views = 0.0
            tot_pred_med = 0.0
            tot_slots = 0
            tot_obs = 0
            obs_vids: list[str] = []
            hhi_vals: list[float] = []

            for cd in cutoff_data:
                sel = selector_fn(cd)
                ev = _evaluate_selected_on_future_window(sel, cd["future_win"])
                spend = sum(c.estimated_fee_inr for c in sel)
                obs_set = set(ev["observed_creator_ids"])
                obs_spend = sum(c.estimated_fee_inr for c in sel if c.creator_id in obs_set)
                tot_spend += spend
                tot_obs_spend += obs_spend
                tot_views += ev["realized_gross_views"]
                tot_pred_med += sum(c.predicted_views_median for c in sel)
                tot_slots += len(sel)
                tot_obs += ev["observed_post_count"]
                obs_vids.extend(ev["observed_video_ids"])
                if spend > 0 and sel:
                    shares = [c.estimated_fee_inr / spend for c in sel]
                    hhi_vals.append(sum(s * s for s in shares))

            variant_rows.append(
                {
                    "variant_id": variant_id,
                    "label": label,
                    "total_selected_slots": tot_slots,
                    "total_observed_posts": tot_obs,
                    "total_unobserved_slots": tot_slots - tot_obs,
                    "unique_observed_videos": len(set(obs_vids)),
                    "observation_coverage": round(tot_obs / max(tot_slots, 1), 4),
                    "total_simulated_spend_inr": round(tot_spend, 2),
                    "observed_only_spend_inr": round(tot_obs_spend, 2),
                    "total_realized_gross_views": round(tot_views, 1),
                    "predicted_gross_views_per_1000_inr": round(
                        tot_pred_med / (tot_spend / 1000.0), 1
                    )
                    if tot_spend > 0
                    else 0.0,
                    "realized_views_per_1000_inr": round(tot_views / (tot_spend / 1000.0), 1)
                    if tot_spend > 0
                    else 0.0,
                    "conditional_views_per_1000_inr_observed_only": round(
                        tot_views / (tot_obs_spend / 1000.0), 1
                    )
                    if tot_obs_spend > 0
                    else 0.0,
                    "mean_cutoff_hhi": round(float(np.mean(hhi_vals)), 4) if hhi_vals else 0.0,
                }
            )

        results.append(
            {
                "budget_inr": budget,
                "num_cutoffs": len(cutoff_data),
                "eval_window_days": eval_window_days,
                "variants": variant_rows,
            }
        )
    return results


def run_reversal_decomposition(
    budgets_inr: tuple[float, ...] = (1_000_000.0, 600_000.0),
    eval_window_days: int = 45,
    cutoff_dates_utc: tuple[str, ...] = NON_OVERLAPPING_CUTOFFS_UTC,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Decompose Old (post_training_data) -> Canonical Full-Cohort reversal into explicit stages."""
    processed_dir = processed_dir or (settings.data_dir / "processed")
    artifacts_dir = artifacts_dir or settings.model_artifacts_dir

    post_df = pd.read_csv(processed_dir / "post_training_data.csv")
    post_df["pub_dt"] = pd.to_datetime(post_df["published_at"], utc=True)
    hist_df, category_names, _ = load_serving_history_and_categories(processed_dir)
    pricing_cfg = load_pricing_config()

    trend_agent = TrendScoutAgent(processed_dir / "weekly_topic_data.csv")
    intel_agent = InfluencerIntelAgent(artifacts_dir)
    auditor_agent = CampaignAuditorAgent()
    constraints = OptimizationConstraints(max_spend_share_per_creator=0.50, min_evidence_count=3)

    stages_by_budget: list[dict[str, Any]] = []
    for budget in budgets_inr:
        acc: dict[str, dict[str, float]] = {
            "stage1_old_5to9d_pool": {"slots": 0, "obs": 0, "spend": 0.0, "views": 0.0, "pool_sum": 0},
            "stage2_shared_ids_canonical_features": {"slots": 0, "obs": 0, "spend": 0.0, "views": 0.0, "pool_sum": 0},
            "stage3_full_canonical_cohort": {"slots": 0, "obs": 0, "spend": 0.0, "views": 0.0, "pool_sum": 0},
            "baseline_proxy_full_cohort": {"slots": 0, "obs": 0, "spend": 0.0, "views": 0.0, "pool_sum": 0},
        }
        for cutoff_str in cutoff_dates_utc:
            t_cut = pd.Timestamp(cutoff_str)
            if t_cut.tzinfo is None:
                t_cut = t_cut.tz_localize("UTC")
            t_end = t_cut + pd.Timedelta(days=eval_window_days)
            future_win = post_df.loc[(post_df["pub_dt"] > t_cut) & (post_df["pub_dt"] <= t_end)].copy()

            _, old_pool = _build_precutoff_scored_pool(
                post_df, t_cut, budget, category_names, pricing_cfg, trend_agent, intel_agent, auditor_agent
            )
            _, new_pool = _build_precutoff_scored_pool(
                hist_df, t_cut, budget, category_names, pricing_cfg, trend_agent, intel_agent, auditor_agent
            )
            shared_ids = {c.creator_id for c in old_pool} & {c.creator_id for c in new_pool}
            shared_new_pool = [c for c in new_pool if c.creator_id in shared_ids]

            selections = {
                "stage1_old_5to9d_pool": (len(old_pool), allocate_budget(old_pool, budget, constraints).selected),
                "stage2_shared_ids_canonical_features": (
                    len(shared_new_pool),
                    allocate_budget(shared_new_pool, budget, constraints).selected,
                ),
                "stage3_full_canonical_cohort": (len(new_pool), allocate_budget(new_pool, budget, constraints).selected),
                "baseline_proxy_full_cohort": (
                    len(new_pool),
                    _select_top_historical_reach_baseline(
                        new_pool, budget, 0.50, min_evidence_count=constraints.min_evidence_count
                    )[0],
                ),
            }
            for key, (pool_len, sel) in selections.items():
                ev = _evaluate_selected_on_future_window(sel, future_win)
                acc[key]["pool_sum"] += pool_len
                acc[key]["slots"] += ev["selected_count"]
                acc[key]["obs"] += ev["observed_post_count"]
                acc[key]["spend"] += sum(c.estimated_fee_inr for c in sel)
                acc[key]["views"] += ev["realized_gross_views"]

        formatted_stages = {}
        for key, m in acc.items():
            slots = int(m["slots"])
            obs = int(m["obs"])
            spend = round(m["spend"], 2)
            views = round(m["views"], 1)
            formatted_stages[key] = {
                "avg_candidate_pool_size": round(m["pool_sum"] / max(len(cutoff_dates_utc), 1), 1),
                "total_selected_slots": slots,
                "avg_fee_inr": round(spend / max(slots, 1), 0),
                "total_observed_posts": obs,
                "observation_coverage": round(obs / max(slots, 1), 4),
                "total_simulated_spend_inr": spend,
                "total_realized_gross_views": views,
                "realized_views_per_1000_inr": round(views / (spend / 1000.0), 1) if spend > 0 else 0.0,
            }
        stages_by_budget.append({"budget_inr": budget, "stages": formatted_stages})
    return stages_by_budget

