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

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agents.campaign_auditor import CampaignAuditorAgent
from agents.influencer_intel import InfluencerIntelAgent
from agents.trend_scout import TrendScoutAgent
from config import settings
from ml.predictor import ModelNotReadyError, QuantilePredictor
from optimizer.allocator import OptimizationConstraints, allocate_budget
from optimizer.pricing import load_pricing_config, simulate_creator_price_inr
from optimizer.scoring import ScoredCandidate, score_creator_candidate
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
) -> dict[str, Any]:
    """Verify whether verified timestamped historical subscriber counts exist."""
    sub_cols = {"subscriber_count", "historical_subscriber_count", "subscribers_at_publish"}
    has_in_posts = bool(sub_cols & set(post_df.columns))
    has_in_catalog = bool(catalog_df is not None and (sub_cols & set(catalog_df.columns)))
    available = has_in_posts and has_in_catalog
    return {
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
    }


def build_as_of_creator_features(
    history_df: pd.DataFrame,
    as_of_ts: pd.Timestamp,
    lookback_days: int = 180,
    min_prior_posts: int = 3,
) -> list[dict[str, Any]]:
    """Construct leakage-free creator feature rows strictly from posts observed <= as_of_ts."""
    obs_ts = pd.to_datetime(history_df["target_observed_at"], utc=True)
    pub_ts = pd.to_datetime(history_df["published_at"], utc=True)
    causal = history_df.loc[obs_ts <= as_of_ts].copy()
    if causal.empty:
        return []

    causal["_pub_ts"] = pub_ts.loc[causal.index]
    causal["_obs_ts"] = obs_ts.loc[causal.index]
    recent_cutoff = as_of_ts - pd.Timedelta(days=lookback_days)

    rows: list[dict[str, Any]] = []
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

        # Carry forward pre-cutoff historical engagement ratios from latest observed snapshot if present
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
                "prev_mean_title_len": float(grp_sorted["prev_mean_title_len"].dropna().iloc[-1]) if grp_sorted["prev_mean_title_len"].notna().any() else 45.0,
                "prev_mean_tag_count": float(grp_sorted["prev_mean_tag_count"].dropna().iloc[-1]) if grp_sorted["prev_mean_tag_count"].notna().any() else 8.0,
                "prev_has_description_rate": float(grp_sorted["prev_has_description_rate"].dropna().iloc[-1]) if grp_sorted["prev_has_description_rate"].notna().any() else 1.0,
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
) -> tuple[list[ScoredCandidate], float, float]:
    """Select baseline portfolio strictly by descending historical median views under identical constraints."""
    max_fee = budget_inr * max_spend_share_per_creator
    eligible = [
        c
        for c in candidates
        if c.eligibility_status != "ineligible"
        and c.estimated_fee_inr <= max_fee
        and (c.historical_baseline_views or 0.0) > 0
    ]
    ordered = sorted(
        eligible,
        key=lambda c: (-(c.historical_baseline_views or 0.0), c.estimated_fee_inr, c.creator_id),
    )
    selected: list[ScoredCandidate] = []
    spent = 0.0
    for cand in ordered:
        if max_creators is not None and len(selected) >= max_creators:
            break
        if spent + cand.estimated_fee_inr <= budget_inr + 1e-9:
            selected.append(cand)
            spent += cand.estimated_fee_inr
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
) -> dict[str, Any]:
    """Run chronological portfolio comparison inside the untouched test period."""
    processed_dir = processed_dir or (settings.data_dir / "processed")
    artifacts_dir = artifacts_dir or settings.model_artifacts_dir

    predictor = QuantilePredictor(artifacts_dir)
    if not predictor.is_ready():
        missing = predictor.missing_artifacts()
        raise ModelNotReadyError(
            f"Cannot run portfolio backtest; missing model artifacts: {', '.join(missing)}"
        )

    post_df = pd.read_csv(processed_dir / "post_training_data.csv")
    catalog_path = processed_dir / "creator_catalog.csv"
    catalog_df = pd.read_csv(catalog_path) if catalog_path.exists() else None
    sub_check = check_historical_subscriber_availability(post_df, catalog_df)

    post_df["pub_dt"] = pd.to_datetime(post_df["published_at"], utc=True)
    pricing_cfg = pricing_config_override or load_pricing_config()

    trend_agent = TrendScoutAgent(processed_dir / "weekly_topic_data.csv")
    intel_agent = InfluencerIntelAgent(artifacts_dir)
    auditor_agent = CampaignAuditorAgent()

    neutral_brief = ParsedBrief(
        raw_brief=f"General India creator brand awareness campaign with ₹{budget_inr:,.0f} budget.",
        objective="Maximize risk-adjusted near-seven-day views under budget.",
        target_categories=[],
        budget_usd=None,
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

        cand_rows = build_as_of_creator_features(post_df, t_cut, lookback_days=180, min_prior_posts=3)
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
