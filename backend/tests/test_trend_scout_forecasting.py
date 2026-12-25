from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agents.trend_scout import TrendScoutAgent
from config import Settings, settings
from main import app
from ml.trend_forecasting import (
    evaluate_trend_forecasting,
    forecast_category_series,
)
from optimizer.allocator import OptimizationConstraints, allocate_budget
from optimizer.scoring import score_creator_candidate
from schemas import CampaignPlanRequest, CampaignRevisionRequest, ParsedBrief
from services.orchestrator import CampaignOrchestrator

client = TestClient(app)


def _make_weekly_rows(
    category_name: str,
    category_id: int,
    start_date: str,
    views_list: list[float],
    videos_list: list[int] | None = None,
) -> list[dict[str, object]]:
    start = pd.Timestamp(start_date, tz="UTC")
    rows: list[dict[str, object]] = []
    vids = videos_list or [10] * len(views_list)
    for idx, (mv, uv) in enumerate(zip(views_list, vids, strict=True)):
        if pd.isna(mv):
            continue
        w = start + pd.Timedelta(days=7 * idx)
        rows.append(
            {
                "week_start_utc": w.isoformat(),
                "category_id": category_id,
                "category_name": category_name,
                "unique_videos": int(uv),
                "unique_creators": max(1, int(uv) - 1),
                "snapshot_count": max(1, int(uv) * 2),
                "median_views": float(mv),
                "mean_views": float(mv) * 1.1,
                "total_views": float(mv) * max(1, int(uv)),
                "total_likes": float(mv) * 0.04,
                "total_comments": float(mv) * 0.003,
            }
        )
    return rows


def _candidate_row(creator_id: str, primary_category: str, cat_id: int) -> dict[str, object]:
    return {
        "creator_id": creator_id,
        "primary_category": primary_category,
        "available_categories": primary_category,
        "prior_post_count": 10,
        "prior_snapshot_count": 20,
        "has_prior_history": 1,
        "prev_5_median_views": 800_000.0,
        "prev_5_mean_views": 820_000.0,
        "prev_all_median_views": 780_000.0,
        "prev_5_std_views": 80_000.0,
        "prev_5_cv_views": 0.097,
        "prev_5_median_likes": 40_000.0,
        "prev_5_median_comments": 2_000.0,
        "hist_like_to_view_ratio": 0.05,
        "hist_comment_to_view_ratio": 0.0025,
        "days_since_last_prior_post": 7.0,
        "prior_posts_30d": 3,
        "prior_posts_90d": 7,
        "prev_mean_title_len": 48.0,
        "prev_mean_tag_count": 8.0,
        "prev_has_description_rate": 1.0,
        "hist_primary_category_id": cat_id,
        "hist_primary_category_share": 1.0,
        "hist_unique_categories_count": 1,
        "hist_mean_pub_hour_utc": 12.0,
        "hist_std_pub_hour_utc": 1.5,
        "hist_mode_pub_dayofweek_utc": 2.0,
        "hist_mean_posting_interval_days": 8.0,
    }


def test_trend_scout_excludes_incomplete_current_week_and_future_weeks(tmp_path: Path) -> None:
    weekly_csv = tmp_path / "weekly_topic_data.csv"
    # 15 weeks starting 2023-01-03; week 14 (index 14) starts 2023-04-11 and ends 2023-04-18.
    views = [200_000.0 + 10_000.0 * i for i in range(14)] + [99_000_000.0, 150_000_000.0]
    rows = _make_weekly_rows("Education", 27, "2023-01-03T00:00:00Z", views)
    pd.DataFrame(rows).to_csv(weekly_csv, index=False)

    brief = ParsedBrief(
        raw_brief="Education campaign ₹6 lakh",
        objective="Awareness",
        target_categories=["Education"],
        budget_inr=600_000.0,
    )
    # Cutoff inside week 14 (2023-04-14 is before 2023-04-11 + 7d = 2023-04-18): week 14 & 15 must NOT leak.
    rep = TrendScoutAgent(weekly_csv).analyze(brief, as_of_utc="2023-04-14T00:00:00Z")
    edu = rep.findings[0]
    assert edu["historical_observations_used"] == 14
    assert edu["evidence_count"] == 14
    assert edu["forecast_median_views"] < 1_000_000.0
    assert edu["topic_kind"] == "youtube_content_category"


def test_trend_scout_forecast_horizons_zero_grid_and_determinism(tmp_path: Path) -> None:
    weekly_csv = tmp_path / "weekly_topic_data.csv"
    # Rising category with two missing (zero-trending-video) weeks inside the grid
    views = [
        300_000.0, 320_000.0, float("nan"), 350_000.0, 380_000.0, 410_000.0,
        float("nan"), 460_000.0, 500_000.0, 550_000.0, 610_000.0, 680_000.0,
        740_000.0, 810_000.0, 890_000.0, 960_000.0,
    ]
    rows = _make_weekly_rows("Education", 27, "2023-01-03T00:00:00Z", views)
    pd.DataFrame(rows).to_csv(weekly_csv, index=False)

    brief = ParsedBrief(
        raw_brief="Launch ₹10 lakh",
        objective="Awareness",
        target_categories=["Education"],
        budget_inr=1_000_000.0,
    )
    agent = TrendScoutAgent(weekly_csv)
    r1 = agent.analyze(brief, as_of_utc="2023-06-01T00:00:00Z", horizon_weeks=4)
    r2 = agent.analyze(brief, as_of_utc="2023-06-01T00:00:00Z", horizon_weeks=4)
    assert r1.model_dump() == r2.model_dump()

    edu = r1.findings[0]
    assert edu["trend_classification"] == "rising"
    assert edu["estimated_growth_pct"] > 8.0
    assert edu["historical_observations_used"] == 14
    assert edu["calendar_weeks_span"] == 16
    assert edu["forecast_horizon_weeks"] == 4
    assert len(edu["predicted_future_views_weekly"]) == 4
    assert len(edu["predicted_future_videos_weekly"]) == 4
    assert edu["forecast_low_views"] <= edu["forecast_median_views"] <= edu["forecast_high_views"]
    assert edu["momentum_score"] > 0.55

    # Also verify forecast_category_series honors custom horizon_weeks
    df = pd.read_csv(weekly_csv)
    df["week_dt"] = pd.to_datetime(df["week_start_utc"], utc=True)
    fc2 = forecast_category_series(
        df.sort_values("week_dt"),
        "Education",
        last_completed_week=df["week_dt"].max(),
        earliest_week=df["week_dt"].min(),
        horizon_weeks=2,
    )
    assert len(fc2.predicted_future_views_weekly) == 2


def test_trend_scout_insufficient_evidence_and_missing_csv(tmp_path: Path) -> None:
    missing_rep = TrendScoutAgent(tmp_path / "does_not_exist.csv").analyze(
        ParsedBrief(raw_brief="Test ₹5 lakh", objective="Test", budget_inr=500_000.0)
    )
    assert missing_rep.confidence == 0.0
    assert missing_rep.findings == []

    weekly_csv = tmp_path / "weekly_topic_data.csv"
    rows = _make_weekly_rows(
        "Pets & Animals",
        15,
        "2023-01-03T00:00:00Z",
        [400_000.0, 500_000.0, 900_000.0, 1_200_000.0, 1_500_000.0],
    )
    pd.DataFrame(rows).to_csv(weekly_csv, index=False)
    rep = TrendScoutAgent(weekly_csv).analyze(
        ParsedBrief(raw_brief="Pets ₹5 lakh", objective="Test", target_categories=["Pets & Animals"], budget_inr=500_000.0),
        as_of_utc="2023-06-01T00:00:00Z",
    )
    pets = rep.findings[0]
    assert pets["trend_classification"] == "insufficient_evidence"
    assert pets["evaluation_status"] == "insufficient_evidence"
    assert pets["momentum_score"] == 0.50


def test_trend_scout_scoring_counterfactual_and_guardrails() -> None:
    # Identical creators except Trend Scout momentum score
    rising = score_creator_candidate(
        creator_id="CR-RISING",
        primary_category="Education",
        predicted_views_low=600_000.0,
        predicted_views_median=1_000_000.0,
        predicted_views_high=1_600_000.0,
        historical_baseline_views=900_000.0,
        estimated_fee_inr=400_000.0,
        campaign_fit_score=0.75,
        trend_score=0.80,
        reliability_score=0.80,
        evidence_count=10,
        eligibility_status="eligible",
    )
    declining = score_creator_candidate(
        creator_id="CR-DECLINING",
        primary_category="Gaming",
        predicted_views_low=600_000.0,
        predicted_views_median=1_000_000.0,
        predicted_views_high=1_600_000.0,
        historical_baseline_views=900_000.0,
        estimated_fee_inr=400_000.0,
        campaign_fit_score=0.75,
        trend_score=0.20,
        reliability_score=0.80,
        evidence_count=10,
        eligibility_status="eligible",
    )
    assert rising.adjusted_value > declining.adjusted_value

    alloc = allocate_budget(
        [declining, rising],
        budget_inr=450_000.0,
        constraints=OptimizationConstraints(max_spend_share_per_creator=1.0),
    )
    assert [c.creator_id for c in alloc.selected] == ["CR-RISING"]

    # Guardrail 1: Strong trend (1.0) CANNOT override ineligible auditor status
    ineligible_hot = score_creator_candidate(
        creator_id="CR-INELIGIBLE",
        primary_category="Education",
        predicted_views_low=600_000.0,
        predicted_views_median=1_000_000.0,
        predicted_views_high=1_600_000.0,
        historical_baseline_views=900_000.0,
        estimated_fee_inr=400_000.0,
        campaign_fit_score=1.0,
        trend_score=1.0,
        reliability_score=1.0,
        evidence_count=10,
        eligibility_status="ineligible",
    )
    assert ineligible_hot.adjusted_value == 0.0

    # Guardrail 2: Strong trend (1.0 -> 1.15x) cannot overcome 5x worse CatBoost views vs neutral (0.50 -> 1.00x)
    weak_model_hot_trend = score_creator_candidate(
        creator_id="CR-WEAK-HOT",
        primary_category="Education",
        predicted_views_low=100_000.0,
        predicted_views_median=200_000.0,
        predicted_views_high=350_000.0,
        historical_baseline_views=200_000.0,
        estimated_fee_inr=400_000.0,
        campaign_fit_score=0.75,
        trend_score=1.0,
        reliability_score=0.80,
        evidence_count=10,
        eligibility_status="eligible",
    )
    strong_model_neutral_trend = score_creator_candidate(
        creator_id="CR-STRONG-NEUTRAL",
        primary_category="Lifestyle",
        predicted_views_low=600_000.0,
        predicted_views_median=1_000_000.0,
        predicted_views_high=1_600_000.0,
        historical_baseline_views=900_000.0,
        estimated_fee_inr=400_000.0,
        campaign_fit_score=0.75,
        trend_score=0.50,
        reliability_score=0.80,
        evidence_count=10,
        eligibility_status="eligible",
    )
    assert strong_model_neutral_trend.adjusted_value > weak_model_hot_trend.adjusted_value

    # Guardrail 3: insufficient_evidence forces trend_score=0.50 -> exact neutral 1.00x multiplier
    neutral_sparse = score_creator_candidate(
        creator_id="CR-SPARSE",
        primary_category="Pets & Animals",
        predicted_views_low=600_000.0,
        predicted_views_median=1_000_000.0,
        predicted_views_high=1_600_000.0,
        historical_baseline_views=900_000.0,
        estimated_fee_inr=400_000.0,
        campaign_fit_score=0.75,
        trend_score=0.50,
        reliability_score=0.80,
        evidence_count=10,
        eligibility_status="eligible",
    )
    assert neutral_sparse.adjusted_value == pytest.approx(
        strong_model_neutral_trend.adjusted_value
    )
    assert "trend=1.00x (score 0.50)" in neutral_sparse.scoring_explanation


def test_trend_scout_end_to_end_orchestrator_causal_influence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (settings.model_artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("Trained CatBoost artifacts required for end-to-end orchestrator test.")

    proc_dir = tmp_path / "data" / "processed"
    proc_dir.mkdir(parents=True)
    # Write a minimal marker file so dataset_exists(tmp_path / "data") passes
    (proc_dir / "post_training_data.csv").write_text("video_id\n", encoding="utf-8")

    # Scenario A: Education strongly rising (+100% ramp), Gaming strongly declining (-65% drop)
    edu_rising = [300_000.0] * 12 + [550_000.0, 800_000.0, 1_100_000.0, 1_400_000.0]
    gam_declining = [1_400_000.0] * 12 + [750_000.0, 500_000.0, 350_000.0, 220_000.0]
    rows_a = _make_weekly_rows("Education", 27, "2023-01-03T00:00:00Z", edu_rising) + _make_weekly_rows(
        "Gaming", 20, "2023-01-03T00:00:00Z", gam_declining
    )
    pd.DataFrame(rows_a).to_csv(proc_dir / "weekly_topic_data.csv", index=False)

    isolated_settings = Settings(
        data_dir=tmp_path / "data",
        model_artifacts_dir=settings.model_artifacts_dir,
        reports_dir=settings.reports_dir,
    )
    orch = CampaignOrchestrator(isolated_settings)

    cutoff = pd.Timestamp("2023-05-30T00:00:00Z")
    # Two identical creators except category/cat_id; keep both features neutral on hist category id?
    # Note CatBoost v2 uses hist_primary_category_id, so we flip Trend Scout series on the SAME two creators
    # to prove that Trend Scout's forecast flips the selected winner even if predictions stay close!
    cands = [
        _candidate_row("CR-101", "Education", 27),
        _candidate_row("CR-202", "Gaming", 20),
    ]
    monkeypatch.setattr(orch, "_get_active_features_cached", lambda **_: (cands, cutoff))

    # Neutral brief (no target_categories bias so fit_score == 0.80 for both);
    # Simulated fee for ~793K effective views is ₹53,000 each, so budget ₹60,000 picks exactly 1.
    plan_a = orch.plan_campaign(
        CampaignPlanRequest(
            brief="General brand launch in India with ₹60,000 budget.",
            budget_inr=60_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert len(plan_a.selected_creators) == 1
    first_pick = plan_a.selected_creators[0]
    assert first_pick.creator_id == "CR-101"
    assert [r.creator_id for r in plan_a.rejected_creators] == ["CR-202"]
    assert "rising" in first_pick.selection_reason.lower()
    assert "+4w forecast" in first_pick.selection_reason
    assert "+4w category forecasts" in plan_a.optimization_explanation

    # Scenario B: Flip Trend Scout data so Education declines and Gaming rises (identical CatBoost inputs!)
    rows_b = _make_weekly_rows("Education", 27, "2023-01-03T00:00:00Z", gam_declining) + _make_weekly_rows(
        "Gaming", 20, "2023-01-03T00:00:00Z", edu_rising
    )
    pd.DataFrame(rows_b).to_csv(proc_dir / "weekly_topic_data.csv", index=False)
    orch_b = CampaignOrchestrator(isolated_settings)
    monkeypatch.setattr(orch_b, "_get_active_features_cached", lambda **_: (cands, cutoff))

    plan_b = orch_b.plan_campaign(
        CampaignPlanRequest(
            brief="General brand launch in India with ₹60,000 budget.",
            budget_inr=60_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert len(plan_b.selected_creators) == 1
    assert plan_b.selected_creators[0].creator_id == "CR-202"
    assert [r.creator_id for r in plan_b.rejected_creators] == ["CR-101"]
    assert plan_b.selected_creators[0].trend_score > 0.55
    assert "rising" in plan_b.selected_creators[0].selection_reason.lower()
    assert "+4w forecast" in plan_b.selected_creators[0].selection_reason
    assert plan_b.total_allocated_inr <= 60_000.0

    # Guardrail 4: Excluded creator (Campaign Auditor ineligible) + tight budget override rising trend
    plan_excluded = orch_b.revise_campaign(
        CampaignRevisionRequest(
            original_brief="General brand launch in India with ₹60,000 budget.",
            revision_instruction="Exclude CR-202.",
            current_budget_inr=60_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in plan_excluded.revised_plan.selected_creators] == ["CR-101"]
    assert [r.creator_id for r in plan_excluded.revised_plan.rejected_creators] == ["CR-202"]
    assert plan_excluded.revised_plan.total_allocated_inr <= 60_000.0


def test_rolling_origin_evaluation_and_api_report(tmp_path: Path) -> None:
    weekly_csv = tmp_path / "weekly_topic_data.csv"
    # Build 40 weekly observations with smooth linear trend so EWMA beats Naive & matches causality
    views = [250_000.0 + 15_000.0 * i + (25_000.0 if i % 2 == 0 else -15_000.0) for i in range(40)]
    rows = _make_weekly_rows("Education", 27, "2023-01-03T00:00:00Z", views)
    pd.DataFrame(rows).to_csv(weekly_csv, index=False)

    ev = evaluate_trend_forecasting(
        weekly_topic_csv=weekly_csv,
        test_origin_start_utc="2023-06-20T00:00:00Z",
        horizon_weeks=4,
    )
    assert ev["available"] is True
    assert ev["rolling_origins_count"] > 5
    ewma_summary = ev["model_comparisons"]["Trend Scout (Log1p EWMA alpha=0.25)"]
    assert len(ewma_summary["by_horizon"]) == 4
    assert ewma_summary["overall"]["mae"] >= 0.0
    assert ev["mae_delta_vs_naive_pct"] is not None

    if (settings.reports_dir / "evaluation.json").exists():
        resp = client.get("/api/model/report")
        assert resp.status_code == 200
        body = resp.json()
        te = body["trend_evaluation"]
        assert te["available"] is True
        assert te["rolling_origins_count"] == 39
        # Disjoint reconciliation: always_sufficient + mixed + always_sparse == evaluated (15)
        assert (
            te["categories_always_sufficient_count"]
            + len(te["categories_mixed_cadence"])
            + len(te["categories_always_sparse"])
            == te["categories_evaluated_count"]
            == 15
        )
        # Identical common evaluation population across all 4 models (all=2047, suff=2015)
        for m in te["model_comparisons"].values():
            assert m["overall"]["sample_size"] == 2047
            assert m["sufficient_cadence_subset"]["sample_size"] == 2015
            assert [h["sample_size"] for h in m["by_horizon"]] == [512, 511, 512, 512]
        # Empirical residual bands are explicitly uncalibrated with measured out-of-time coverage
        ie = te["interval_evaluation"]
        assert ie["is_conformal_calibrated"] is False
        assert ie["total_all"] == 2047
        assert ie["covered_all"] == 1507
        assert ie["empirical_coverage_all_pct"] == pytest.approx(73.62)
