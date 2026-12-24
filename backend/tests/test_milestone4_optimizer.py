from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agents.campaign_auditor import CampaignAuditorAgent
from agents.trend_scout import TrendScoutAgent
from config import settings
from main import app
from ml.portfolio_backtest import (
    build_as_of_creator_features,
    check_historical_subscriber_availability,
    run_rolling_portfolio_backtest,
)
from optimizer.allocator import OptimizationConstraints, allocate_budget
from optimizer.pricing import load_pricing_config, simulate_creator_price_inr
from optimizer.scoring import ScoringConfig, score_creator_candidate
from schemas import ParsedBrief
from services.brief_parser import BriefParser

client = TestClient(app)


def test_inr_pricing_determinism_bounds_missing_history_and_labels() -> None:
    cfg = load_pricing_config()
    p1 = simulate_creator_price_inr("CR-010", 500_000.0, 600_000.0, 8, config=cfg)
    p2 = simulate_creator_price_inr("CR-010", 500_000.0, 600_000.0, 8, config=cfg)
    assert p1 == p2
    assert p1.currency == "INR"
    assert p1.is_simulated is True
    assert "SIMULATED" in p1.pricing_assumptions[0]

    p_min = simulate_creator_price_inr("CR-011", 5_000.0, 5_000.0, 2, config=cfg)
    assert p_min.estimated_fee_inr == cfg["min_fee_inr"]

    p_max = simulate_creator_price_inr("CR-012", 50_000_000.0, 50_000_000.0, 20, config=cfg)
    assert p_max.estimated_fee_inr == cfg["max_fee_inr"]

    p_missing = simulate_creator_price_inr("CR-013", None, None, 0, config=cfg)
    assert p_missing.estimated_fee_inr >= cfg["min_fee_inr"]
    assert "missing historical performance" in p_missing.price_calculation_explanation


def test_scoring_bounded_multipliers_and_eligibility_impact() -> None:
    cfg = ScoringConfig()
    s_elig = score_creator_candidate(
        "CR-001", "Education", 400_000, 600_000, 900_000, 550_000, 100_000.0,
        campaign_fit_score=1.5,  # clamped to 1.0
        trend_score=-0.4,       # clamped to 0.0
        reliability_score=0.8,
        evidence_count=5,
        eligibility_status="eligible",
        risk_tolerance="conservative",
        config=cfg,
    )
    assert s_elig.campaign_fit_score == 1.0
    assert s_elig.trend_score == 0.0
    assert s_elig.risk_adjusted_views == pytest.approx(600_000 - 0.55 * 200_000)

    s_inelig = score_creator_candidate(
        "CR-002", "Gaming", 400_000, 600_000, 900_000, 550_000, 100_000.0,
        campaign_fit_score=0.0,
        trend_score=0.5,
        reliability_score=0.8,
        evidence_count=5,
        eligibility_status="ineligible",
        config=cfg,
    )
    assert s_inelig.adjusted_value == 0.0


def test_auditor_distinguishes_incompatibility_anomalies_and_insufficient_evidence() -> None:
    brief = ParsedBrief(
        raw_brief="Educational app ₹10 lakh",
        objective="Promote educational app",
        target_categories=["Education"],
        budget_inr=1_000_000.0,
        excluded_creator_ids=["CR-005"],
    )
    candidates = [
        {"creator_id": "CR-001", "primary_category": "Education", "prior_post_count": 6, "hist_like_to_view_ratio": 0.04, "hist_comment_to_view_ratio": 0.002, "prev_5_cv_views": 0.3},
        {"creator_id": "CR-002", "primary_category": "Education", "prior_post_count": 6, "hist_like_to_view_ratio": 0.35, "hist_comment_to_view_ratio": 0.002, "prev_5_cv_views": 0.3},
        {"creator_id": "CR-003", "primary_category": "Education", "prior_post_count": 1, "hist_like_to_view_ratio": 0.04, "hist_comment_to_view_ratio": 0.002, "prev_5_cv_views": None},
        {"creator_id": "CR-004", "primary_category": "Gaming", "prior_post_count": 8, "hist_like_to_view_ratio": 0.04, "hist_comment_to_view_ratio": 0.002, "prev_5_cv_views": 0.3},
        {"creator_id": "CR-005", "primary_category": "Education", "prior_post_count": 8, "hist_like_to_view_ratio": 0.04, "hist_comment_to_view_ratio": 0.002, "prev_5_cv_views": 0.3},
    ]
    report = CampaignAuditorAgent().analyze(brief, candidates)
    by_id = {f["creator_id"]: f for f in report.findings}
    assert by_id["CR-001"]["eligibility_status"] == "eligible"
    assert by_id["CR-002"]["eligibility_status"] == "review_required"
    assert "does not prove manipulation" in " ".join(by_id["CR-002"]["audit_notes"])
    assert by_id["CR-003"]["eligibility_status"] == "insufficient_evidence"
    assert by_id["CR-004"]["eligibility_status"] == "ineligible"
    assert by_id["CR-005"]["eligibility_status"] == "ineligible"


def test_allocator_no_duplicates_and_reproducible() -> None:
    pool = [
        score_creator_candidate("CR-001", "Education", 300_000, 500_000, 700_000, 450_000, 200_000.0, 1.0, 0.8, 0.9, 6),
        score_creator_candidate("CR-001", "Education", 300_000, 500_000, 700_000, 450_000, 200_000.0, 1.0, 0.8, 0.9, 6),
        score_creator_candidate("CR-002", "Education", 250_000, 400_000, 600_000, 380_000, 150_000.0, 1.0, 0.8, 0.9, 6),
        score_creator_candidate("CR-003", "Science & Technology", 450_000, 700_000, 950_000, 650_000, 260_000.0, 0.9, 0.7, 0.85, 5),
    ]
    constraints = OptimizationConstraints(max_spend_share_per_creator=0.60)
    r1 = allocate_budget(pool, budget_inr=600_000.0, constraints=constraints)
    r2 = allocate_budget(pool, budget_inr=600_000.0, constraints=constraints)
    assert [c.creator_id for c in r1.selected] == [c.creator_id for c in r2.selected]
    assert len({c.creator_id for c in r1.selected}) == len(r1.selected)
    assert r1.total_allocated_inr <= 600_000.0
    assert r1.total_allocated_inr + r1.unallocated_inr == pytest.approx(600_000.0)


def test_trend_scout_respects_as_of_cutoff(tmp_path: Path) -> None:
    weekly_csv = tmp_path / "weekly_topic_data.csv"
    pd.DataFrame(
        [
            {"week_start_utc": "2023-05-01T00:00:00Z", "category_id": 27, "category_name": "Education", "unique_videos": 10, "unique_creators": 8, "snapshot_count": 20, "median_views": 100_000, "mean_views": 120_000, "total_views": 2_000_000, "total_likes": 80_000, "total_comments": 4_000},
            {"week_start_utc": "2023-06-01T00:00:00Z", "category_id": 27, "category_name": "Education", "unique_videos": 12, "unique_creators": 9, "snapshot_count": 25, "median_views": 150_000, "mean_views": 160_000, "total_views": 3_000_000, "total_likes": 120_000, "total_comments": 6_000},
            # Future week that MUST NOT leak when as_of_utc = 2023-06-15
            {"week_start_utc": "2023-09-01T00:00:00Z", "category_id": 27, "category_name": "Education", "unique_videos": 99, "unique_creators": 50, "snapshot_count": 200, "median_views": 9_000_000, "mean_views": 9_000_000, "total_views": 90_000_000, "total_likes": 1_000_000, "total_comments": 50_000},
        ]
    ).to_csv(weekly_csv, index=False)

    brief = ParsedBrief(raw_brief="Test ₹6 lakh", objective="Test", target_categories=["Education"], budget_inr=600_000.0)
    rep = TrendScoutAgent(weekly_csv).analyze(brief, as_of_utc="2023-06-15T00:00:00Z")
    edu = rep.findings[0]
    assert edu["evidence_count"] == 2
    assert edu["recent_4w_median_views"] < 1_000_000


def test_subscriber_availability_and_as_of_backtest_leakage_prevention() -> None:
    post_csv = settings.data_dir / "processed" / "post_training_data.csv"
    if not post_csv.exists():
        pytest.skip("Processed dataset not available.")

    post_df = pd.read_csv(post_csv)
    cat_df = pd.read_csv(settings.data_dir / "processed" / "creator_catalog.csv")
    sub_status = check_historical_subscriber_availability(post_df, cat_df)
    assert sub_status["subscriber_baseline_available"] is False
    assert sub_status["proxy_strategy_name"] == "Top Historical Reach (Proxy)"

    cutoff = pd.Timestamp("2023-08-01T00:00:00Z")
    cands = build_as_of_creator_features(post_df, cutoff, lookback_days=180, min_prior_posts=3)
    assert len(cands) > 50
    # Verify none of the candidate prior counts include future posts
    obs_ts = pd.to_datetime(post_df["target_observed_at"], utc=True)
    causal_counts = post_df.loc[obs_ts <= cutoff].groupby("creator_id").size().to_dict()
    for c in cands[:20]:
        assert c["prior_post_count"] == causal_counts[c["creator_id"]]


def test_live_api_10l_6l_revision_creators_report_and_backtest() -> None:
    if not (settings.model_artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("Trained models not available.")

    # 1. Health & Creators
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["model_ready"] is True

    c_resp = client.get("/api/creators?limit=15")
    assert c_resp.status_code == 200
    c_data = c_resp.json()
    assert c_data["available"] is True
    assert len(c_data["creators"]) == 15
    assert all(cr["currency"] == "INR" and cr["is_simulated"] is True for cr in c_data["creators"])

    # 2. 10 lakh campaign plan
    p10 = client.post(
        "/api/campaign/plan",
        json={
            "brief": "Launch an Indian developer & edtech AI assistant with a ₹10,00,000 budget focusing on Education and Science & Technology.",
        },
    )
    assert p10.status_code == 200
    d10 = p10.json()
    assert d10["budget_inr"] == 1_000_000.0
    assert d10["total_allocated_inr"] <= d10["budget_inr"]
    assert d10["total_allocated_inr"] + d10["unallocated_inr"] == pytest.approx(d10["budget_inr"])
    assert d10["total_creators_selected"] >= 1
    assert len({c["creator_id"] for c in d10["selected_creators"]}) == len(d10["selected_creators"])
    assert all(c["is_simulated"] is True and c["currency"] == "INR" for c in d10["selected_creators"])

    # 3. 6 lakh campaign plan
    p6 = client.post(
        "/api/campaign/plan",
        json={
            "brief": "Launch an Indian developer & edtech AI assistant with ₹6 lakh budget focusing on Education and Science & Technology.",
        },
    )
    assert p6.status_code == 200
    d6 = p6.json()
    assert d6["budget_inr"] == 600_000.0
    assert d6["total_allocated_inr"] <= 600_000.0

    # 4. Plan revision: exclude top selected creator & reduce budget & ask why selected
    first_cid = d10["selected_creators"][0]["creator_id"]
    second_cid = d10["selected_creators"][1]["creator_id"]
    rev = client.post(
        "/api/campaign/revise",
        json={
            "original_brief": "Launch an Indian developer & edtech AI assistant with ₹10,00,000 budget.",
            "revision_instruction": f"Reduce the campaign budget to ₹6 lakh, exclude {first_cid}, be more conservative, and why did you select {second_cid}?",
            "current_budget_inr": 1_000_000.0,
            "current_excluded_creator_ids": [],
            "current_required_creator_ids": [],
            "current_target_categories": ["Education", "Science & Technology"],
        },
    )
    assert rev.status_code == 200
    rdata = rev.json()
    assert rdata["diff"]["previous_budget_inr"] == 1_000_000.0
    assert rdata["diff"]["new_budget_inr"] == 600_000.0
    assert first_cid in rdata["diff"]["removed_creators"] or first_cid not in rdata["diff"]["new_selected_creator_ids"]
    assert rdata["revised_plan"]["total_allocated_inr"] <= 600_000.0
    assert rdata["revised_plan"]["parsed_brief"]["risk_tolerance"] == "conservative"
    assert rdata["diff"]["question_answer"] is not None

    # 5. Infeasible tiny budget -> 422 INFEASIBLE_BUDGET
    tiny = client.post(
        "/api/campaign/plan",
        json={
            "brief": "Small campaign test for Indian Education creators.",
            "budget_inr": 5000.0,
        },
    )
    assert tiny.status_code == 422
    assert tiny.json()["detail"]["code"] == "INFEASIBLE_BUDGET"

    # 6. Model report includes portfolio backtest
    rep = client.get("/api/model/report")
    assert rep.status_code == 200
    rep_data = rep.json()
    assert rep_data["available"] is True
    assert len(rep_data["portfolio_backtest"]) >= 1

    # 7. Backtest endpoint (single cutoff check via direct function for speed + endpoint schema check)
    bt = run_rolling_portfolio_backtest(
        budget_inr=600_000.0,
        eval_window_days=45,
        cutoff_dates_utc=("2023-09-01T00:00:00Z", "2023-12-01T00:00:00Z"),
    )
    assert bt["num_cutoffs"] == 2
    assert bt["subscriber_baseline_status"]["subscriber_baseline_available"] is False
    assert 0.0 <= bt["aggregate_summary"]["optimized"]["portfolio_observation_coverage"] <= 1.0


def test_brief_parser_question_detection() -> None:
    parser = BriefParser()
    _, q_sel = parser.parse_revision(
        "Brief ₹10 lakh", "Why did you select CR-021?", 1_000_000.0, [], []
    )
    _, q_rej = parser.parse_revision(
        "Brief ₹10 lakh", "Why did you reject CR-009?", 1_000_000.0, [], []
    )
    assert q_sel == ("CR-021", "select")
    assert q_rej == ("CR-009", "reject")


def test_rejected_creator_lookup_beyond_rank_30_in_plan_and_revise() -> None:
    if not (settings.model_artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("Trained models not available.")

    from main import orchestrator
    from schemas import CampaignPlanRequest

    brief = (
        "We're launching an affordable sunscreen for college students in India. "
        "Our budget is ₹10 lakh. Prioritize educational creators."
    )
    plan_resp = orchestrator.plan_campaign(CampaignPlanRequest(brief=brief, budget_inr=1_000_000.0))
    # Public API payload preserves top-30 truncation
    assert len(plan_resp.rejected_creators) == 30
    top30_ids = {r.creator_id for r in plan_resp.rejected_creators}
    full_map = orchestrator._rejected_lookup_by_campaign[plan_resp.campaign_id]
    assert len(full_map) > 30

    deep_ids = [cid for cid in full_map if cid not in top30_ids]
    assert len(deep_ids) > 10
    deep_cid = deep_ids[-1]
    deep_rec = full_map[deep_cid]

    # 1. Initial plan lookup resolves rejected creator beyond rank 30
    direct_expl = orchestrator.explain_creator_for_campaign(plan_resp, deep_cid)
    assert deep_cid in direct_expl
    assert "was rejected" in direct_expl
    assert deep_rec.rejection_reason in direct_expl
    assert "not in the active candidate pool" not in direct_expl

    # 2. Initial brief containing question resolves via full lookup without schema bloat
    init_q_resp = client.post(
        "/api/campaign/plan",
        json={"brief": f"{brief} Why did you reject {deep_cid}?", "budget_inr": 1_000_000.0},
    )
    assert init_q_resp.status_code == 200
    init_q_data = init_q_resp.json()
    assert len(init_q_data["rejected_creators"]) == 30
    assert any(
        deep_cid in note and "was rejected" in note and deep_rec.rejection_reason in note
        for note in init_q_data["parsed_brief"]["notes"]
    )

    # 3. Campaign revision question resolves deep rejected creator beyond rank 30
    rev = client.post(
        "/api/campaign/revise",
        json={
            "original_brief": brief,
            "revision_instruction": f"Why did you reject {deep_cid}?",
            "current_budget_inr": 1_000_000.0,
            "current_excluded_creator_ids": [],
            "current_required_creator_ids": [],
            "current_target_categories": ["Education"],
        },
    )
    assert rev.status_code == 200
    rev_data = rev.json()
    assert len(rev_data["revised_plan"]["rejected_creators"]) == 30
    qa = rev_data["diff"]["question_answer"]
    assert qa is not None
    assert deep_cid in qa
    assert "was rejected" in qa
    assert deep_rec.rejection_reason in qa
    assert "not in the active candidate pool" not in qa


def test_catalog_and_campaign_plan_share_consistent_integrated_fees_and_package_context() -> None:
    if not (settings.model_artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("Trained models not available.")

    # Clear catalog cache to measure fresh aligned output
    from main import orchestrator

    orchestrator.clear_creators_cache()
    creators_resp = client.get("/api/creators?limit=150").json()
    catalog_by_id = {c["creator_id"]: c for c in creators_resp["creators"]}

    plan_integrated = client.post(
        "/api/campaign/plan",
        json={
            "brief": "Sunscreen college launch in India with ₹10 lakh budget prioritizing Education.",
            "budget_inr": 1_000_000.0,
            "package_type": "integrated",
        },
    ).json()

    overlap = [c for c in plan_integrated["selected_creators"] if c["creator_id"] in catalog_by_id]
    assert len(overlap) >= 1
    for sc in overlap:
        cat = catalog_by_id[sc["creator_id"]]
        assert cat["estimated_fee_inr"] == pytest.approx(sc["estimated_fee_inr"])
        assert cat["currency"] == "INR"
        assert cat["is_simulated"] is True

    # Intentional campaign package context difference (dedicated = 1.35x integrated)
    plan_dedicated = client.post(
        "/api/campaign/plan",
        json={
            "brief": "Sunscreen college launch in India with ₹10 lakh budget prioritizing Education.",
            "budget_inr": 1_000_000.0,
            "package_type": "dedicated",
        },
    ).json()
    ded_overlap = [c for c in plan_dedicated["selected_creators"] if c["creator_id"] in catalog_by_id]
    assert len(ded_overlap) >= 1
    for sc in ded_overlap:
        cat = catalog_by_id[sc["creator_id"]]
        assert sc["estimated_fee_inr"] >= cat["estimated_fee_inr"]


def test_as_of_serving_features_preserve_missing_title_tag_history_as_nan() -> None:
    import numpy as np

    synth = pd.DataFrame(
        [
            {
                "video_id": "v1",
                "creator_id": "CR-NEW1",
                "published_at": "2023-06-01T10:00:00+00:00",
                "target_observed_at": "2023-06-07T00:00:00+00:00",
                "target_views_7d": 500_000,
                "category_id": 27,
                "category_name": "Education",
                "prior_snapshot_count": 0,
                "hist_like_to_view_ratio": np.nan,
                "hist_comment_to_view_ratio": np.nan,
                "prev_5_median_likes": np.nan,
                "prev_5_median_comments": np.nan,
                "prev_mean_title_len": np.nan,
                "prev_mean_tag_count": np.nan,
                "prev_has_description_rate": np.nan,
            },
            {
                "video_id": "v2",
                "creator_id": "CR-NEW1",
                "published_at": "2023-07-01T10:00:00+00:00",
                "target_observed_at": "2023-07-07T00:00:00+00:00",
                "target_views_7d": 650_000,
                "category_id": 27,
                "category_name": "Education",
                "prior_snapshot_count": 1,
                "hist_like_to_view_ratio": np.nan,
                "hist_comment_to_view_ratio": np.nan,
                "prev_5_median_likes": np.nan,
                "prev_5_median_comments": np.nan,
                "prev_mean_title_len": np.nan,
                "prev_mean_tag_count": np.nan,
                "prev_has_description_rate": np.nan,
            },
        ]
    )
    rows = build_as_of_creator_features(
        synth, as_of_ts=pd.Timestamp("2023-08-01T00:00:00Z"), lookback_days=180, min_prior_posts=2
    )
    assert len(rows) == 1
    assert pd.isna(rows[0]["prev_mean_title_len"])
    assert pd.isna(rows[0]["prev_mean_tag_count"])
    assert pd.isna(rows[0]["prev_has_description_rate"])
