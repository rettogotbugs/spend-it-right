from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agents.campaign_auditor import CampaignAuditorAgent
from config import Settings, settings
from main import app
from ml.creator_audit import MIN_PEER_GROUP_SIZE, evaluate_auditor_real_cohort
from ml.portfolio_backtest import build_as_of_creator_features
from optimizer.allocator import OptimizationConstraints, allocate_budget
from optimizer.scoring import score_creator_candidate
from schemas import CampaignPlanRequest, CampaignRevisionRequest, ParsedBrief
from services.brief_parser import BriefParser
from services.orchestrator import CampaignOrchestrator

client = TestClient(app)


def _cand(
    creator_id: str,
    cat: str = "Education",
    prior_posts: int = 8,
    like_ratio: float | None = 0.035,
    comm_ratio: float | None = 0.0018,
    cv: float | None = 0.45,
    prev5_med: float = 800_000.0,
    prev_all_med: float = 780_000.0,
    prev5_mean: float = 820_000.0,
    cat_share: float = 0.90,
    avail_cats: str | None = None,
    prior_snaps: int | None = None,
) -> dict[str, object]:
    return {
        "creator_id": creator_id,
        "primary_category": cat,
        "available_categories": avail_cats or cat,
        "prior_post_count": prior_posts,
        "prior_snapshot_count": prior_snaps if prior_snaps is not None else max(prior_posts, prior_posts * 2),
        "has_prior_history": 1 if prior_posts > 0 else 0,
        "prev_5_median_views": prev5_med,
        "prev_5_mean_views": prev5_mean,
        "prev_all_median_views": prev_all_med,
        "prev_5_std_views": (prev5_mean * cv) if cv is not None else None,
        "prev_5_cv_views": cv,
        "prev_5_median_likes": (prev5_med * like_ratio) if like_ratio is not None else None,
        "prev_5_median_comments": (prev5_med * comm_ratio) if comm_ratio is not None else None,
        "hist_like_to_view_ratio": like_ratio,
        "hist_comment_to_view_ratio": comm_ratio,
        "days_since_last_prior_post": 6.0,
        "prior_posts_30d": min(prior_posts, 3),
        "prior_posts_90d": min(prior_posts, 6),
        "prev_mean_title_len": 46.0,
        "prev_mean_tag_count": 7.0,
        "prev_has_description_rate": 1.0,
        "hist_primary_category_id": 27 if cat == "Education" else 20,
        "hist_primary_category_share": cat_share,
        "hist_unique_categories_count": len((avail_cats or cat).split("|")),
        "hist_mean_pub_hour_utc": 12.0,
        "hist_std_pub_hour_utc": 1.5,
        "hist_mode_pub_dayofweek_utc": 2.0,
        "hist_mean_posting_interval_days": 8.0,
    }


def _brief(
    target_categories: list[str] | None = None,
    excluded_topics: list[str] | None = None,
    excluded_ids: list[str] | None = None,
    required_ids: list[str] | None = None,
    brand_constraints: list[str] | None = None,
) -> ParsedBrief:
    return ParsedBrief(
        raw_brief="Indian campaign ₹6 lakh budget.",
        objective="Awareness campaign",
        target_categories=target_categories or [],
        excluded_topics=excluded_topics or [],
        brand_constraints=brand_constraints or [],
        budget_inr=600_000.0,
        excluded_creator_ids=excluded_ids or [],
        required_creator_ids=required_ids or [],
    )


def test_auditor_point_in_time_excludes_future_snapshots_and_spikes() -> None:
    # Future post after cutoff has huge synthetic engagement & view spike; pre-cutoff history is clean
    rows = []
    for i in range(4):
        rows.append(
            {
                "video_id": f"V_PRE_{i}",
                "creator_id": "CR-101",
                "published_at": f"2023-05-0{i+1}T10:00:00Z",
                "observed_at": f"2023-05-0{i+3}T00:00:00Z",
                "category_id": 27,
                "view_count": 500_000.0 + i * 20_000.0,
                "likes": 20_000.0,
                "comment_count": 900.0,
                "title_len": 45.0,
                "tag_count": 8.0,
                "has_description": 1.0,
            }
        )
    # Post observed AFTER cutoff with anomalous 0.45 like ratio and 50M view spike
    rows.append(
        {
            "video_id": "V_FUTURE",
            "creator_id": "CR-101",
            "published_at": "2023-07-10T10:00:00Z",
            "observed_at": "2023-07-12T00:00:00Z",
            "category_id": 27,
            "view_count": 50_000_000.0,
            "likes": 22_500_000.0,
            "comment_count": 100.0,
            "title_len": 45.0,
            "tag_count": 8.0,
            "has_description": 1.0,
        }
    )
    df = pd.DataFrame(rows)
    cutoff = pd.Timestamp("2023-06-01T00:00:00Z")
    cands = build_as_of_creator_features(
        df, as_of_ts=cutoff, lookback_days=180, min_prior_posts=2, category_names={27: "Education"}
    )
    rep = CampaignAuditorAgent().analyze(_brief(["Education"]), cands)
    f = rep.findings[0]
    assert f["prior_post_count"] == 4
    assert f["trust_classification"] == "no_significant_anomaly"
    assert f["eligibility_status"] == "eligible"


def test_auditor_peer_group_minimum_sample_and_determinism() -> None:
    # 16 Education peers (above MIN_PEER_GROUP_SIZE=15) vs 2 Category 29 peers (below minimum -> global fallback)
    cands = [
        _cand(f"CR-E{i}", cat="Education", like_ratio=0.03 + 0.001 * (i % 4), comm_ratio=0.0015)
        for i in range(MIN_PEER_GROUP_SIZE + 1)
    ]
    cands.extend(
        [
            _cand("CR-S1", cat="Category 29", like_ratio=0.032, comm_ratio=0.0015),
            _cand("CR-S2", cat="Category 29", like_ratio=0.034, comm_ratio=0.0016),
        ]
    )
    agent = CampaignAuditorAgent()
    b = _brief()
    r1 = agent.analyze(b, cands)
    r2 = agent.analyze(b, list(reversed(cands)))
    by1 = {f["creator_id"]: f for f in r1.findings}
    by2 = {f["creator_id"]: f for f in r2.findings}

    assert "category_peer (Education" in by1["CR-E0"]["peer_reference_scope"]
    assert "global_cohort_fallback" in by1["CR-S1"]["peer_reference_scope"]
    # Order invariance
    assert by1["CR-E0"] == by2["CR-E0"]
    assert by1["CR-S1"] == by2["CR-S1"]


def test_auditor_synthetic_anomaly_robustness_and_non_accusatory_language() -> None:
    # Synthetic baseline peer pool + controlled synthetic anomaly injections
    cands = [_cand(f"CR-B{i}", cat="Education", like_ratio=0.032 + 0.001 * (i % 5)) for i in range(18)]
    cands.append(_cand("CR-LIKE-SPIKE", like_ratio=0.28, comm_ratio=0.0018))
    cands.append(_cand("CR-COMM-SPIKE", like_ratio=0.032, comm_ratio=0.035))
    cands.append(_cand("CR-DECOUPLE", like_ratio=0.002, comm_ratio=0.015))
    cands.append(_cand("CR-VIEW-SURGE", prior_posts=8, prev5_med=3_200_000.0, prev_all_med=800_000.0, prev5_mean=3_300_000.0))
    cands.append(_cand("CR-EXTREME-CV", cv=1.85))
    cands.append(_cand("CR-INCONSISTENT", prior_posts=6, prior_snaps=2))

    rep = CampaignAuditorAgent().analyze(_brief(["Education"]), cands)
    by_id = {f["creator_id"]: f for f in rep.findings}

    for cid, expected_flag in (
        ("CR-LIKE-SPIKE", "statistical_like_ratio_outlier"),
        ("CR-COMM-SPIKE", "statistical_comment_ratio_outlier"),
        ("CR-DECOUPLE", "engagement_ratio_decoupling"),
        ("CR-VIEW-SURGE", "abrupt_creator_view_shift"),
        ("CR-EXTREME-CV", "extreme_historical_view_variability"),
        ("CR-INCONSISTENT", "observation_inconsistency"),
    ):
        f = by_id[cid]
        assert f["trust_classification"] == "review_recommended"
        assert f["eligibility_status"] == "review_required"
        assert expected_flag in f["flags"]
        assert len(f["anomaly_signals"]) >= 1
        sig = f["anomaly_signals"][0]
        assert {"signal_name", "observed_value", "reference_value", "reference_scope", "severity", "explanation", "confidence_strength", "impact"} <= set(sig.keys())
        joined_notes = " ".join(f["audit_notes"]).lower()
        assert "fraud" not in joined_notes
        assert "dishonest" not in joined_notes


def test_auditor_missing_sparse_and_metadata_suitability_classifications() -> None:
    cands = [
        _cand("CR-STRONG", cat="Education", prior_posts=8, cat_share=0.90),
        _cand("CR-SEC", cat="Lifestyle", prior_posts=6, avail_cats="Lifestyle|Education", cat_share=0.70),
        _cand("CR-CONFLICT-CAT", cat="Gaming", prior_posts=8, cat_share=0.95),
        _cand("CR-SPARSE-1P", cat="Education", prior_posts=1, cv=None, like_ratio=None, comm_ratio=None),
        _cand("CR-COLD-0P", cat="Education", prior_posts=0, cv=None, like_ratio=None, comm_ratio=None),
        _cand("CR-AMBIG", cat="Category 29", prior_posts=5, avail_cats="Category 29"),
    ]
    # Test explicit brief with Education target + Gaming avoided + CR-CONFLICT-CAT vs CR-STRONG
    parser = BriefParser()
    parsed = parser.parse("Promote coding course in India for college students. Avoid gaming. ₹10 lakh budget.")
    assert "Education" not in parsed.excluded_topics
    assert "Gaming" in parsed.excluded_topics
    assert "Gaming" not in parsed.target_categories
    assert parsed.target_audience == "college students"

    rep = CampaignAuditorAgent().analyze(parsed, cands)
    by_id = {f["creator_id"]: f for f in rep.findings}

    # Check content suitability classifications without false certainty
    assert by_id["CR-STRONG"]["suitability_classification"] == "strong_fit"
    assert by_id["CR-STRONG"]["used_trained_ml_classifier"] is False
    assert any("title and tag strings are omitted" in m.lower() for m in by_id["CR-STRONG"]["missing_metadata"])

    assert by_id["CR-SPARSE-1P"]["trust_classification"] == "insufficient_evidence"
    assert by_id["CR-SPARSE-1P"]["eligibility_status"] == "insufficient_evidence"
    assert by_id["CR-COLD-0P"]["eligibility_status"] == "ineligible"
    assert by_id["CR-CONFLICT-CAT"]["suitability_classification"] == "conflict_with_explicit_constraints"
    assert by_id["CR-CONFLICT-CAT"]["eligibility_status"] == "ineligible"

    # Open brief should classify Category 29 (ambiguous) as insufficient_information, and CR-SEC as potential_fit
    open_rep = CampaignAuditorAgent().analyze(_brief(target_categories=[]), cands)
    open_by_id = {f["creator_id"]: f for f in open_rep.findings}
    assert open_by_id["CR-AMBIG"]["suitability_classification"] == "insufficient_information"
    assert open_by_id["CR-SEC"]["suitability_classification"] == "potential_fit"


def test_auditor_influences_allocation_and_survives_trend_and_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Scoring level counterfactual: anomaly warning reduces adjusted_value -> shifts pick even with equal CatBoost/fee
    clean = score_creator_candidate(
        "CR-101", "Education", 600_000.0, 1_000_000.0, 1_600_000.0, 900_000.0, 400_000.0,
        campaign_fit_score=1.0, trend_score=0.60, reliability_score=0.90, evidence_count=8, eligibility_status="eligible"
    )
    flagged = score_creator_candidate(
        "CR-202", "Education", 600_000.0, 1_000_000.0, 1_600_000.0, 900_000.0, 400_000.0,
        campaign_fit_score=1.0, trend_score=0.85, reliability_score=0.76, evidence_count=8, eligibility_status="review_required"
    )
    assert clean.adjusted_value > flagged.adjusted_value
    alloc = allocate_budget([flagged, clean], 450_000.0, OptimizationConstraints(max_spend_share_per_creator=1.0))
    assert [s.creator_id for s in alloc.selected] == ["CR-101"]

    if not (settings.model_artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("CatBoost artifacts required for full orchestrator exclusion survival test.")

    proc_dir = tmp_path / "data" / "processed"
    proc_dir.mkdir(parents=True)
    (proc_dir / "post_training_data.csv").write_text("video_id\n", encoding="utf-8")
    # Make Gaming strongly rising in Trend Scout, Education flat
    start = pd.Timestamp("2023-01-03T00:00:00Z")
    topic_rows = []
    for i in range(16):
        w = (start + pd.Timedelta(days=7 * i)).isoformat()
        topic_rows.append({"week_start_utc": w, "category_id": 27, "category_name": "Education", "unique_videos": 10, "unique_creators": 8, "snapshot_count": 20, "median_views": 400_000.0, "mean_views": 420_000.0, "total_views": 4_000_000.0, "total_likes": 120_000.0, "total_comments": 5_000.0})
        topic_rows.append({"week_start_utc": w, "category_id": 20, "category_name": "Gaming", "unique_videos": 12, "unique_creators": 9, "snapshot_count": 24, "median_views": 300_000.0 if i < 12 else 1_200_000.0, "mean_views": 1_300_000.0, "total_views": 12_000_000.0, "total_likes": 400_000.0, "total_comments": 20_000.0})
    pd.DataFrame(topic_rows).to_csv(proc_dir / "weekly_topic_data.csv", index=False)

    isolated = Settings(data_dir=tmp_path / "data", model_artifacts_dir=settings.model_artifacts_dir, reports_dir=settings.reports_dir)
    orch = CampaignOrchestrator(isolated)
    cutoff = pd.Timestamp("2023-05-30T00:00:00Z")
    cands = [
        _cand("CR-101", cat="Education", like_ratio=0.035),
        _cand("CR-202", cat="Gaming", like_ratio=0.035),
    ]
    monkeypatch.setattr(orch, "_get_active_features_cached", lambda **_: (cands, cutoff))

    # Manager explicitly avoids gaming -> Campaign Auditor marks CR-202 conflict/ineligible despite Gaming rising trend
    plan = orch.plan_campaign(CampaignPlanRequest(brief="General launch. Avoid gaming. Budget ₹60,000.", budget_inr=60_000.0, max_spend_share_per_creator=1.0))
    assert [c.creator_id for c in plan.selected_creators] == ["CR-101"]
    assert plan.rejected_creators[0].creator_id == "CR-202"
    assert plan.rejected_creators[0].auditor_summary is not None
    assert plan.total_allocated_inr <= 60_000.0

    # Revise budget upward -> excluded topic constraint (Gaming) MUST persist across revision
    rev = orch.revise_campaign(
        CampaignRevisionRequest(
            original_brief="General launch. Avoid gaming. Budget ₹60,000.",
            revision_instruction="Increase budget to ₹2,00,000.",
            current_budget_inr=60_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in rev.revised_plan.selected_creators] == ["CR-101"]
    assert rev.revised_plan.total_allocated_inr <= 200_000.0


def test_auditor_real_cohort_evaluation_no_fabricated_ground_truth() -> None:
    proc = settings.data_dir / "processed"
    if not (proc / "creator_history_snapshots.csv.gz").exists():
        pytest.skip("Processed cohort snapshots required.")
    res = evaluate_auditor_real_cohort(proc)
    assert res["available"] is True
    assert res["ground_truth_labels_available"] is False
    assert res["used_trained_ml_classifier"] is False
    assert res["cohort_evaluated_count"] > 1_500
    assert 0.0 <= res["review_recommended_rate_pct"] <= 20.0

    if (settings.reports_dir / "evaluation.json").exists():
        resp = client.get("/api/model/report")
        assert resp.status_code == 200
        ae = resp.json()["auditor_evaluation"]
        assert ae["available"] is True
        assert ae["ground_truth_labels_available"] is False
        assert ae["used_trained_ml_classifier"] is False
