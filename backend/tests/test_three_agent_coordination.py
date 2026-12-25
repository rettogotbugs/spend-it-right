from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from config import Settings, settings
from main import app
from schemas import CampaignPlanRequest, CampaignRevisionRequest
from services.orchestrator import CampaignOrchestrator

client = TestClient(app)


def _write_weekly_series(
    proc_dir: Path,
    series_spec: list[tuple[str, int, list[float]]],
) -> None:
    start = pd.Timestamp("2023-01-03T00:00:00Z")
    rows: list[dict[str, object]] = []
    for cat_name, cat_id, views_list in series_spec:
        for idx, mv in enumerate(views_list):
            if pd.isna(mv):
                continue
            rows.append(
                {
                    "week_start_utc": (start + pd.Timedelta(days=7 * idx)).isoformat(),
                    "category_id": cat_id,
                    "category_name": cat_name,
                    "unique_videos": 10,
                    "unique_creators": 8,
                    "snapshot_count": 20,
                    "median_views": float(mv),
                    "mean_views": float(mv) * 1.1,
                    "total_views": float(mv) * 10,
                    "total_likes": float(mv) * 0.035,
                    "total_comments": float(mv) * 0.0018,
                }
            )
    pd.DataFrame(rows).to_csv(proc_dir / "weekly_topic_data.csv", index=False)


def _candidate(
    creator_id: str,
    cat: str = "Education",
    cat_id: int = 27,
    prior_posts: int = 8,
    views: float = 1_400_000.0,
    like_ratio: float | None = 0.035,
    comm_ratio: float | None = 0.0018,
    cv: float | None = 0.35,
    cat_share: float = 0.90,
    avail_cats: str | None = None,
) -> dict[str, object]:
    return {
        "creator_id": creator_id,
        "primary_category": cat,
        "available_categories": avail_cats or cat,
        "prior_post_count": prior_posts,
        "prior_snapshot_count": max(prior_posts, prior_posts * 2),
        "has_prior_history": 1 if prior_posts > 0 else 0,
        "prev_5_median_views": views,
        "prev_5_mean_views": views * 1.02,
        "prev_all_median_views": views * 0.98,
        "prev_5_std_views": (views * cv) if cv is not None else None,
        "prev_5_cv_views": cv,
        "prev_5_median_likes": (views * like_ratio) if like_ratio is not None else None,
        "prev_5_median_comments": (views * comm_ratio) if comm_ratio is not None else None,
        "hist_like_to_view_ratio": like_ratio,
        "hist_comment_to_view_ratio": comm_ratio,
        "days_since_last_prior_post": 6.0,
        "prior_posts_30d": min(prior_posts, 3),
        "prior_posts_90d": min(prior_posts, 6),
        "prev_mean_title_len": 48.0,
        "prev_mean_tag_count": 8.0,
        "prev_has_description_rate": 1.0,
        "hist_primary_category_id": cat_id,
        "hist_primary_category_share": cat_share,
        "hist_unique_categories_count": len((avail_cats or cat).split("|")),
        "hist_mean_pub_hour_utc": 12.0,
        "hist_std_pub_hour_utc": 1.5,
        "hist_mode_pub_dayofweek_utc": 2.0,
        "hist_mean_posting_interval_days": 8.0,
    }


def _setup_orchestrator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    series_spec: list[tuple[str, int, list[float]]] | None,
    cands: list[dict[str, object]],
) -> CampaignOrchestrator:
    if not (settings.model_artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("Trained CatBoost v2 artifacts required for end-to-end coordination tests.")

    proc_dir = tmp_path / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    (proc_dir / "post_training_data.csv").write_text("video_id\n", encoding="utf-8")
    if series_spec is not None:
        _write_weekly_series(proc_dir, series_spec)

    isolated = Settings(
        data_dir=tmp_path / "data",
        model_artifacts_dir=settings.model_artifacts_dir,
        reports_dir=settings.reports_dir,
    )
    orch = CampaignOrchestrator(isolated)
    cutoff = pd.Timestamp("2023-05-30T00:00:00Z")
    monkeypatch.setattr(orch, "_get_active_features_cached", lambda **_: (cands, cutoff))
    return orch


def test_scenario_a_rising_trend_and_suspicious_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario A: Rising trend + strong CatBoost + suspicious engagement -> review moderation & explanation."""
    rising = [300_000.0] * 12 + [550_000.0, 800_000.0, 1_100_000.0, 1_400_000.0]
    peers = [
        _candidate(f"CR-9{i:02d}", "Education", 27, views=120_000.0, like_ratio=0.032 + 0.001 * (i % 4))
        for i in range(15)
    ]
    cands = [
        _candidate("CR-101", "Education", 27, views=1_400_000.0, like_ratio=0.28),
        _candidate("CR-102", "Education", 27, views=1_800_000.0, like_ratio=0.035),
        *peers,
    ]
    orch = _setup_orchestrator(tmp_path, monkeypatch, [("Education", 27, rising)], cands)

    # Budget fits CR-102 + CR-101 -> CR-101 selected WITH review warning, clean CR-102 ranked #1 above CR-101
    plan_both = orch.plan_campaign(
        CampaignPlanRequest(
            brief="Educational app campaign in India with ₹1,65,000 budget.",
            budget_inr=165_000.0,
            max_creators=2,
            max_spend_share_per_creator=1.0,
        )
    )
    assert plan_both.selected_creators[0].creator_id == "CR-102"
    sel_by_id = {c.creator_id: c for c in plan_both.selected_creators}
    assert "CR-101" in sel_by_id
    c101 = sel_by_id["CR-101"]
    assert c101.eligibility_status == "review_required"
    assert c101.predicted_views_median > 0.0
    assert c101.coordination is not None
    assert c101.coordination.final_decision_status == "recommended_with_review"
    assert c101.coordination.disagreement_detected is True
    assert c101.coordination.disagreement_type == "trend_and_intel_vs_audit_anomaly"
    assert "rising" in c101.coordination.trend_assessment.lower()
    assert "review" in c101.coordination.decision_rationale.lower()

    # Budget fits only 1 creator -> clean peer CR-102 beats anomalous CR-101
    plan_one = orch.plan_campaign(
        CampaignPlanRequest(
            brief="Educational app campaign in India with ₹95,000 budget.",
            budget_inr=95_000.0,
            max_creators=1,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in plan_one.selected_creators] == ["CR-102"]
    rej_101 = next(r for r in plan_one.rejected_creators if r.creator_id == "CR-101")
    assert rej_101.predicted_views_median is not None
    assert rej_101.coordination is not None
    assert rej_101.coordination.disagreement_type == "trend_and_intel_vs_audit_anomaly"


def test_scenario_b_rising_trend_explicit_brand_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario B: Rising category + huge CatBoost P50 cannot override excluded_topics."""
    flat_edu = [500_000.0] * 16
    hot_gam = [300_000.0] * 12 + [700_000.0, 1_100_000.0, 1_600_000.0, 2_200_000.0]
    cands = [
        _candidate("CR-101", "Education", 27, views=900_000.0),
        _candidate("CR-202", "Gaming", 20, views=4_500_000.0),
    ]
    orch = _setup_orchestrator(
        tmp_path, monkeypatch, [("Education", 27, flat_edu), ("Gaming", 20, hot_gam)], cands
    )
    plan = orch.plan_campaign(
        CampaignPlanRequest(
            brief="Consumer brand launch in India. Avoid gaming. Budget ₹2,50,000.",
            budget_inr=250_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in plan.selected_creators] == ["CR-101"]
    rej = next(r for r in plan.rejected_creators if r.creator_id == "CR-202")
    assert rej.predicted_views_median is not None and rej.predicted_views_median > 1_000_000.0
    assert rej.coordination is not None
    assert rej.coordination.final_decision_status == "not_eligible"
    assert rej.coordination.decision_precedence_level == "A_hard_constraint"
    assert rej.coordination.disagreement_type == "trend_or_intel_vs_brand_conflict"
    assert plan.total_allocated_inr <= 250_000.0


def test_scenario_c_declining_trend_strong_creator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario C: Declining category + strong CatBoost & clean audit keeps creator eligible."""
    declining_edu = [1_500_000.0] * 12 + [800_000.0, 500_000.0, 320_000.0, 200_000.0]
    cands = [_candidate("CR-101", "Education", 27, views=2_200_000.0)]
    orch = _setup_orchestrator(tmp_path, monkeypatch, [("Education", 27, declining_edu)], cands)

    plan = orch.plan_campaign(
        CampaignPlanRequest(
            brief="Promote educational app in India with ₹2,00,000 budget.",
            budget_inr=200_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in plan.selected_creators] == ["CR-101"]
    c = plan.selected_creators[0]
    assert c.eligibility_status == "eligible"
    assert c.coordination is not None
    assert c.coordination.final_decision_status == "recommended"
    assert c.coordination.disagreement_detected is True
    assert c.coordination.disagreement_type == "declining_trend_vs_strong_creator"


def test_scenario_d_high_prediction_weak_brand_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario D: High P50 creator with weak/mixed fit vs strong-fit creator explains fit tradeoff."""
    rising = [400_000.0] * 14 + [700_000.0, 900_000.0]
    cands = [
        # Secondary Education overlap -> potential_fit (0.72) vs clean primary Education strong_fit (1.0)
        _candidate("CR-301", "Entertainment", 24, views=3_000_000.0, avail_cats="Entertainment|Education", cat_share=0.75),
        _candidate("CR-302", "Education", 27, views=2_600_000.0, cat_share=0.95),
    ]
    orch = _setup_orchestrator(
        tmp_path, monkeypatch, [("Education", 27, rising), ("Entertainment", 24, rising)], cands
    )
    # Require weaker-fit CR-301 OR test weak_fit under explicit require_creator override vs strong_fit
    plan = orch.plan_campaign(
        CampaignPlanRequest(
            brief="Promote educational tutorials in India with ₹1,50,000 budget.",
            budget_inr=150_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in plan.selected_creators] == ["CR-302"]
    assert plan.selected_creators[0].campaign_fit_score == 1.0
    rej_301 = next(r for r in plan.rejected_creators if r.creator_id == "CR-301")
    assert rej_301.coordination is not None
    assert rej_301.coordination.final_decision_status == "lower_priority"
    assert rej_301.predicted_views_median is not None


def test_scenario_e_strong_trend_low_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario E: Strong positive category trend does not fabricate reach for small creators."""
    rising_edu = [300_000.0] * 12 + [600_000.0, 900_000.0, 1_300_000.0, 1_700_000.0]
    flat_life = [500_000.0] * 16
    cands = [
        _candidate("CR-401", "Education", 27, views=20_000.0),
        _candidate("CR-402", "People & Blogs", 22, views=2_200_000.0),
    ]
    orch = _setup_orchestrator(
        tmp_path,
        monkeypatch,
        [("Education", 27, rising_edu), ("People & Blogs", 22, flat_life)],
        cands,
    )
    plan = orch.plan_campaign(
        CampaignPlanRequest(
            brief="General awareness launch in India with ₹1,10,000 budget.",
            budget_inr=110_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in plan.selected_creators] == ["CR-402"]
    rej_401 = next(r for r in plan.rejected_creators if r.creator_id == "CR-401")
    assert rej_401.coordination is not None
    assert rej_401.coordination.disagreement_type == "rising_trend_vs_low_prediction"
    assert rej_401.coordination.final_decision_status == "lower_priority"
    assert rej_401.predicted_views_median is not None


def test_scenario_f_insufficient_evidence_and_missing_trend_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario F: Insufficient evidence across agents expresses uncertainty cleanly & never fabricates."""
    # Sparse category (only 4 weeks) -> Trend Scout sets insufficient_evidence (1.00x)
    sparse_pets = [350_000.0, 420_000.0, 500_000.0, 580_000.0]
    healthy_edu = [600_000.0] * 16
    cands = [
        _candidate("CR-501", "Pets & Animals", 15, prior_posts=0, views=0.0, like_ratio=None, comm_ratio=None, cv=None),
        _candidate("CR-502", "Pets & Animals", 15, prior_posts=1, views=400_000.0, cv=None),
        _candidate("CR-503", "Education", 27, prior_posts=8, views=1_000_000.0),
    ]
    orch = _setup_orchestrator(
        tmp_path,
        monkeypatch,
        [("Pets & Animals", 15, sparse_pets), ("Education", 27, healthy_edu)],
        cands,
    )
    plan = orch.plan_campaign(
        CampaignPlanRequest(
            brief="General launch in India with ₹1,00,000 budget.",
            budget_inr=100_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in plan.selected_creators] == ["CR-503"]
    rej_by_id = {r.creator_id: r for r in plan.rejected_creators}
    assert rej_by_id["CR-501"].coordination is not None
    assert rej_by_id["CR-501"].coordination.final_decision_status == "insufficient_evidence"
    assert rej_by_id["CR-501"].predicted_views_median is None
    assert rej_by_id["CR-502"].coordination is not None
    assert rej_by_id["CR-502"].coordination.final_decision_status == "insufficient_evidence"
    assert "insufficient weekly category evidence" in rej_by_id["CR-502"].coordination.trend_assessment.lower()

    # Verify missing weekly_topic_data.csv still plans safely with neutral 1.00x fallback
    orch_no_csv = _setup_orchestrator(
        tmp_path / "missing_csv",
        monkeypatch,
        None,
        [_candidate("CR-503", "Education", 27, prior_posts=8, views=1_000_000.0)],
    )
    p_no_csv = orch_no_csv.plan_campaign(
        CampaignPlanRequest(
            brief="General launch in India with ₹1,00,000 budget.",
            budget_inr=100_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert len(p_no_csv.selected_creators) == 1
    assert p_no_csv.selected_creators[0].coordination is not None
    assert "1.00x" in p_no_csv.selected_creators[0].coordination.trend_assessment


def test_scenario_g_manager_exclusion_budget_revisions_and_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario G: Manager exclusion, Copilot why-question, survival across budget revision, determinism."""
    rising = [400_000.0] * 12 + [700_000.0, 950_000.0, 1_200_000.0, 1_500_000.0]
    cands = [
        _candidate("CR-101", "Education", 27, views=2_200_000.0),
        _candidate("CR-102", "Education", 27, views=1_400_000.0),
    ]
    orch = _setup_orchestrator(tmp_path, monkeypatch, [("Education", 27, rising)], cands)

    req = CampaignPlanRequest(
        brief="Educational app launch in India with ₹2,00,000 budget.",
        budget_inr=200_000.0,
        max_spend_share_per_creator=1.0,
    )
    p1 = orch.plan_campaign(req)
    p2 = orch.plan_campaign(req)
    assert [c.creator_id for c in p1.selected_creators] == [c.creator_id for c in p2.selected_creators]
    assert p1.coordination_policy_notes == p2.coordination_policy_notes
    assert len(p1.coordination_policy_notes) == 4
    assert all(r.agent_name in ("Trend Scout", "Influencer Intel", "Campaign Auditor") for r in p1.agent_reports)

    # Manager excludes top creator CR-101 via Decision Copilot + asks why rejected
    rev1 = orch.revise_campaign(
        CampaignRevisionRequest(
            original_brief=req.brief,
            revision_instruction="Exclude CR-101. Reduce budget to ₹90,000. Why did you reject CR-101?",
            current_budget_inr=200_000.0,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in rev1.revised_plan.selected_creators] == ["CR-102"]
    assert rev1.revised_plan.total_allocated_inr <= 90_000.0
    assert "CR-101" in rev1.revised_plan.parsed_brief.excluded_creator_ids
    assert rev1.diff.question_answer is not None
    assert "CR-101" in rev1.diff.question_answer
    assert "not_eligible" in rev1.diff.question_answer

    # Subsequent upward budget revision MUST preserve excluded_creator_ids=["CR-101"]
    rev2 = orch.revise_campaign(
        CampaignRevisionRequest(
            original_brief=req.brief,
            revision_instruction="Increase budget to ₹2,00,000.",
            current_budget_inr=rev1.revised_plan.budget_inr,
            current_excluded_creator_ids=rev1.revised_plan.parsed_brief.excluded_creator_ids,
            max_spend_share_per_creator=1.0,
        )
    )
    assert [c.creator_id for c in rev2.revised_plan.selected_creators] == ["CR-102"]
    assert "CR-101" in [r.creator_id for r in rev2.revised_plan.rejected_creators]
    assert rev2.revised_plan.total_allocated_inr <= 200_000.0


def test_real_api_plan_preserves_coordination_and_anonymization() -> None:
    if not (settings.model_artifacts_dir / "model_p50.cbm").exists():
        pytest.skip("Real model artifacts required.")
    resp = client.post(
        "/api/campaign/plan",
        json={
            "brief": "Promote educational app for Indian students. Avoid gaming. Budget ₹10 lakh.",
            "budget_inr": 1_000_000.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["coordination_policy_notes"]) == 4
    assert len(body["agent_reports"]) == 3
    assert body["total_allocated_inr"] <= 1_000_000.0
    for sel in body["selected_creators"]:
        assert sel["creator_id"].startswith("CR-")
        assert sel["coordination"]["final_decision_status"] in ("recommended", "recommended_with_review")
    for rej in body["rejected_creators"]:
        assert rej["creator_id"].startswith("CR-")
        assert rej["coordination"] is not None
