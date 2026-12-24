import numpy as np
import pytest

from ml.calibration import compute_empirical_coverage, compute_pinball_loss
from optimizer.allocator import OptimizationConstraints, allocate_budget
from optimizer.pricing import simulate_creator_price_inr
from optimizer.scoring import score_creator_candidate
from services.brief_parser import BriefParser


def test_brief_parser_extracts_inr_budget_categories_and_risk() -> None:
    parser = BriefParser()
    parsed = parser.parse(
        "Promote our developer SaaS app in India with ₹10 lakh budget. Keep it conservative and safe with max 4 creators."
    )
    assert parsed.budget_inr == 1_000_000.0
    assert "Science & Technology" in parsed.target_categories
    assert parsed.risk_tolerance == "conservative"
    assert parsed.max_creators == 4
    assert parsed.parser_mode == "deterministic"


def test_brief_parser_revision_handles_exclusions_and_inr_budget() -> None:
    parser = BriefParser()
    revised, q_info = parser.parse_revision(
        original_brief="Promote edtech learning app with ₹10,00,000 budget.",
        revision_instruction="Reduce budget to ₹6 lakh, exclude CR-014, include CR-021",
        current_budget_inr=1_000_000.0,
        current_excluded_creator_ids=["CR-001"],
        current_required_creator_ids=[],
    )
    assert revised.budget_inr == 600_000.0
    assert revised.excluded_creator_ids == ["CR-001", "CR-014"]
    assert revised.required_creator_ids == ["CR-021"]
    assert q_info == (None, None)


def test_allocator_never_exceeds_budget_and_tracks_unallocated() -> None:
    c1 = score_creator_candidate(
        "CR-001", "Education", 400_000, 600_000, 800_000, 550_000, 90_000.0, 1.0, 0.8, 0.9, 6
    )
    c2 = score_creator_candidate(
        "CR-002", "Education", 350_000, 520_000, 720_000, 500_000, 80_000.0, 1.0, 0.75, 0.85, 5
    )
    c3 = score_creator_candidate(
        "CR-003", "Education", 280_000, 410_000, 550_000, 400_000, 65_000.0, 1.0, 0.7, 0.8, 5
    )
    result = allocate_budget(
        [c1, c2, c3],
        budget_inr=160_000.0,
        constraints=OptimizationConstraints(
            max_spend_share_per_creator=0.60,
            excluded_creator_ids=frozenset({"CR-001"}),
        ),
    )
    selected_ids = [c.creator_id for c in result.selected]
    assert set(selected_ids) == {"CR-002", "CR-003"}
    assert result.total_allocated_inr == 145_000.0
    assert result.unallocated_inr == 15_000.0
    assert result.total_allocated_inr <= result.budget_inr


def test_pricing_and_scoring_deterministic_inr() -> None:
    price = simulate_creator_price_inr(
        creator_id="CR-001",
        historical_median_views=450_000.0,
        recent_median_views=500_000.0,
        historical_post_count=6,
    )
    assert price.currency == "INR"
    assert price.is_simulated is True
    assert price.estimated_fee_inr >= 30_000.0
    assert price.estimated_fee_inr % 1000 == 0
    scored = score_creator_candidate(
        creator_id="CR-001",
        primary_category="Education",
        predicted_views_low=300_000,
        predicted_views_median=480_000,
        predicted_views_high=700_000,
        historical_baseline_views=450_000,
        estimated_fee_inr=price.estimated_fee_inr,
        campaign_fit_score=0.90,
        trend_score=0.80,
        reliability_score=0.85,
        evidence_count=6,
    )
    assert scored.roi_proxy > 0.0
    assert scored.adjusted_value > 0.0


def test_calibration_metrics_exact() -> None:
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_low = np.array([90.0, 210.0, 250.0, 350.0])
    y_high = np.array([120.0, 250.0, 310.0, 390.0])
    assert compute_empirical_coverage(y_true, y_low, y_high) == pytest.approx(0.5)
    assert compute_pinball_loss(y_true, y_true, 0.5) == pytest.approx(0.0)


def test_allocator_ceiling_discretization_prevents_non_multiple_overshoot() -> None:
    # Under round(), 50_400 / 1_000 -> 50 units each -> two creators fit in 100 units = 100_800 > 100_000!
    c1 = score_creator_candidate(
        "CR-901", "Education", 400_000, 600_000, 800_000, 550_000, 50_400.0, 1.0, 0.8, 0.9, 6
    )
    c2 = score_creator_candidate(
        "CR-902", "Education", 390_000, 590_000, 790_000, 540_000, 50_400.0, 1.0, 0.8, 0.9, 6
    )
    result = allocate_budget(
        [c1, c2],
        budget_inr=100_000.0,
        constraints=OptimizationConstraints(max_spend_share_per_creator=0.60, fee_unit_inr=1000),
    )
    assert result.total_allocated_inr <= 100_000.0
    assert result.total_allocated_inr == 50_400.0
    assert result.unallocated_inr == 49_600.0
    assert len(result.selected) == 1


def test_allocator_budget_boundary_and_post_allocation_integrity_guard() -> None:
    from optimizer.allocator import (
        RejectedCandidate,
        _verify_and_enforce_budget_integrity,
    )

    # Exact budget boundary & cardinality-constrained fractional fees
    c1 = score_creator_candidate(
        "CR-911", "Education", 300_000, 500_000, 700_000, 480_000, 30_000.0, 1.0, 0.8, 0.9, 5
    )
    c2 = score_creator_candidate(
        "CR-912", "Sports", 250_000, 420_000, 600_000, 400_000, 19_999.99, 1.0, 0.8, 0.9, 5
    )
    exact = allocate_budget(
        [c1, c2],
        budget_inr=50_000.0,
        constraints=OptimizationConstraints(
            max_spend_share_per_creator=0.70, max_creators=2, fee_unit_inr=1000
        ),
    )
    assert exact.total_allocated_inr <= 50_000.0
    assert exact.total_allocated_inr == pytest.approx(49_999.99)
    assert exact.unallocated_inr == pytest.approx(0.01)

    # Independent integrity guard catches forced overflow and trims lowest ROI candidate
    kept, rej = _verify_and_enforce_budget_integrity(
        selected=[c1, c2, c1],  # includes duplicate + sum > 40_000
        rejected=[RejectedCandidate("CR-000", "Gaming", 10_000.0, 0.0, "excluded")],
        budget_inr=40_000.0,
        required_ids=frozenset(),
    )
    assert len({c.creator_id for c in kept}) == len(kept)
    assert round(sum(c.estimated_fee_inr for c in kept), 2) <= 40_000.0
    assert any(r.rejection_reason == "exceeds_budget_integrity_guard" for r in rej)
