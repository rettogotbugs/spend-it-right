"""Deterministic candidate creator scoring engine.

Combines CatBoost quantile predictions, historical baseline, Trend Scout signals,
Campaign Auditor risk/compatibility assessments, and simulated INR fees into a
bounded, transparent, reproducible value score. Does not disguise heuristics as ML.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScoringConfig:
    risk_aversion_by_tolerance: dict[str, float] = field(
        default_factory=lambda: {
            "conservative": 0.55,
            "balanced": 0.30,
            "growth": 0.10,
        }
    )
    fit_min_mult: float = 0.55
    fit_span_mult: float = 0.70  # -> [0.55, 1.25]
    trend_min_mult: float = 0.85
    trend_span_mult: float = 0.30  # -> [0.85, 1.15]
    reliability_min_mult: float = 0.65
    reliability_span_mult: float = 0.45  # -> [0.65, 1.10]
    audit_multipliers: dict[str, float] = field(
        default_factory=lambda: {
            "eligible": 1.0,
            "review_required": 0.85,
            "insufficient_evidence": 0.75,
            "ineligible": 0.0,
        }
    )


@dataclass(frozen=True)
class ScoredCandidate:
    creator_id: str
    primary_category: str
    predicted_views_low: float
    predicted_views_median: float
    predicted_views_high: float
    historical_baseline_views: float | None
    campaign_fit_score: float
    trend_score: float
    reliability_score: float
    uncertainty_score: float
    estimated_fee_inr: float
    evidence_count: int
    eligibility_status: str
    risk_adjusted_views: float
    adjusted_value: float
    roi_proxy: float
    scoring_explanation: str
    limitations: list[str]


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def score_creator_candidate(
    creator_id: str,
    primary_category: str,
    predicted_views_low: float,
    predicted_views_median: float,
    predicted_views_high: float,
    historical_baseline_views: float | None,
    estimated_fee_inr: float,
    campaign_fit_score: float,
    trend_score: float,
    reliability_score: float,
    evidence_count: int,
    eligibility_status: str = "eligible",
    risk_tolerance: str = "balanced",
    audit_notes: list[str] | None = None,
    config: ScoringConfig | None = None,
) -> ScoredCandidate:
    """Score a candidate creator deterministically using bounded multipliers."""
    if estimated_fee_inr <= 0:
        raise ValueError("estimated_fee_inr must be strictly positive.")
    if predicted_views_low < 0 or predicted_views_median < 0 or predicted_views_high < 0:
        raise ValueError("Predicted views must be non-negative.")

    cfg = config or ScoringConfig()
    if eligibility_status not in cfg.audit_multipliers:
        raise ValueError(f"Invalid eligibility_status '{eligibility_status}'.")

    fit_norm = _clamp01(campaign_fit_score)
    trend_norm = _clamp01(trend_score)
    rel_norm = _clamp01(reliability_score)

    spread = max(0.0, predicted_views_high - predicted_views_low)
    rel_spread = spread / max(predicted_views_median, 1.0)
    # Normalized uncertainty score in [0, 1] where 3x median width saturates at 1.0
    uncertainty_score = _clamp01(rel_spread / 3.0)

    risk_aversion = cfg.risk_aversion_by_tolerance.get(risk_tolerance, 0.30)
    downside_gap = max(0.0, predicted_views_median - predicted_views_low)
    risk_adjusted_views = max(0.0, predicted_views_median - risk_aversion * downside_gap)

    fit_mult = cfg.fit_min_mult + cfg.fit_span_mult * fit_norm
    trend_mult = cfg.trend_min_mult + cfg.trend_span_mult * trend_norm
    rel_mult = cfg.reliability_min_mult + cfg.reliability_span_mult * rel_norm
    audit_mult = cfg.audit_multipliers[eligibility_status]

    adjusted_value = risk_adjusted_views * fit_mult * trend_mult * rel_mult * audit_mult
    roi_proxy = adjusted_value / estimated_fee_inr

    limitations: list[str] = list(audit_notes or [])
    if evidence_count < 3:
        limitations.append(
            f"Limited historical evidence ({evidence_count} prior observed post(s)); interval is wider."
        )
    if historical_baseline_views is None:
        limitations.append("No historical baseline views available prior to forecast date.")

    explanation = (
        f"{creator_id} ({primary_category}, status={eligibility_status}): "
        f"risk_adjusted_views = {predicted_views_median:,.0f} - {risk_aversion:.2f}*({predicted_views_median:,.0f}-{predicted_views_low:,.0f}) = {risk_adjusted_views:,.0f}; "
        f"multipliers fit={fit_mult:.2f}x (score {fit_norm:.2f}), trend={trend_mult:.2f}x (score {trend_norm:.2f}), "
        f"reliability={rel_mult:.2f}x (score {rel_norm:.2f}), audit={audit_mult:.2f}x; "
        f"adjusted_value={adjusted_value:,.0f} / ₹{estimated_fee_inr:,.0f} -> ROI proxy {roi_proxy:.2f} adj-views/₹."
    )

    return ScoredCandidate(
        creator_id=creator_id,
        primary_category=primary_category,
        predicted_views_low=round(float(predicted_views_low), 1),
        predicted_views_median=round(float(predicted_views_median), 1),
        predicted_views_high=round(float(predicted_views_high), 1),
        historical_baseline_views=(
            round(float(historical_baseline_views), 1)
            if historical_baseline_views is not None
            else None
        ),
        campaign_fit_score=round(fit_norm, 4),
        trend_score=round(trend_norm, 4),
        reliability_score=round(rel_norm, 4),
        uncertainty_score=round(uncertainty_score, 4),
        estimated_fee_inr=float(estimated_fee_inr),
        evidence_count=int(evidence_count),
        eligibility_status=eligibility_status,
        risk_adjusted_views=round(float(risk_adjusted_views), 1),
        adjusted_value=round(float(adjusted_value), 1),
        roi_proxy=round(float(roi_proxy), 4),
        scoring_explanation=explanation,
        limitations=limitations,
    )
