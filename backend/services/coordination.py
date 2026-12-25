"""Three-agent coordination & disagreement resolution policy.

Applies one single deterministic arbitration hierarchy used directly in production
campaign planning (`CampaignOrchestrator`):
  A. Hard Constraints (manager exclusions, <1 post cold start, explicit category/topic conflict)
  B. Evidence Quality & Audit Risk (`insufficient_evidence`, `review_required` warnings)
  C. Performance Prediction (CatBoost P10/P50/P90 intervals & risk-adjusted ROI/₹)
  D. Trend Relevance (bounded `0.85x–1.15x` category forecast multiplier; `1.00x` if sparse)

Neither Trend Scout nor a high CatBoost P50 estimate can override Level A hard constraints.
Statistical anomalies reduce score via bounded dampening and surface review warnings without
making unverified fraud accusations; Influencer Intel predictions remain visible whenever available.
"""
from __future__ import annotations

from typing import Any

from optimizer.scoring import ScoredCandidate
from schemas import CreatorCoordinationSummary, ParsedBrief

COORDINATION_PRECEDENCE_SUMMARY: list[str] = [
    "Precedence A (Hard Constraints): Explicit manager exclusions, excluded topics, and narrow category mismatches force not_eligible (audit_multiplier=0.0); Trend Scout and Influencer Intel cannot override.",
    "Precedence B (Evidence Quality & Audit Risk): Single-post (<2) records are held at insufficient_evidence; statistical outliers (peer MAD/view-shift/CV) trigger review_required (0.85x audit & 0.85x reliability moderation) without accusing fraud.",
    "Precedence C (Performance Prediction): Influencer Intel P10/P50/P90 estimates remain visible across eligible, review, and rejected states; risk-adjusted views per INR drive knapsack selection.",
    "Precedence D (Trend Relevance): Trend Scout applies a bounded [0.85x, 1.15x] category multiplier (exact 1.00x if insufficient_evidence), tilting prioritization within permitted constraints without fabricating creator reach.",
]


def build_creator_coordination(
    scored: ScoredCandidate,
    brief: ParsedBrief,
    trend_finding: dict[str, Any] | None,
    intel_finding: dict[str, Any] | None,
    audit_finding: dict[str, Any] | None,
    is_selected: bool,
    rejection_reason: str | None = None,
    cohort_median_p50: float = 800_000.0,
) -> CreatorCoordinationSummary:
    """Resolve three-agent evidence into a deterministic, human-readable arbitration record."""
    trust_cls = str((audit_finding or {}).get("trust_classification", "no_significant_anomaly"))
    suit_cls = str((audit_finding or {}).get("suitability_classification", "potential_fit"))
    audit_flags = list((audit_finding or {}).get("flags") or [])
    elig_status = str((audit_finding or {}).get("eligibility_status", scored.eligibility_status))
    audit_notes = list((audit_finding or {}).get("audit_notes") or [])

    if trend_finding is not None:
        t_cls = str(trend_finding.get("trend_classification", trend_finding.get("momentum_direction", "stable")))
        t_gr = float(trend_finding.get("estimated_growth_pct", trend_finding.get("historical_growth_pct", 0.0)))
        t_fc = float(trend_finding.get("forecast_median_views", 0.0))
        t_mult = 0.85 + 0.30 * scored.trend_score
        if t_cls == "insufficient_evidence":
            trend_text = (
                f"{scored.primary_category}: insufficient weekly category evidence "
                f"(neutral 1.00x multiplier applied)."
            )
        else:
            trend_text = (
                f"{scored.primary_category}: {t_cls} ({t_gr:+.1f}% EWMA trajectory, "
                f"+4w forecast {t_fc:,.0f} views/wk -> {t_mult:.2f}x multiplier)."
            )
    else:
        t_cls = "insufficient_evidence"
        trend_text = f"{scored.primary_category}: trend data unavailable (neutral 1.00x fallback applied)."

    if intel_finding is not None:
        med = scored.predicted_views_median
        lo = scored.predicted_views_low
        hi = scored.predicted_views_high
        is_high_p50 = med >= 1_500_000.0 or med >= max(cohort_median_p50 * 1.15, 1_000_000.0)
        is_low_p50 = med < max(cohort_median_p50 * 0.60, 400_000.0)
        if is_high_p50 and is_low_p50:
            is_low_p50 = False
        intel_text = (
            f"CatBoost P50 {med:,.0f} near-7d views "
            f"(CQR interval {lo:,.0f}–{hi:,.0f}; risk-adjusted {scored.risk_adjusted_views:,.0f})."
        )
    else:
        med = 0.0
        is_high_p50 = False
        is_low_p50 = True
        intel_text = (
            f"Prediction unavailable (<1 prior observed trending post; "
            f"evidence_count={scored.evidence_count})."
        )

    auditor_text = (
        f"Trust={trust_cls}, Suitability={suit_cls}, Eligibility={elig_status}"
        + (f" ({audit_notes[0]})" if audit_notes else ".")
    )

    is_mgr_excluded = scored.creator_id.upper() in {c.upper() for c in brief.excluded_creator_ids}
    is_mgr_required = scored.creator_id.upper() in {c.upper() for c in brief.required_creator_ids}

    # Final status & precedence level
    if is_mgr_excluded or elig_status == "ineligible" or rejection_reason in (
        "excluded_by_manager",
        "hard_incompatibility_or_zero_value",
    ):
        if scored.evidence_count < 1 and not is_mgr_excluded:
            final_status: str = "insufficient_evidence"
            precedence = "B_evidence_and_audit_risk"
        else:
            final_status = "not_eligible"
            precedence = "A_hard_constraint"
    elif scored.evidence_count < 2 or trust_cls == "insufficient_evidence" or (
        rejection_reason and "insufficient_evidence" in rejection_reason
    ):
        final_status = "recommended_with_review" if is_selected else "insufficient_evidence"
        precedence = "B_evidence_and_audit_risk"
    elif is_selected:
        if trust_cls == "review_recommended" or elig_status == "review_required":
            final_status = "recommended_with_review"
            precedence = "B_evidence_and_audit_risk"
        else:
            final_status = "recommended"
            precedence = "C_performance_prediction"
    else:
        final_status = "lower_priority"
        precedence = (
            "B_evidence_and_audit_risk"
            if trust_cls == "review_recommended"
            else ("D_trend_relevance" if t_cls == "declining" else "C_performance_prediction")
        )

    # Disagreement detection across the 3 agents
    disagreement_detected = False
    disagreement_type: str | None = None
    disagreement_summary: str | None = None

    if is_mgr_excluded and (t_cls == "rising" or is_high_p50):
        disagreement_detected = True
        disagreement_type = "manager_override_exclusion"
        disagreement_summary = (
            "Explicit manager exclusion overrides Trend Scout and Influencer Intel signals."
        )
    elif suit_cls == "conflict_with_explicit_constraints" and (t_cls == "rising" or is_high_p50):
        disagreement_detected = True
        disagreement_type = "trend_or_intel_vs_brand_conflict"
        disagreement_summary = (
            f"Trend/prediction signals cannot override explicit campaign/topic conflict "
            f"for {scored.primary_category}."
        )
    elif trust_cls == "review_recommended" and (t_cls == "rising" or is_high_p50):
        disagreement_detected = True
        disagreement_type = "trend_and_intel_vs_audit_anomaly"
        disagreement_summary = (
            f"Trend Scout ({t_cls}) and/or Influencer Intel ({med:,.0f} P50 views) look positive, "
            f"but Campaign Auditor flagged review warnings ({', '.join(audit_flags)}). "
            "Score is moderated (0.85x audit & 0.85x reliability) without accusing manipulation."
        )
    elif is_high_p50 and suit_cls == "weak_fit":
        disagreement_detected = True
        disagreement_type = "high_prediction_vs_weak_brand_fit"
        disagreement_summary = (
            f"Influencer Intel projects {med:,.0f} P50 views, but Campaign Auditor marks brand "
            f"suitability as weak_fit (fit_score={scored.campaign_fit_score:.2f})."
        )
    elif t_cls == "declining" and is_high_p50 and trust_cls == "no_significant_anomaly":
        disagreement_detected = True
        disagreement_type = "declining_trend_vs_strong_creator"
        disagreement_summary = (
            f"Category '{scored.primary_category}' is declining in Trend Scout ({t_gr:+.1f}%), "
            "but Influencer Intel and Campaign Auditor remain strong; creator stays eligible with modest trend weight."
        )
    elif t_cls == "rising" and is_low_p50 and trust_cls == "no_significant_anomaly":
        disagreement_detected = True
        disagreement_type = "rising_trend_vs_low_prediction"
        disagreement_summary = (
            f"Category '{scored.primary_category}' is rising in Trend Scout ({t_gr:+.1f}%), "
            "but Influencer Intel predicts lower individual reach; bounded trend boost does not fabricate views."
        )
    elif t_cls == "insufficient_evidence" and (intel_finding is None or trust_cls == "insufficient_evidence"):
        disagreement_detected = False
        disagreement_summary = (
            "Limited evidence across Trend Scout, Influencer Intel, and Campaign Auditor; "
            "neutral defaults preserved without fabricating metrics."
        )

    # Concise decision rationale & what could change it
    if final_status == "not_eligible":
        why = (
            f"Precedence A (Hard Constraint): Marked not_eligible ({rejection_reason or 'ineligible'}). "
            + (f"Influencer Intel P50={med:,.0f} remains visible for reference, " if intel_finding else "")
            + f"neither predicted reach nor category trend ({t_cls}) overrides hard constraints."
        )
        change = (
            f"Remove {scored.creator_id} from excluded_creator_ids in Decision Copilot."
            if is_mgr_excluded
            else "Relax conflicting excluded_topics or target_categories if you want this creator reconsidered."
        )
    elif final_status == "insufficient_evidence":
        why = (
            f"Precedence B (Evidence Sufficiency): Held out due to limited historical posts "
            f"(evidence_count={scored.evidence_count}; CatBoost & Peer MAD require deeper history to avoid false certainty)."
        )
        change = (
            "Cannot be promoted automatically without >=2 observed historical trending posts (or explicit required_creator override)."
        )
    elif final_status == "recommended_with_review":
        why = (
            f"Precedence B + C: Selected by knapsack under budget ₹{brief.budget_inr or 0:,.0f} "
            f"({scored.roi_proxy:.2f} adj-views/₹) with review moderation applied due to {trust_cls}."
        )
        change = (
            "Manager review of recent creator engagement/pacing context confirms or excludes this creator; replacing via Copilot triggers instant re-optimization."
        )
    elif final_status == "recommended":
        why = (
            f"Precedence C + D: Selected by deterministic knapsack ({scored.roi_proxy:.2f} adj-views/₹ at "
            f"simulated fee ₹{scored.estimated_fee_inr:,.0f}); Auditor cleared ({trust_cls}, {suit_cls}), "
            f"CatBoost P50={med:,.0f}, Trend Scout={t_cls}."
        )
        change = (
            f"Excluding {scored.creator_id}, cutting budget below ₹{scored.estimated_fee_inr:,.0f}, "
            "or shifting risk preference to prioritize other peers could replace this pick."
        )
    else:
        why = (
            f"Precedence C/D (Eligible but outranked or budget-constrained: {rejection_reason or 'lower_roi_than_selected'}). "
            f"Predicted P50={med:,.0f}, Auditor={trust_cls}/{suit_cls}, Trend={t_cls}."
        )
        if is_mgr_required:
            why = f"Manager-required creator adjusted by portfolio cap ({rejection_reason})."
        change = (
            f"Increasing budget, adding require {scored.creator_id}, or excluding higher-ranked picks could promote this creator."
        )

    return CreatorCoordinationSummary(
        trend_assessment=trend_text,
        intel_assessment=intel_text,
        auditor_assessment=auditor_text,
        disagreement_detected=disagreement_detected,
        disagreement_type=disagreement_type,
        disagreement_summary=disagreement_summary,
        final_decision_status=final_status,  # type: ignore[arg-type]
        decision_precedence_level=precedence,  # type: ignore[arg-type]
        decision_rationale=why,
        what_could_change_decision=change,
    )
