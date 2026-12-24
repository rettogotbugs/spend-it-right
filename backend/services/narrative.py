"""Deterministic evidence-grounded narrative summary generator (INR)."""
from __future__ import annotations

from schemas import AllocatedCreator, ParsedBrief


def build_executive_summary(
    brief: ParsedBrief,
    budget_inr: float,
    total_allocated_inr: float,
    unallocated_inr: float,
    predicted_gross_median_views: float,
    predicted_gross_low_views: float,
    predicted_gross_high_views: float,
    selected: list[AllocatedCreator],
) -> str:
    """Summarize only deterministic optimizer outputs and calibrated model estimates."""
    return (
        f"Allocated ₹{total_allocated_inr:,.0f} of ₹{budget_inr:,.0f} across {len(selected)} creator(s) "
        f"(₹{unallocated_inr:,.0f} unallocated; all fees SIMULATED in INR). "
        f"Combined illustrative near-seven-day gross post views: {predicted_gross_median_views:,.0f} median "
        f"(illustrative low-high sum {predicted_gross_low_views:,.0f}–{predicted_gross_high_views:,.0f}; "
        f"gross trending-cohort views, not unique reach or guaranteed campaign conversions) "
        f"under '{brief.risk_tolerance}' risk preference."
    )
