"""Deterministic integer-budget knapsack portfolio optimizer (INR).

Guarantees:
1. Total allocated spend NEVER exceeds budget_inr.
2. Zero duplicate creator allocations.
3. Explicitly computes unallocated INR and tracks rejected candidates with reasons.
4. Distinguishes illustrative combined gross view sums from calibrated intervals
   and never claims deduplicated unique reach.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from optimizer.scoring import ScoredCandidate


def _discretize_fee_units(fee_inr: float, fee_unit_inr: int) -> int:
    """Conservatively convert an INR fee to discrete knapsack units via ceiling."""
    unit = max(1, int(fee_unit_inr))
    return max(1, math.ceil((float(fee_inr) - 1e-9) / unit))


def _verify_and_enforce_budget_integrity(
    selected: list[ScoredCandidate],
    rejected: list[RejectedCandidate],
    budget_inr: float,
    required_ids: frozenset[str],
) -> tuple[list[ScoredCandidate], list[RejectedCandidate]]:
    """Independently ensure allocated INR spend never exceeds budget_inr and has zero duplicates."""
    seen: set[str] = set()
    deduped: list[ScoredCandidate] = []
    for cand in selected:
        if cand.creator_id not in seen:
            seen.add(cand.creator_id)
            deduped.append(cand)

    total = round(sum(float(c.estimated_fee_inr) for c in deduped), 2)
    cap = round(float(budget_inr), 2)
    if total <= cap:
        return deduped, rejected

    # Trim lowest value-density non-required selections first if float or edge overflow occurs
    kept = list(deduped)
    updated_rejected = list(rejected)
    while kept and round(sum(float(c.estimated_fee_inr) for c in kept), 2) > cap:
        non_req = [c for c in kept if c.creator_id not in required_ids]
        trim_pool = non_req if non_req else kept
        victim = min(trim_pool, key=lambda c: (c.roi_proxy, -c.estimated_fee_inr, c.creator_id))
        kept.remove(victim)
        updated_rejected.append(
            RejectedCandidate(
                victim.creator_id,
                victim.primary_category,
                victim.estimated_fee_inr,
                victim.adjusted_value,
                "exceeds_budget_integrity_guard",
            )
        )
    return kept, updated_rejected


@dataclass(frozen=True)
class OptimizationConstraints:
    max_spend_share_per_creator: float = 0.50
    max_creators: int | None = None
    min_unique_categories: int = 0
    min_evidence_count: int = 1
    excluded_creator_ids: frozenset[str] = field(default_factory=frozenset)
    required_creator_ids: frozenset[str] = field(default_factory=frozenset)
    fee_unit_inr: int = 1000


@dataclass(frozen=True)
class RejectedCandidate:
    creator_id: str
    primary_category: str
    estimated_fee_inr: float
    adjusted_value: float
    rejection_reason: str


@dataclass(frozen=True)
class AllocationOutput:
    selected: list[ScoredCandidate]
    rejected: list[RejectedCandidate]
    budget_inr: float
    total_allocated_inr: float
    unallocated_inr: float
    predicted_gross_low_views: float
    predicted_gross_median_views: float
    predicted_gross_high_views: float
    risk_adjusted_estimated_views: float
    optimization_explanation: str
    portfolio_risk_summary: str


def _solve_knapsack_units(
    pool: list[ScoredCandidate],
    capacity_units: int,
    fee_unit_inr: int,
    max_creators: int | None,
) -> list[ScoredCandidate]:
    """Exact deterministic 0/1 knapsack DP over discrete INR fee units."""
    if not pool or capacity_units <= 0 or (max_creators is not None and max_creators <= 0):
        return []

    ordered = sorted(pool, key=lambda c: (-c.roi_proxy, c.estimated_fee_inr, c.creator_id))
    # Cap k dimension cleanly if max_creators is set
    k_cap = min(len(ordered), max_creators) if max_creators is not None else None

    if k_cap is None:
        dp = [0.0] * (capacity_units + 1)
        keep: list[list[bool]] = [[False] * (capacity_units + 1) for _ in range(len(ordered))]
        for idx, cand in enumerate(ordered):
            w = _discretize_fee_units(cand.estimated_fee_inr, fee_unit_inr)
            v = float(cand.adjusted_value)
            if w > capacity_units:
                continue
            for cap in range(capacity_units, w - 1, -1):
                cand_val = dp[cap - w] + v
                if cand_val > dp[cap] + 1e-9:
                    dp[cap] = cand_val
                    keep[idx][cap] = True

        chosen: list[ScoredCandidate] = []
        rem = capacity_units
        for idx in range(len(ordered) - 1, -1, -1):
            if keep[idx][rem]:
                cand = ordered[idx]
                chosen.append(cand)
                rem -= _discretize_fee_units(cand.estimated_fee_inr, fee_unit_inr)
        chosen.sort(key=lambda c: (-c.adjusted_value, c.creator_id))
        return chosen

    # Exact cardinality-constrained 0/1 knapsack DP: dp_c[k][cap]
    neg_inf = -1e18
    dp_c = [[neg_inf] * (capacity_units + 1) for _ in range(k_cap + 1)]
    for cap in range(capacity_units + 1):
        dp_c[0][cap] = 0.0
    take = [[[False] * (capacity_units + 1) for _ in range(k_cap + 1)] for _ in range(len(ordered))]

    for idx, cand in enumerate(ordered):
        w = _discretize_fee_units(cand.estimated_fee_inr, fee_unit_inr)
        v = float(cand.adjusted_value)
        if w > capacity_units:
            continue
        for k in range(k_cap, 0, -1):
            for cap in range(capacity_units, w - 1, -1):
                cand_val = dp_c[k - 1][cap - w] + v
                if cand_val > dp_c[k][cap] + 1e-9:
                    dp_c[k][cap] = cand_val
                    take[idx][k][cap] = True

    best_k = max(range(k_cap + 1), key=lambda k: dp_c[k][capacity_units])
    chosen_k: list[ScoredCandidate] = []
    cur_k, cur_cap = best_k, capacity_units
    for idx in range(len(ordered) - 1, -1, -1):
        if cur_k > 0 and take[idx][cur_k][cur_cap]:
            cand = ordered[idx]
            chosen_k.append(cand)
            cur_cap -= _discretize_fee_units(cand.estimated_fee_inr, fee_unit_inr)
            cur_k -= 1
    chosen_k.sort(key=lambda c: (-c.adjusted_value, c.creator_id))
    return chosen_k


def allocate_budget(
    candidates: list[ScoredCandidate],
    budget_inr: float,
    constraints: OptimizationConstraints | None = None,
) -> AllocationOutput:
    """Deterministically optimize creator portfolio under INR budget & constraints."""
    if budget_inr <= 0:
        raise ValueError("budget_inr must be strictly positive.")

    cfg = constraints or OptimizationConstraints()
    fee_unit = max(1, int(cfg.fee_unit_inr))
    max_single_fee = budget_inr * cfg.max_spend_share_per_creator

    # Deduplicate candidates by creator_id deterministically (keep highest adjusted_value)
    dedup_map: dict[str, ScoredCandidate] = {}
    for cand in candidates:
        existing = dedup_map.get(cand.creator_id)
        if existing is None or cand.adjusted_value > existing.adjusted_value:
            dedup_map[cand.creator_id] = cand
    unique_candidates = sorted(dedup_map.values(), key=lambda c: c.creator_id)

    rejected: list[RejectedCandidate] = []
    eligible_pool: list[ScoredCandidate] = []
    required_pool: list[ScoredCandidate] = []

    for cand in unique_candidates:
        is_req = cand.creator_id in cfg.required_creator_ids
        if cand.creator_id in cfg.excluded_creator_ids:
            rejected.append(
                RejectedCandidate(
                    cand.creator_id,
                    cand.primary_category,
                    cand.estimated_fee_inr,
                    cand.adjusted_value,
                    "excluded_by_manager",
                )
            )
            continue
        if cand.eligibility_status == "ineligible" or cand.adjusted_value <= 0:
            rejected.append(
                RejectedCandidate(
                    cand.creator_id,
                    cand.primary_category,
                    cand.estimated_fee_inr,
                    cand.adjusted_value,
                    "hard_incompatibility_or_zero_value",
                )
            )
            continue
        if cand.evidence_count < cfg.min_evidence_count and not is_req:
            rejected.append(
                RejectedCandidate(
                    cand.creator_id,
                    cand.primary_category,
                    cand.estimated_fee_inr,
                    cand.adjusted_value,
                    f"insufficient_evidence (<{cfg.min_evidence_count} prior posts)",
                )
            )
            continue
        if cand.estimated_fee_inr > budget_inr:
            rejected.append(
                RejectedCandidate(
                    cand.creator_id,
                    cand.primary_category,
                    cand.estimated_fee_inr,
                    cand.adjusted_value,
                    "exceeds_total_budget",
                )
            )
            continue
        if cand.estimated_fee_inr > max_single_fee and not is_req:
            rejected.append(
                RejectedCandidate(
                    cand.creator_id,
                    cand.primary_category,
                    cand.estimated_fee_inr,
                    cand.adjusted_value,
                    f"exceeds_single_creator_concentration_cap ({cfg.max_spend_share_per_creator*100:.0f}%)",
                )
            )
            continue

        if is_req:
            required_pool.append(cand)
        else:
            eligible_pool.append(cand)

    selected: list[ScoredCandidate] = []
    spent = 0.0
    required_pool.sort(key=lambda c: (-c.adjusted_value, c.estimated_fee_inr, c.creator_id))
    for cand in required_pool:
        if cfg.max_creators is not None and len(selected) >= cfg.max_creators:
            rejected.append(
                RejectedCandidate(
                    cand.creator_id,
                    cand.primary_category,
                    cand.estimated_fee_inr,
                    cand.adjusted_value,
                    "exceeded_max_creators_cap",
                )
            )
            continue
        if spent + cand.estimated_fee_inr <= budget_inr + 1e-9:
            selected.append(cand)
            spent += cand.estimated_fee_inr
        else:
            rejected.append(
                RejectedCandidate(
                    cand.creator_id,
                    cand.primary_category,
                    cand.estimated_fee_inr,
                    cand.adjusted_value,
                    "required_creator_exceeded_remaining_budget",
                )
            )

    remaining_budget = max(0.0, budget_inr - spent)
    remaining_units = int(remaining_budget // fee_unit)
    remaining_slots = (
        max(0, cfg.max_creators - len(selected)) if cfg.max_creators is not None else None
    )

    # Optional minimum category diversity: reserve best eligible pick per underrepresented category first if requested
    if cfg.min_unique_categories > 1 and remaining_units > 0 and (remaining_slots is None or remaining_slots > 0):
        chosen_cats = {c.primary_category for c in selected}
        # Only try to diversify if pool has multiple categories
        cat_best: dict[str, ScoredCandidate] = {}
        for cand in sorted(eligible_pool, key=lambda c: (-c.roi_proxy, c.creator_id)):
            if cand.primary_category not in chosen_cats and cand.primary_category not in cat_best:
                cat_best[cand.primary_category] = cand
        needed = max(0, cfg.min_unique_categories - len(chosen_cats))
        for cand in sorted(cat_best.values(), key=lambda c: (-c.roi_proxy, c.creator_id))[:needed]:
            if remaining_slots is not None and remaining_slots <= 0:
                break
            if spent + cand.estimated_fee_inr <= budget_inr + 1e-9:
                selected.append(cand)
                spent += cand.estimated_fee_inr
                eligible_pool = [e for e in eligible_pool if e.creator_id != cand.creator_id]
                if remaining_slots is not None:
                    remaining_slots -= 1

    remaining_budget = max(0.0, budget_inr - spent)
    remaining_units = int(remaining_budget // fee_unit)
    dp_selected = _solve_knapsack_units(
        pool=eligible_pool,
        capacity_units=remaining_units,
        fee_unit_inr=fee_unit,
        max_creators=remaining_slots,
    )
    selected.extend(dp_selected)
    selected, rejected = _verify_and_enforce_budget_integrity(
        selected=selected,
        rejected=rejected,
        budget_inr=budget_inr,
        required_ids=cfg.required_creator_ids,
    )
    selected_ids = {c.creator_id for c in selected}

    for cand in eligible_pool:
        if cand.creator_id not in selected_ids:
            reason = (
                "exceeds_remaining_budget"
                if cand.estimated_fee_inr > max(0.0, budget_inr - sum(c.estimated_fee_inr for c in selected))
                else "lower_knapsack_value_density"
            )
            rejected.append(
                RejectedCandidate(
                    cand.creator_id,
                    cand.primary_category,
                    cand.estimated_fee_inr,
                    cand.adjusted_value,
                    reason,
                )
            )

    selected.sort(key=lambda c: (-c.adjusted_value, c.creator_id))
    total_allocated = round(float(sum(c.estimated_fee_inr for c in selected)), 2)
    unallocated = round(max(0.0, budget_inr - total_allocated), 2)

    gross_low = round(float(sum(c.predicted_views_low for c in selected)), 1)
    gross_med = round(float(sum(c.predicted_views_median for c in selected)), 1)
    gross_high = round(float(sum(c.predicted_views_high for c in selected)), 1)
    risk_adj_total = round(float(sum(c.risk_adjusted_views for c in selected)), 1)

    opt_expl = (
        f"Deterministic 0/1 Knapsack optimization (₹{fee_unit:,} discretization) selected {len(selected)} "
        f"unique creators under ₹{budget_inr:,.0f} cap, allocating ₹{total_allocated:,.0f} "
        f"(₹{unallocated:,.0f} unallocated) with max single-creator share {cfg.max_spend_share_per_creator*100:.0f}%."
    )
    risk_summary = (
        "Combined gross view totals are illustrative arithmetic sums across individual creator P10/P50/P90 "
        "estimates; they are NOT deduplicated unique reach and NOT a calibrated joint portfolio confidence interval."
    )

    return AllocationOutput(
        selected=selected,
        rejected=rejected,
        budget_inr=round(float(budget_inr), 2),
        total_allocated_inr=total_allocated,
        unallocated_inr=unallocated,
        predicted_gross_low_views=gross_low,
        predicted_gross_median_views=gross_med,
        predicted_gross_high_views=gross_high,
        risk_adjusted_estimated_views=risk_adj_total,
        optimization_explanation=opt_expl,
        portfolio_risk_summary=risk_summary,
    )
