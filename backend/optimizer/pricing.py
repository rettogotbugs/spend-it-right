"""Simulated creator sponsorship pricing engine (INR).

IMPORTANT POLICY:
We do not possess verified creator campaign quotations. Every generated price
is EXPLICITLY SIMULATED in INR using deterministic rules over historical
creator metrics, bounded by configurable minimum and maximum fees.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PRICING_CONFIG_PATH = Path(__file__).resolve().parent / "pricing_config.json"


@dataclass(frozen=True)
class SimulatedPriceResult:
    creator_id: str
    estimated_fee_inr: float
    currency: str
    is_simulated: bool
    pricing_model_version: str
    package_type: str
    effective_views_basis: float
    pricing_assumptions: list[str]
    price_calculation_explanation: str


def load_pricing_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or DEFAULT_PRICING_CONFIG_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def simulate_creator_price_inr(
    creator_id: str,
    historical_median_views: float | None,
    recent_median_views: float | None = None,
    historical_post_count: int = 0,
    package_type: str = "integrated",
    config: dict[str, Any] | None = None,
) -> SimulatedPriceResult:
    """Deterministically simulate an INR sponsorship fee from historical metrics."""
    cfg = config or load_pricing_config()
    if historical_post_count < 0:
        raise ValueError("historical_post_count must be non-negative.")

    pkg_multipliers: dict[str, float] = cfg["package_multipliers"]
    if package_type not in pkg_multipliers:
        raise ValueError(f"Unsupported package_type '{package_type}'. Expected one of {sorted(pkg_multipliers)}.")

    base_fee = float(cfg["base_fee_inr"])
    cpm_inr = float(cfg["assumed_cpm_inr"])
    min_fee = float(cfg["min_fee_inr"])
    max_fee = float(cfg["max_fee_inr"])
    step = float(cfg["rounding_step_inr"])
    fallback_views = float(cfg["fallback_views_assumption"])
    recent_w = float(cfg["recent_weight"])
    long_w = float(cfg["long_term_weight"])
    pkg_mult = float(pkg_multipliers[package_type])

    valid_hist = historical_median_views is not None and not math.isnan(historical_median_views) and historical_median_views >= 0
    valid_recent = recent_median_views is not None and not math.isnan(recent_median_views) and recent_median_views >= 0

    if valid_recent and valid_hist:
        effective_views = recent_w * float(recent_median_views) + long_w * float(historical_median_views)
        views_source_note = (
            f"blended recent ({float(recent_median_views):,.0f} x {recent_w:.2f}) + "
            f"long-term median ({float(historical_median_views):,.0f} x {long_w:.2f})"
        )
    elif valid_hist:
        effective_views = float(historical_median_views)
        views_source_note = f"historical median views ({effective_views:,.0f})"
    elif valid_recent:
        effective_views = float(recent_median_views)
        views_source_note = f"recent median views ({effective_views:,.0f})"
    else:
        effective_views = fallback_views
        views_source_note = (
            f"missing historical performance; used configured fallback assumption ({fallback_views:,.0f} views)"
        )

    ev_cfg = cfg["evidence_confidence_adjustments"]
    min_posts_full = int(ev_cfg["min_posts_for_full_rate"])
    limited_discount = float(ev_cfg["limited_history_discount"])
    evidence_mult = 1.0 if historical_post_count >= min_posts_full else limited_discount

    raw_fee = (base_fee + (effective_views / 1000.0) * cpm_inr) * pkg_mult * evidence_mult
    rounded_fee = round(raw_fee / step) * step
    bounded_fee = float(min(max_fee, max(min_fee, rounded_fee)))

    explanation = (
        f"Simulated {package_type} fee for {creator_id}: base ₹{base_fee:,.0f} + "
        f"({effective_views:,.0f} / 1,000) * ₹{cpm_inr:.0f} CPM from {views_source_note}, "
        f"package multiplier {pkg_mult:.2f}x, evidence multiplier {evidence_mult:.2f}x "
        f"({historical_post_count} prior posts), clamped to [₹{min_fee:,.0f}, ₹{max_fee:,.0f}] -> ₹{bounded_fee:,.0f}."
    )

    assumptions = [
        str(cfg["disclaimer"]),
        f"Assumed CPM: ₹{cpm_inr:.0f} per 1,000 effective historical views; base fee ₹{base_fee:,.0f}.",
        f"Fee bounds: min ₹{min_fee:,.0f}, max ₹{max_fee:,.0f}, rounded to nearest ₹{step:,.0f}.",
        f"Package '{package_type}' multiplier: {pkg_mult:.2f}x; limited-history (<{min_posts_full} posts) multiplier: {limited_discount:.2f}x.",
    ]

    return SimulatedPriceResult(
        creator_id=creator_id,
        estimated_fee_inr=bounded_fee,
        currency="INR",
        is_simulated=True,
        pricing_model_version=str(cfg["pricing_model_version"]),
        package_type=package_type,
        effective_views_basis=round(effective_views, 2),
        pricing_assumptions=assumptions,
        price_calculation_explanation=explanation,
    )
