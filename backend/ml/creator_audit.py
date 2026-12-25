"""Point-in-time numerical trust audit & metadata-based brand suitability assessment.

Rules & scientific boundaries:
- Uses strictly historical pre-cutoff candidate features computed from prior snapshots
  (zero future views, post-publication outcomes, or subscriber counts).
- Robust peer comparisons use category peers when `peer_count >= MIN_PEER_GROUP_SIZE` (15),
  otherwise falling back transparently to global cohort statistics.
- Anomaly flags are statistical warnings for human review, NEVER accusations of fraud or manipulation.
- Content suitability inspects ONLY actual metadata present (`primary_category`, `available_categories`,
  `hist_primary_category_share`, `prev_mean_title_len`, `prev_mean_tag_count`, `prev_has_description_rate`,
  plus optional text metadata if passed); missing raw titles/tags/video content are disclosed explicitly.
- Zero supervised fraud or brand-safety labels exist in the Kaggle dataset; no classifier is trained or faked.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schemas import ParsedBrief

MIN_PEER_GROUP_SIZE = 15
LOG_RATIO_MAD_FLOOR = 0.20
RATIO_EPS = 1e-6

LIKE_Z_THRESHOLD = 3.5
COMM_HIGH_Z_THRESHOLD = 3.5
COMM_LOW_Z_THRESHOLD = -3.8
DECOUPLE_Z_THRESHOLD = 4.0

VIEW_SHIFT_SURGE_RATIO = 3.0
VIEW_SHIFT_DROP_RATIO = 0.30
MODERATE_CV_THRESHOLD = 1.20
EXTREME_CV_THRESHOLD = 1.50


@dataclass(frozen=True)
class PeerGroupSummary:
    scope: str
    sample_size: int
    like_median: float
    like_log_median: float
    like_log_mad: float
    comment_median: float
    comment_log_median: float
    comment_log_mad: float


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _fit_log_robust_stats(values: list[float], fallback_med: float) -> tuple[float, float, float]:
    if not values:
        return fallback_med, float(np.log(max(fallback_med, RATIO_EPS))), LOG_RATIO_MAD_FLOOR
    arr = np.asarray(values, dtype=float)
    raw_med = float(np.median(arr))
    logs = np.log(np.maximum(arr, RATIO_EPS))
    log_med = float(np.median(logs))
    mad = float(np.median(np.abs(logs - log_med)))
    return raw_med, log_med, max(mad, LOG_RATIO_MAD_FLOOR)


def _robust_z(val: float, log_med: float, log_mad: float) -> float:
    return float(0.6745 * (np.log(max(val, RATIO_EPS)) - log_med) / max(log_mad, LOG_RATIO_MAD_FLOOR))


def compute_peer_statistics(
    creator_candidates: list[dict[str, Any]],
    min_peer_group_size: int = MIN_PEER_GROUP_SIZE,
) -> tuple[PeerGroupSummary, dict[str, PeerGroupSummary]]:
    """Compute point-in-time cohort and category-peer robust reference distributions."""
    global_likes: list[float] = []
    global_comms: list[float] = []
    by_cat_likes: dict[str, list[float]] = {}
    by_cat_comms: dict[str, list[float]] = {}
    by_cat_counts: dict[str, int] = {}

    for item in creator_candidates:
        cat = str(item.get("primary_category", "Unknown"))
        by_cat_counts[cat] = by_cat_counts.get(cat, 0) + 1
        lr = _finite_float(item.get("hist_like_to_view_ratio"))
        if lr is not None and lr >= 0.0:
            global_likes.append(lr)
            by_cat_likes.setdefault(cat, []).append(lr)
        cr = _finite_float(item.get("hist_comment_to_view_ratio"))
        if cr is not None and cr >= 0.0:
            global_comms.append(cr)
            by_cat_comms.setdefault(cat, []).append(cr)

    g_like_med, g_like_lmed, g_like_mad = _fit_log_robust_stats(global_likes, 0.03)
    g_comm_med, g_comm_lmed, g_comm_mad = _fit_log_robust_stats(global_comms, 0.002)
    global_ref = PeerGroupSummary(
        scope=f"global_cohort (N={len(creator_candidates)})",
        sample_size=len(creator_candidates),
        like_median=g_like_med,
        like_log_median=g_like_lmed,
        like_log_mad=g_like_mad,
        comment_median=g_comm_med,
        comment_log_median=g_comm_lmed,
        comment_log_mad=g_comm_mad,
    )

    peer_map: dict[str, PeerGroupSummary] = {}
    for cat, n_cat in by_cat_counts.items():
        c_likes = by_cat_likes.get(cat, [])
        c_comms = by_cat_comms.get(cat, [])
        if n_cat >= min_peer_group_size and len(c_likes) >= min_peer_group_size and len(c_comms) >= min_peer_group_size:
            lm, llm, lmad = _fit_log_robust_stats(c_likes, g_like_med)
            cm, clm, cmad = _fit_log_robust_stats(c_comms, g_comm_med)
            peer_map[cat] = PeerGroupSummary(
                scope=f"category_peer ({cat}, N={n_cat})",
                sample_size=n_cat,
                like_median=lm,
                like_log_median=llm,
                like_log_mad=lmad,
                comment_median=cm,
                comment_log_median=clm,
                comment_log_mad=cmad,
            )
        else:
            peer_map[cat] = PeerGroupSummary(
                scope=f"global_cohort_fallback ({cat} peer N={n_cat} < {min_peer_group_size})",
                sample_size=global_ref.sample_size,
                like_median=global_ref.like_median,
                like_log_median=global_ref.like_log_median,
                like_log_mad=global_ref.like_log_mad,
                comment_median=global_ref.comment_median,
                comment_log_median=global_ref.comment_log_median,
                comment_log_mad=global_ref.comment_log_mad,
            )

    return global_ref, peer_map


def _build_signal(
    signal_name: str,
    observed_value: Any,
    reference_value: Any,
    reference_scope: str,
    severity: str,
    explanation: str,
    confidence_strength: str,
    impact: str,
) -> dict[str, Any]:
    return {
        "signal_name": signal_name,
        "observed_value": observed_value,
        "reference_value": reference_value,
        "reference_scope": reference_scope,
        "severity": severity,
        "explanation": explanation,
        "confidence_strength": confidence_strength,
        "impact": impact,
    }


def _assess_content_suitability(
    item: dict[str, Any],
    brief: ParsedBrief,
    is_excluded_by_manager: bool,
    is_required_by_manager: bool,
) -> tuple[str, float, list[str], list[str], bool]:
    """Classify content suitability strictly from available metadata & brief constraints."""
    primary_cat = str(item.get("primary_category", "Unknown"))
    avail_cats_raw = str(item.get("available_categories", primary_cat))
    avail_cats = {x.strip() for x in avail_cats_raw.split("|") if x.strip()}
    avail_lower = {x.lower() for x in avail_cats}
    prior_posts = int(item.get("prior_post_count", 0) or 0)

    cat_share = _finite_float(item.get("hist_primary_category_share"))
    unique_cats = _finite_float(item.get("hist_unique_categories_count"))
    mean_title_len = _finite_float(item.get("prev_mean_title_len"))
    mean_tag_count = _finite_float(item.get("prev_mean_tag_count"))
    has_desc_rate = _finite_float(item.get("prev_has_description_rate"))

    raw_titles = item.get("sample_titles")
    raw_tags = item.get("sample_tags")
    has_raw_text = bool(raw_titles or raw_tags)

    target_cats = {c.lower() for c in brief.target_categories}
    excluded_topics = {c.lower() for c in getattr(brief, "excluded_topics", [])}
    brand_constraints = set(getattr(brief, "brand_constraints", []))

    evidence: list[str] = [
        f"Historical primary category: '{primary_cat}'"
        + (f" ({cat_share * 100:.0f}% of prior posts)" if cat_share is not None else "")
        + (
            f" across {int(unique_cats)} category/categories ({', '.join(sorted(avail_cats))})"
            if len(avail_cats) > 1 or unique_cats is not None
            else ""
        )
        + "."
    ]
    if mean_title_len is not None or mean_tag_count is not None:
        evidence.append(
            "Snapshot structural metadata only: "
            f"mean title length={mean_title_len:.1f} chars"
            if mean_title_len is not None
            else "Snapshot structural metadata: title length unavailable"
            + (f", mean tag count={mean_tag_count:.1f}" if mean_tag_count is not None else "")
            + (f", description rate={has_desc_rate * 100:.0f}%." if has_desc_rate is not None else ".")
        )
    if has_raw_text:
        evidence.append("Supplied text metadata strings inspected for keyword exclusions only (no full video inspection).")

    missing_metadata: list[str] = [
        "Full video audio/visual frames, sponsorship history, and spoken content are not present in trending datasets."
    ]
    if not has_raw_text:
        missing_metadata.append(
            "Raw video title and tag strings are omitted from compact history snapshots; semantic suitability beyond category taxonomy cannot be verified."
        )
    if mean_tag_count is not None and mean_tag_count == 0.0:
        missing_metadata.append("Creator historical posts averaged 0 tags.")

    # Explicit hard conflict checks
    if is_excluded_by_manager:
        evidence.append("Excluded explicitly by campaign manager instruction.")
        return "conflict_with_explicit_constraints", 0.0, evidence, missing_metadata, True

    if prior_posts < 1:
        evidence.append("Insufficient historical metadata: 0 prior observed posts.")
        return "insufficient_information", 0.0, evidence, missing_metadata, False

    if not is_required_by_manager and primary_cat.lower() in excluded_topics:
        evidence.append(
            f"Conflict: primary category '{primary_cat}' matches excluded topic constraint ({brief.excluded_topics})."
        )
        return "conflict_with_explicit_constraints", 0.0, evidence, missing_metadata, True

    if (
        not is_required_by_manager
        and "avoid_controversial_news" in brand_constraints
        and primary_cat.lower() == "news & politics"
    ):
        evidence.append(
            "Conflict: 'News & Politics' primary category conflicts with brief's avoid-controversial/non-political constraint."
        )
        return "conflict_with_explicit_constraints", 0.15, evidence, missing_metadata, True

    # Optional explicit excluded keyword match when caller supplies raw text strings
    if has_raw_text and not is_required_by_manager and excluded_topics:
        blob = f"{raw_titles or ''} {raw_tags or ''}".lower()
        for ex in excluded_topics:
            if ex in blob:
                evidence.append(f"Conflict: supplied metadata text references excluded topic '{ex}'.")
                return "conflict_with_explicit_constraints", 0.15, evidence, missing_metadata, True

    if target_cats:
        if primary_cat.lower() in target_cats:
            secondary_conflict = bool(avail_lower & excluded_topics)
            share_val = cat_share if cat_share is not None else 0.75
            if secondary_conflict:
                evidence.append(
                    f"Secondary category history overlaps excluded topic ({sorted(avail_lower & excluded_topics)}), capping fit."
                )
                return "potential_fit", 0.68, evidence, missing_metadata, False
            if share_val >= 0.70 and prior_posts >= 2:
                evidence.append(
                    f"Primary category matches brief targets {brief.target_categories} with strong category consistency."
                )
                return "strong_fit", 1.0, evidence, missing_metadata, False
            evidence.append(
                f"Primary category matches brief targets {brief.target_categories}, though historical focus spans multiple categories."
            )
            return "potential_fit", 0.85, evidence, missing_metadata, False

        if avail_lower & target_cats:
            evidence.append(
                f"Secondary category overlap with brief targets {brief.target_categories}; primary focus is '{primary_cat}'."
            )
            return "potential_fit", 0.72, evidence, missing_metadata, False

        if not is_required_by_manager:
            evidence.append(
                f"No category overlap between '{primary_cat}' ({sorted(avail_cats)}) and requested {brief.target_categories}."
            )
            return "conflict_with_explicit_constraints", 0.35, evidence, missing_metadata, True

        evidence.append(
            f"Retained per manager requirement despite category mismatch ({primary_cat} vs {brief.target_categories})."
        )
        return "weak_fit", 0.45, evidence, missing_metadata, False

    # Open brief (no narrow target categories requested)
    if primary_cat in ("Unknown", "Category 29"):
        evidence.append("Ambiguous or sparsely labeled YouTube category ID; suitability cannot be confirmed.")
        return "insufficient_information", 0.65, evidence, missing_metadata, False

    if prior_posts < 2:
        evidence.append("Only 1 prior post observed; category consistency is provisional.")
        return "insufficient_information", 0.72, evidence, missing_metadata, False

    if avail_lower & excluded_topics:
        evidence.append("Secondary historical category touches an excluded topic constraint.")
        return "weak_fit", 0.55, evidence, missing_metadata, False

    evidence.append("Open campaign brief (no narrow category constraint) with no category conflicts.")
    return "potential_fit", 0.80, evidence, missing_metadata, False


def audit_creator_record(
    item: dict[str, Any],
    brief: ParsedBrief,
    peer_summary: PeerGroupSummary,
) -> dict[str, Any]:
    """Audit one historical creator record for statistical trust and metadata suitability."""
    cid = str(item["creator_id"])
    primary_cat = str(item.get("primary_category", "Unknown"))
    prior_posts = int(item.get("prior_post_count", 0) or 0)
    prior_snaps = _finite_float(item.get("prior_snapshot_count"))

    excluded_set = {x.upper() for x in brief.excluded_creator_ids}
    required_set = {x.upper() for x in brief.required_creator_ids}
    is_excluded = cid.upper() in excluded_set
    is_required = cid.upper() in required_set

    suitability_cls, fit_score, suitability_ev, missing_meta, hard_conflict = _assess_content_suitability(
        item=item,
        brief=brief,
        is_excluded_by_manager=is_excluded,
        is_required_by_manager=is_required,
    )

    flags: list[str] = []
    audit_notes: list[str] = []
    anomaly_signals: list[dict[str, Any]] = []

    if is_excluded:
        flags.append("hard_exclusion_by_manager")
        audit_notes.append("Explicitly excluded by campaign manager.")
        return {
            "creator_id": cid,
            "primary_category": primary_cat,
            "eligibility_status": "ineligible",
            "trust_classification": "explicit_conflict",
            "suitability_classification": suitability_cls,
            "campaign_fit_score": 0.0,
            "reliability_score": 0.0,
            "prior_post_count": prior_posts,
            "peer_reference_scope": peer_summary.scope,
            "flags": flags,
            "anomaly_signals": anomaly_signals,
            "audit_notes": audit_notes,
            "suitability_evidence": suitability_ev,
            "missing_metadata": missing_meta,
            "used_trained_ml_classifier": False,
        }

    if prior_posts < 1:
        flags.append("zero_prior_observations")
        audit_notes.append("Zero prior historical posts before forecast date; excluded from optimization.")
        return {
            "creator_id": cid,
            "primary_category": primary_cat,
            "eligibility_status": "ineligible",
            "trust_classification": "insufficient_evidence",
            "suitability_classification": "insufficient_information",
            "campaign_fit_score": 0.0,
            "reliability_score": 0.0,
            "prior_post_count": prior_posts,
            "peer_reference_scope": peer_summary.scope,
            "flags": flags,
            "anomaly_signals": anomaly_signals,
            "audit_notes": audit_notes,
            "suitability_evidence": suitability_ev,
            "missing_metadata": missing_meta,
            "used_trained_ml_classifier": False,
        }

    if hard_conflict and not is_required:
        flags.append("hard_category_or_constraint_conflict")
        audit_notes.append(suitability_ev[-1])
        return {
            "creator_id": cid,
            "primary_category": primary_cat,
            "eligibility_status": "ineligible",
            "trust_classification": "explicit_conflict",
            "suitability_classification": suitability_cls,
            "campaign_fit_score": round(fit_score, 4),
            "reliability_score": 0.25,
            "prior_post_count": prior_posts,
            "peer_reference_scope": peer_summary.scope,
            "flags": flags,
            "anomaly_signals": anomaly_signals,
            "audit_notes": audit_notes,
            "suitability_evidence": suitability_ev,
            "missing_metadata": missing_meta,
            "used_trained_ml_classifier": False,
        }

    like_ratio = _finite_float(item.get("hist_like_to_view_ratio"))
    comment_ratio = _finite_float(item.get("hist_comment_to_view_ratio"))
    cv_views = _finite_float(item.get("prev_5_cv_views"))
    prev5_med = _finite_float(item.get("prev_5_median_views"))
    all_med = _finite_float(item.get("prev_all_median_views"))
    prev5_mean = _finite_float(item.get("prev_5_mean_views"))

    # Data consistency invariants
    if (prior_snaps is not None and prior_snaps < prior_posts) or (
        prev5_med is not None and prev5_med < 0.0
    ):
        flags.append("observation_inconsistency")
        msg = (
            f"Historical record shows inconsistent counts/views (prior_posts={prior_posts}, "
            f"prior_snapshots={prior_snaps}, prev_5_median_views={prev5_med}); requires verification."
        )
        audit_notes.append(msg)
        anomaly_signals.append(
            _build_signal(
                signal_name="observation_consistency",
                observed_value={"prior_posts": prior_posts, "prior_snapshots": prior_snaps},
                reference_value="prior_snapshots >= prior_posts & non-negative views",
                reference_scope="record_invariant",
                severity="high",
                explanation=msg,
                confidence_strength="high",
                impact="review_recommended",
            )
        )

    strength = "high" if prior_posts >= 5 else ("moderate" if prior_posts >= 2 else "limited")
    z_like: float | None = None
    z_comm: float | None = None

    # 1. Like-to-view robust peer check (plus absolute guardrail for small peer batches)
    if like_ratio is not None:
        z_like = _robust_z(like_ratio, peer_summary.like_log_median, peer_summary.like_log_mad)
        small_pool_abs = like_ratio > max(0.15, peer_summary.like_median * 3.5) or like_ratio < max(
            0.0005, peer_summary.like_median * 0.10
        )
        if abs(z_like) >= LIKE_Z_THRESHOLD or small_pool_abs:
            direction = "elevated" if (z_like > 0 or like_ratio > peer_summary.like_median) else "unusually low"
            flags.append("statistical_like_ratio_outlier")
            msg = (
                f"Like-to-view ratio ({like_ratio:.4f}) is {direction} (robust Z={z_like:+.2f}) vs. "
                f"peer median ({peer_summary.like_median:.4f} in {peer_summary.scope}); flagged for review "
                "(does not prove manipulation)."
            )
            audit_notes.append(msg)
            anomaly_signals.append(
                _build_signal(
                    signal_name="hist_like_to_view_ratio",
                    observed_value=round(like_ratio, 5),
                    reference_value=round(peer_summary.like_median, 5),
                    reference_scope=peer_summary.scope,
                    severity="high" if abs(z_like) >= 4.5 else "moderate",
                    explanation=msg,
                    confidence_strength=strength,
                    impact="review_recommended",
                )
            )

    # 2. Comment-to-view robust peer check
    if comment_ratio is not None:
        z_comm = _robust_z(comment_ratio, peer_summary.comment_log_median, peer_summary.comment_log_mad)
        small_pool_abs_c = comment_ratio > max(0.025, peer_summary.comment_median * 4.5)
        if z_comm >= COMM_HIGH_Z_THRESHOLD or z_comm <= COMM_LOW_Z_THRESHOLD or small_pool_abs_c:
            direction = "elevated" if (z_comm > 0 or comment_ratio > peer_summary.comment_median) else "unusually low"
            flags.append("statistical_comment_ratio_outlier")
            msg = (
                f"Comment-to-view ratio ({comment_ratio:.4f}) is {direction} (robust Z={z_comm:+.2f}) vs. "
                f"peer median ({peer_summary.comment_median:.4f} in {peer_summary.scope}); flagged for review "
                "(not proof of inauthentic activity)."
            )
            audit_notes.append(msg)
            anomaly_signals.append(
                _build_signal(
                    signal_name="hist_comment_to_view_ratio",
                    observed_value=round(comment_ratio, 5),
                    reference_value=round(peer_summary.comment_median, 5),
                    reference_scope=peer_summary.scope,
                    severity="high" if abs(z_comm) >= 4.5 else "moderate",
                    explanation=msg,
                    confidence_strength=strength,
                    impact="review_recommended",
                )
            )

    # 3. Engagement decoupling between likes and comments
    if z_like is not None and z_comm is not None and abs(z_like - z_comm) >= DECOUPLE_Z_THRESHOLD:
        flags.append("engagement_ratio_decoupling")
        msg = (
            f"Like and comment peer Z-scores diverge sharply (z_like={z_like:+.2f}, z_comm={z_comm:+.2f}); "
            "warrants manual content context check (not proof of manipulation)."
        )
        audit_notes.append(msg)
        anomaly_signals.append(
            _build_signal(
                signal_name="engagement_ratio_decoupling",
                observed_value=round(abs(z_like - z_comm), 2),
                reference_value=f"|z_like - z_comm| < {DECOUPLE_Z_THRESHOLD}",
                reference_scope=peer_summary.scope,
                severity="moderate",
                explanation=msg,
                confidence_strength=strength,
                impact="review_recommended",
            )
        )

    # 4. Creator-relative view distribution shift (recent 5 vs full prior history)
    if (
        prior_posts >= 5
        and prev5_med is not None
        and all_med is not None
        and all_med > 0.0
    ):
        shift_ratio = prev5_med / all_med
        if shift_ratio >= VIEW_SHIFT_SURGE_RATIO or shift_ratio <= VIEW_SHIFT_DROP_RATIO:
            kind = "surge" if shift_ratio >= VIEW_SHIFT_SURGE_RATIO else "drop"
            flags.append("abrupt_creator_view_shift")
            msg = (
                f"Recent 5-post median views ({prev5_med:,.0f}) show a sharp {kind} ({shift_ratio:.2f}x) vs. "
                f"creator's prior baseline ({all_med:,.0f}); flagged for campaign pacing review (not proof of manipulation)."
            )
            audit_notes.append(msg)
            anomaly_signals.append(
                _build_signal(
                    signal_name="creator_recent_view_shift",
                    observed_value=round(shift_ratio, 3),
                    reference_value=f"0.30x – 3.00x ({all_med:,.0f} views)",
                    reference_scope=f"creator_prior_history ({prior_posts} posts)",
                    severity="moderate",
                    explanation=msg,
                    confidence_strength="high",
                    impact="review_recommended",
                )
            )

    # 5. Historical performance variability
    if cv_views is not None and cv_views > EXTREME_CV_THRESHOLD:
        flags.append("extreme_historical_view_variability")
        msg = (
            f"Recent historical view CV is {cv_views:.2f} (> {EXTREME_CV_THRESHOLD:.2f}), indicating extreme "
            "hit-driven volatility; flagged for risk review (ordinary hit dispersion, not manipulation)."
        )
        audit_notes.append(msg)
        anomaly_signals.append(
            _build_signal(
                signal_name="historical_view_variability",
                observed_value=round(cv_views, 3),
                reference_value=f"CV <= {EXTREME_CV_THRESHOLD:.2f}",
                reference_scope=f"creator_prior_history ({prior_posts} posts)",
                severity="moderate",
                explanation=msg,
                confidence_strength=strength,
                impact="review_recommended",
            )
        )
    elif cv_views is not None and cv_views > MODERATE_CV_THRESHOLD:
        flags.append("high_ordinary_performance_variance")
        msg = f"Historical view CV is {cv_views:.2f}, reflecting wide ordinary hit-driven variation."
        audit_notes.append(msg)
        anomaly_signals.append(
            _build_signal(
                signal_name="historical_view_variability",
                observed_value=round(cv_views, 3),
                reference_value=f"CV <= {MODERATE_CV_THRESHOLD:.2f}",
                reference_scope=f"creator_prior_history ({prior_posts} posts)",
                severity="low",
                explanation=msg,
                confidence_strength=strength,
                impact="informational",
            )
        )
    elif prev5_med is not None and prev5_mean is not None and prev5_med > 0 and (prev5_mean / prev5_med) >= 2.5:
        flags.append("single_viral_outlier_skew")
        msg = (
            f"Recent 5-post mean ({prev5_mean:,.0f}) is {prev5_mean / prev5_med:.2f}x median ({prev5_med:,.0f}), "
            "indicating one viral outlier pulling the average."
        )
        audit_notes.append(msg)
        anomaly_signals.append(
            _build_signal(
                signal_name="mean_to_median_viral_skew",
                observed_value=round(prev5_mean / prev5_med, 2),
                reference_value="< 2.50x",
                reference_scope=f"creator_prior_history ({prior_posts} posts)",
                severity="low",
                explanation=msg,
                confidence_strength=strength,
                impact="informational",
            )
        )

    review_signals = [s for s in anomaly_signals if s["impact"] == "review_recommended"]
    review_required = len(review_signals) > 0

    depth_factor = min(1.0, prior_posts / 8.0)
    stability_factor = 1.0 / (1.0 + (cv_views if cv_views is not None else 0.75))
    anomaly_damp = 0.85 if review_required else 1.0
    reliability = float(
        np.clip((0.35 + 0.40 * depth_factor + 0.25 * stability_factor) * anomaly_damp, 0.25, 0.95)
    )

    if prior_posts == 1:
        status = "insufficient_evidence"
        trust_cls = "insufficient_evidence"
        flags.append("limited_single_post_history")
        audit_notes.append("Only 1 prior observed post; retained with reduced evidence weight (does not imply anomaly).")
        anomaly_signals.append(
            _build_signal(
                signal_name="historical_sample_depth",
                observed_value=prior_posts,
                reference_value=">= 2 prior posts",
                reference_scope="minimum_planning_history",
                severity="low",
                explanation="Single historical observation limits statistical trust assessment.",
                confidence_strength="limited",
                impact="insufficient_evidence",
            )
        )
    elif review_required:
        status = "review_required"
        trust_cls = "review_recommended"
    else:
        status = "eligible"
        trust_cls = "no_significant_anomaly"
        if not flags:
            flags.append("ordinary_variation_clear")

    return {
        "creator_id": cid,
        "primary_category": primary_cat,
        "eligibility_status": status,
        "trust_classification": trust_cls,
        "suitability_classification": suitability_cls,
        "campaign_fit_score": round(fit_score, 4),
        "reliability_score": round(reliability, 4),
        "prior_post_count": prior_posts,
        "peer_reference_scope": peer_summary.scope,
        "flags": flags,
        "anomaly_signals": anomaly_signals,
        "audit_notes": audit_notes,
        "suitability_evidence": suitability_ev,
        "missing_metadata": missing_meta,
        "used_trained_ml_classifier": False,
    }


def evaluate_auditor_real_cohort(processed_dir: Path | None = None) -> dict[str, Any]:
    """Audit the real active snapshot cohort (descriptive statistics only; zero ground-truth labels)."""
    from ml.feature_engineering import compute_effective_observation_time
    from ml.portfolio_backtest import (
        build_as_of_creator_features,
        load_serving_history_and_categories,
    )

    proc = processed_dir or (Path(__file__).resolve().parent.parent / "data" / "processed")
    if not (proc / "creator_history_snapshots.csv.gz").exists() and not (proc / "post_training_data.csv").exists():
        return {"available": False, "message": "Processed history dataset missing."}

    hist_df, cat_names, _ = load_serving_history_and_categories(proc)
    if "observed_at" in hist_df.columns:
        cutoff = compute_effective_observation_time(hist_df["observed_at"]).max()
    else:
        cutoff = pd.to_datetime(hist_df["target_observed_at"], utc=True).max()

    # Include >=1 prior post to measure genuine insufficient_evidence rate too
    all_recent = build_as_of_creator_features(
        hist_df, as_of_ts=cutoff, lookback_days=240, min_prior_posts=1, category_names=cat_names
    )
    brief = ParsedBrief(
        raw_brief="General Indian campaign audit check across eligible cohort.",
        objective="Descriptive cohort audit",
        target_categories=[],
        budget_inr=1_000_000.0,
    )
    global_ref, peer_map = compute_peer_statistics(all_recent)
    findings = [
        audit_creator_record(item, brief, peer_map.get(str(item.get("primary_category", "Unknown")), global_ref))
        for item in all_recent
    ]

    trust_counts: dict[str, int] = {}
    suitability_counts: dict[str, int] = {}
    signal_counts: dict[str, int] = {}
    fallback_creators = 0
    for f in findings:
        tc = str(f["trust_classification"])
        trust_counts[tc] = trust_counts.get(tc, 0) + 1
        sc = str(f["suitability_classification"])
        suitability_counts[sc] = suitability_counts.get(sc, 0) + 1
        if "fallback" in str(f["peer_reference_scope"]):
            fallback_creators += 1
        for sig in f["anomaly_signals"]:
            if sig["impact"] == "review_recommended":
                sname = str(sig["signal_name"])
                signal_counts[sname] = signal_counts.get(sname, 0) + 1

    total = len(findings)
    rev = trust_counts.get("review_recommended", 0)
    insuff = trust_counts.get("insufficient_evidence", 0)
    return {
        "available": True,
        "ground_truth_labels_available": False,
        "used_trained_ml_classifier": False,
        "cutoff_utc": cutoff.isoformat(),
        "cohort_evaluated_count": total,
        "min_peer_group_size": MIN_PEER_GROUP_SIZE,
        "global_cohort_reference": {
            "like_median": round(global_ref.like_median, 5),
            "comment_median": round(global_ref.comment_median, 5),
        },
        "peer_fallback_creator_count": fallback_creators,
        "trust_classification_counts": trust_counts,
        "suitability_classification_counts": suitability_counts,
        "review_signal_counts": signal_counts,
        "review_recommended_rate_pct": round((rev / total) * 100.0, 2) if total else 0.0,
        "insufficient_evidence_rate_pct": round((insuff / total) * 100.0, 2) if total else 0.0,
        "limitations": [
            "Zero ground-truth fraud, fake-engagement, or brand-safety labels exist in IN_youtube_trending_data.csv; real-world fraud precision/recall/F1 cannot be measured and are never fabricated.",
            "Content suitability inspects category taxonomy and structural snapshot metadata (title_len, tag_count, has_description) plus manager brief constraints; raw video audio/visuals and omitted title/tag strings are not stored in compact production history snapshots.",
            "Statistical anomaly detection flags peer-relative and creator-relative outliers as non-accusatory review warnings, not proof of manipulation.",
        ],
    }
