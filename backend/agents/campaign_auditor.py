"""Campaign Auditor specialist agent.

Audits candidate creators using historical data strictly prior to forecast cutoff.
Explicitly distinguishes:
1. Hard brand/category incompatibility.
2. Statistical anomalies requiring human review (NEVER claiming manipulation).
3. Insufficient evidence (<2 prior posts).
4. Ordinary historical performance variation.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from schemas import AgentReport, ParsedBrief


class CampaignAuditorAgent:
    """Independently audits creator suitability, statistical anomalies, and evidence sufficiency."""

    def analyze(
        self,
        brief: ParsedBrief,
        creator_candidates: list[dict[str, Any]],
    ) -> AgentReport:
        if not creator_candidates:
            return AgentReport(
                agent_name="Campaign Auditor",
                summary="No candidate creators supplied for audit.",
                findings=[],
                evidence=[],
                confidence=0.0,
                limitations=["Candidate pool was empty."],
            )

        # Compute cohort-wide engagement ratio medians for statistical anomaly comparison
        like_ratios = [
            float(c["hist_like_to_view_ratio"])
            for c in creator_candidates
            if c.get("hist_like_to_view_ratio") is not None
            and not np.isnan(float(c["hist_like_to_view_ratio"]))
        ]
        comment_ratios = [
            float(c["hist_comment_to_view_ratio"])
            for c in creator_candidates
            if c.get("hist_comment_to_view_ratio") is not None
            and not np.isnan(float(c["hist_comment_to_view_ratio"]))
        ]
        cohort_med_like = float(np.median(like_ratios)) if like_ratios else 0.03
        cohort_med_comment = float(np.median(comment_ratios)) if comment_ratios else 0.002

        target_cats = {c.lower() for c in brief.target_categories}
        excluded_set = {cid.upper() for cid in brief.excluded_creator_ids}
        required_set = {cid.upper() for cid in brief.required_creator_ids}

        findings: list[dict[str, Any]] = []
        counts = {"eligible": 0, "review_required": 0, "insufficient_evidence": 0, "ineligible": 0}

        for item in creator_candidates:
            cid = str(item["creator_id"])
            primary_cat = str(item.get("primary_category", "Unknown"))
            avail_cats_raw = str(item.get("available_categories", primary_cat))
            avail_cats = {x.strip().lower() for x in avail_cats_raw.split("|") if x.strip()}
            prior_posts = int(item.get("prior_post_count", 0) or 0)

            like_ratio = item.get("hist_like_to_view_ratio")
            comment_ratio = item.get("hist_comment_to_view_ratio")
            cv_views = item.get("prev_5_cv_views")

            flags: list[str] = []
            audit_notes: list[str] = []

            # 1. Hard brand incompatibility / manager exclusion
            if cid.upper() in excluded_set:
                status = "ineligible"
                flags.append("hard_exclusion_by_manager")
                audit_notes.append("Explicitly excluded by campaign manager.")
                reliability = 0.0
                fit_score = 0.0
            elif prior_posts < 1:
                status = "ineligible"
                flags.append("zero_prior_observations")
                audit_notes.append("Zero prior historical posts before forecast date; rejected from optimization.")
                reliability = 0.0
                fit_score = 0.0
            else:
                # Category fit score
                if not target_cats:
                    fit_score = 0.80
                elif primary_cat.lower() in target_cats:
                    fit_score = 1.0
                elif avail_cats & target_cats:
                    fit_score = 0.72
                else:
                    fit_score = 0.35

                # Enforce hard incompatibility if narrow category specified & zero category overlap (unless required)
                if target_cats and fit_score <= 0.35 and cid.upper() not in required_set:
                    status = "ineligible"
                    flags.append("hard_category_incompatibility")
                    audit_notes.append(
                        f"Creator category '{primary_cat}' does not overlap requested categories {brief.target_categories}."
                    )
                    reliability = 0.25
                else:
                    # 2. Check statistical engagement anomalies (never claiming manipulation!)
                    anomaly_detected = False
                    if like_ratio is not None and not np.isnan(float(like_ratio)):
                        lr = float(like_ratio)
                        if lr > max(0.15, cohort_med_like * 3.5) or lr < max(0.0005, cohort_med_like * 0.10):
                            anomaly_detected = True
                            flags.append("statistical_like_ratio_outlier")
                            audit_notes.append(
                                f"Like-to-view ratio ({lr:.4f}) is a statistical outlier vs. cohort median ({cohort_med_like:.4f}); flagged for human review (does not prove manipulation)."
                            )
                    if comment_ratio is not None and not np.isnan(float(comment_ratio)):
                        cr = float(comment_ratio)
                        if cr > max(0.025, cohort_med_comment * 4.5):
                            anomaly_detected = True
                            flags.append("statistical_comment_ratio_outlier")
                            audit_notes.append(
                                f"Comment-to-view ratio ({cr:.4f}) is elevated vs. cohort median ({cohort_med_comment:.4f}); flagged for review (not proof of inauthentic activity)."
                            )

                    # 3. Check evidence sufficiency vs ordinary variation
                    cv_val = float(cv_views) if cv_views is not None and not np.isnan(float(cv_views)) else None
                    if cv_val is not None and cv_val > 1.2:
                        flags.append("high_ordinary_performance_variance")
                        audit_notes.append(
                            f"Historical view CV is {cv_val:.2f}, reflecting wide ordinary hit-driven variation."
                        )

                    # Reliability score in [0.25, 0.95]
                    depth_factor = min(1.0, prior_posts / 8.0)
                    stability_factor = 1.0 / (1.0 + (cv_val if cv_val is not None else 0.75))
                    anomaly_damp = 0.85 if anomaly_detected else 1.0
                    reliability = float(
                        np.clip((0.35 + 0.40 * depth_factor + 0.25 * stability_factor) * anomaly_damp, 0.25, 0.95)
                    )

                    if prior_posts == 1:
                        status = "insufficient_evidence"
                        flags.append("limited_single_post_history")
                        audit_notes.append("Only 1 prior observed post; retained with reduced evidence weight.")
                    elif anomaly_detected:
                        status = "review_required"
                    else:
                        status = "eligible"
                        if not flags:
                            flags.append("ordinary_variation_clear")

            counts[status] += 1
            findings.append(
                {
                    "creator_id": cid,
                    "primary_category": primary_cat,
                    "eligibility_status": status,
                    "campaign_fit_score": round(fit_score, 4),
                    "reliability_score": round(reliability, 4),
                    "prior_post_count": prior_posts,
                    "flags": flags,
                    "audit_notes": audit_notes,
                }
            )

        confidence = min(0.90, max(0.45, 0.55 + 0.30 * (counts["eligible"] / max(len(findings), 1))))
        return AgentReport(
            agent_name="Campaign Auditor",
            summary=(
                f"Audited {len(findings)} creators: {counts['eligible']} eligible, "
                f"{counts['review_required']} review_required, "
                f"{counts['insufficient_evidence']} insufficient_evidence, "
                f"{counts['ineligible']} ineligible."
            ),
            findings=findings,
            evidence=[
                f"Cohort reference medians: like/view={cohort_med_like:.4f}, comment/view={cohort_med_comment:.4f}.",
                f"Eligibility breakdown: {counts}.",
            ],
            confidence=round(confidence, 3),
            limitations=[
                "Engagement ratio outliers indicate statistical divergence from trending peers, never proof of manipulation.",
                "Audit reflects historical trending posts only, not brand-safety inspection of full video audio/visuals.",
            ],
        )
