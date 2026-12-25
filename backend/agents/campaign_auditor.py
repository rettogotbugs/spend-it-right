"""Campaign Auditor specialist agent.

Performs deterministic, point-in-time statistical trust auditing and transparent
metadata-based content suitability classification strictly from historical pre-cutoff data.
Does NOT train a supervised fraud/safety classifier and NEVER accuses creators of manipulation.
"""
from __future__ import annotations

from typing import Any

from ml.creator_audit import (
    MIN_PEER_GROUP_SIZE,
    audit_creator_record,
    compute_peer_statistics,
)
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

        global_ref, peer_map = compute_peer_statistics(creator_candidates, MIN_PEER_GROUP_SIZE)

        findings: list[dict[str, Any]] = []
        counts = {"eligible": 0, "review_required": 0, "insufficient_evidence": 0, "ineligible": 0}
        trust_counts = {
            "no_significant_anomaly": 0,
            "review_recommended": 0,
            "insufficient_evidence": 0,
            "explicit_conflict": 0,
        }
        suitability_counts: dict[str, int] = {}
        peer_cat_used = 0
        peer_fallback_used = 0

        for item in creator_candidates:
            primary_cat = str(item.get("primary_category", "Unknown"))
            peer_summary = peer_map.get(primary_cat, global_ref)
            if "fallback" in peer_summary.scope:
                peer_fallback_used += 1
            else:
                peer_cat_used += 1

            rec = audit_creator_record(item=item, brief=brief, peer_summary=peer_summary)
            findings.append(rec)
            counts[rec["eligibility_status"]] += 1
            tc = str(rec["trust_classification"])
            trust_counts[tc] = trust_counts.get(tc, 0) + 1
            sc = str(rec["suitability_classification"])
            suitability_counts[sc] = suitability_counts.get(sc, 0) + 1

        confidence = min(0.90, max(0.45, 0.55 + 0.30 * (counts["eligible"] / max(len(findings), 1))))
        return AgentReport(
            agent_name="Campaign Auditor",
            summary=(
                f"Audited {len(findings)} creators on pre-cutoff snapshots (rule-based peer MAD/shift trust + "
                f"metadata suitability): {counts['eligible']} eligible, {counts['review_required']} review_required, "
                f"{counts['insufficient_evidence']} insufficient_evidence, {counts['ineligible']} ineligible."
            ),
            findings=findings,
            evidence=[
                (
                    f"Global cohort reference medians: like/view={global_ref.like_median:.4f}, "
                    f"comment/view={global_ref.comment_median:.4f} (category peers used for {peer_cat_used} creator(s); "
                    f"global fallback when peer N<{MIN_PEER_GROUP_SIZE} for {peer_fallback_used})."
                ),
                f"Trust breakdown: {trust_counts}.",
                f"Content suitability breakdown: {suitability_counts}.",
                "Zero trained fraud/safety ML classifiers used; ground-truth labels are absent in the Kaggle dataset.",
            ],
            confidence=round(confidence, 3),
            limitations=[
                "Engagement ratio, decoupling, and view-shift outliers are statistical review warnings vs. trending peers, never proof of manipulation or fraud.",
                "Content suitability inspects historical YouTube categories, structural snapshot metadata (title_len, tag_count, has_description), and explicit brief constraints; full video audio/visuals and omitted title/tag strings are not stored in compact history snapshots.",
                "Ground-truth labels for fake engagement or brand safety do not exist in IN_youtube_trending_data.csv.",
            ],
        )
