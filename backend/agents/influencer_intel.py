"""Influencer Intel specialist agent.

Produces creator-level near-seven-day performance intervals and deterministic
evidence-backed explanations from the trained CatBoost quantile models.
Never fabricates predictions when artifacts are missing or inputs are invalid.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.predictor import (
    InvalidPredictionInputError,
    ModelNotReadyError,
    QuantilePredictor,
)
from schemas import AgentReport, ParsedBrief

TARGET_DEFINITION = "near-seven-day observed views (5.0-9.0 days post-publication)"


class InfluencerIntelAgent:
    """Evaluates creator performance distributions using trained CatBoost quantile models."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or (
            Path(__file__).resolve().parent.parent / "artifacts"
        )
        self.predictor = QuantilePredictor(self.artifacts_dir)

    def _top_feature_names(self, limit: int = 5) -> list[str]:
        fi_path = self.artifacts_dir / "feature_importance.json"
        if not fi_path.exists():
            return []
        rows = json.loads(fi_path.read_text(encoding="utf-8"))
        return [str(r["feature_name"]) for r in rows[:limit]]

    def analyze(self, brief: ParsedBrief, creator_features: list[dict[str, Any]]) -> AgentReport:
        """Score candidate creators using loaded CatBoost P10/P50/P90 CQR models."""
        if not self.predictor.is_ready():
            missing = self.predictor.missing_artifacts()
            raise ModelNotReadyError(
                f"Influencer Intel cannot run; missing model artifacts: {', '.join(missing)}"
            )

        if not creator_features:
            return AgentReport(
                agent_name="Influencer Intel",
                summary="No eligible candidate creator records supplied for prediction.",
                findings=[],
                evidence=[],
                confidence=0.0,
                limitations=["Candidate creator feature list was empty."],
            )

        valid_inputs: list[dict[str, Any]] = []
        rejected: list[dict[str, str]] = []
        for item in creator_features:
            cid = str(item.get("creator_id", "unknown"))
            prior_posts = item.get("prior_post_count")
            if prior_posts is None or int(prior_posts) < 1:
                rejected.append(
                    {
                        "creator_id": cid,
                        "reason": "Unsupported cold-start creator: fewer than 1 prior observed post.",
                    }
                )
                continue
            valid_inputs.append(item)

        if not valid_inputs:
            return AgentReport(
                agent_name="Influencer Intel",
                summary=(
                    f"Rejected all {len(rejected)} candidate creators due to insufficient prior "
                    "historical observations."
                ),
                findings=[{"rejected_creators": rejected}],
                evidence=["Policy requires >= 1 prior observed post for creator-level scoring."],
                confidence=0.25,
                limitations=[
                    "All supplied creators lacked prior observed post history.",
                ],
            )

        try:
            raw_preds = self.predictor.predict(valid_inputs)
        except InvalidPredictionInputError as exc:
            raise InvalidPredictionInputError(
                f"Influencer Intel rejected invalid prediction features: {exc}"
            ) from exc

        top_features = self._top_feature_names(limit=5)
        findings: list[dict[str, Any]] = []
        for feat_row, pred in zip(valid_inputs, raw_preds, strict=True):
            low = float(pred["predicted_views_low"])
            med = float(pred["predicted_views_median"])
            high = float(pred["predicted_views_high"])
            hist_base = pred["historical_baseline"]
            prior_count = int(pred["prior_post_count"])

            spread = max(0.0, high - low)
            rel_spread = spread / max(med, 1.0)

            evidence_lines = [
                f"Based on {prior_count} causal prior observed trending post(s) before forecast time.",
                f"CatBoost calibrated P50 estimate: {med:,.0f} near-7-day views (P10-P90 interval: {low:,.0f}-{high:,.0f}).",
            ]
            if hist_base is not None:
                delta_pct = ((med - hist_base) / max(hist_base, 1.0)) * 100.0
                evidence_lines.append(
                    f"Historical 5-post median baseline is {hist_base:,.0f} views ({delta_pct:+.1f}% vs. model median)."
                )
            if top_features:
                evidence_lines.append(
                    f"Global model top drivers: {', '.join(top_features)}."
                )

            uncertainty_notes = [
                f"CQR interval width is {spread:,.0f} views ({rel_spread:.2f}x median).",
                "Target reflects trending-cohort near-seven-day views (5-9d window), not non-trending baseline uploads.",
            ]
            if prior_count < 3:
                uncertainty_notes.append(
                    f"Limited history warning: only {prior_count} prior post(s) available; reliability is lower."
                )

            findings.append(
                {
                    "creator_id": pred["creator_id"],
                    "predicted_views_low": low,
                    "predicted_views_median": med,
                    "predicted_views_high": high,
                    "historical_baseline": hist_base,
                    "prior_post_count": prior_count,
                    "target_definition": TARGET_DEFINITION,
                    "model_version": pred["model_version"],
                    "prediction_evidence": evidence_lines,
                    "uncertainty_notes": uncertainty_notes,
                    "risk_tolerance_context": brief.risk_tolerance,
                }
            )

        avg_prior = sum(f["prior_post_count"] for f in findings) / len(findings)
        confidence = min(0.88, max(0.40, 0.45 + 0.05 * min(avg_prior, 8.0)))

        return AgentReport(
            agent_name="Influencer Intel",
            summary=(
                f"Scored {len(findings)} creator(s) with trained CatBoost quantile models "
                f"({self.predictor.model_version}); rejected {len(rejected)} insufficient-history creator(s)."
            ),
            findings=findings,
            evidence=[
                f"Model version: {self.predictor.model_version}",
                f"Evaluated {len(findings)} supported creators; excluded {len(rejected)} cold-start creators.",
                f"Mean causal prior posts across scored creators: {avg_prior:.1f}.",
            ],
            confidence=round(confidence, 3),
            limitations=[
                "Predictions are calibrated on historical India trending posts (through 2024-04-15) and reflect trending-post outcomes.",
                "Creator sponsorship prices are not predicted by this model.",
            ],
        )
