"""Trend Scout specialist agent.

Forecasts near-term weekly YouTube category trajectory strictly from completed weeks in
`weekly_topic_data.csv` prior to or at the campaign's as-of timestamp (zero future leakage).
Explicitly distinguishes 15 YouTube India Trending content categories from open-ended
semantic topics, quantifies sparse/insufficient categories honestly, and emits structured
+1w..+4w forecasts with empirical walk-forward uncertainty intervals.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ml.trend_forecasting import DEFAULT_HORIZON_WEEKS, forecast_category_series
from schemas import AgentReport, ParsedBrief


class TrendScoutAgent:
    """Computes strictly causal category growth, +1..4w forecasts, and bounded trend signals."""

    def __init__(self, weekly_topic_csv: Path | None = None) -> None:
        self.weekly_topic_csv = weekly_topic_csv or (
            Path(__file__).resolve().parent.parent / "data" / "processed" / "weekly_topic_data.csv"
        )

    def analyze(
        self,
        brief: ParsedBrief,
        as_of_utc: str | pd.Timestamp | None = None,
        horizon_weeks: int = DEFAULT_HORIZON_WEEKS,
    ) -> AgentReport:
        if not self.weekly_topic_csv.exists():
            return AgentReport(
                agent_name="Trend Scout",
                summary="Weekly category time-series dataset missing; neutral 0.50 trend score fallback applied.",
                findings=[],
                evidence=[],
                confidence=0.0,
                limitations=[f"Missing file: {self.weekly_topic_csv}"],
            )

        df = pd.read_csv(self.weekly_topic_csv)
        if df.empty:
            return AgentReport(
                agent_name="Trend Scout",
                summary="Weekly category time-series dataset empty; neutral 0.50 trend score fallback applied.",
                findings=[],
                evidence=[],
                confidence=0.0,
                limitations=["Weekly category dataset contains zero rows."],
            )

        df["week_dt"] = pd.to_datetime(df["week_start_utc"], utc=True)
        df["week_end_dt"] = df["week_dt"] + pd.Timedelta(days=7)

        if as_of_utc is not None:
            cutoff = pd.Timestamp(as_of_utc)
            if cutoff.tzinfo is None:
                cutoff = cutoff.tz_localize("UTC")
            # Strictly include only completed 7-day weeks ending on or before cutoff
            df = df.loc[df["week_end_dt"] <= cutoff].copy()

        if df.empty:
            return AgentReport(
                agent_name="Trend Scout",
                summary="No completed weekly category observations precede the as-of cutoff; neutral fallback applied.",
                findings=[],
                evidence=[],
                confidence=0.0,
                limitations=["No completed weekly observations precede the requested as-of date."],
            )

        earliest_week = df["week_dt"].min()
        last_completed_week = df["week_dt"].max()

        findings: list[dict[str, Any]] = []
        for cat_name, grp in df.groupby("category_name", sort=True):
            grp_sorted = grp.sort_values("week_dt")
            fc = forecast_category_series(
                grp_sorted=grp_sorted,
                cat_name=str(cat_name),
                last_completed_week=last_completed_week,
                earliest_week=earliest_week,
                horizon_weeks=horizon_weeks,
            )
            findings.append(
                {
                    "topic": fc.category_name,
                    "category_name": fc.category_name,
                    "category_id": fc.category_id,
                    "topic_kind": "youtube_content_category",
                    "historical_growth_pct": fc.historical_growth_pct,
                    "estimated_growth_pct": fc.estimated_growth_pct,
                    "volume_growth_pct": fc.volume_growth_pct,
                    "momentum_score": fc.momentum_score,
                    "momentum_direction": fc.trend_classification,
                    "trend_classification": fc.trend_classification,
                    "recent_4w_median_views": fc.recent_4w_median_views,
                    "prior_8w_median_views": fc.prior_8w_median_views,
                    "forecast_horizon_weeks": fc.forecast_horizon_weeks,
                    "forecast_median_views": fc.forecast_median_views,
                    "forecast_low_views": fc.forecast_low_views,
                    "forecast_high_views": fc.forecast_high_views,
                    "predicted_future_views_weekly": fc.predicted_future_views_weekly,
                    "predicted_future_videos_weekly": fc.predicted_future_videos_weekly,
                    "uncertainty_rel_width": fc.uncertainty_rel_width,
                    "evidence_count": fc.historical_observations_used,
                    "historical_observations_used": fc.historical_observations_used,
                    "calendar_weeks_span": fc.calendar_weeks_span,
                    "recent_12w_observed": fc.recent_12w_observed,
                    "confidence": fc.confidence,
                    "evaluation_status": fc.evaluation_status,
                    "data_provenance": fc.data_provenance,
                }
            )

        findings.sort(key=lambda r: (-r["momentum_score"], -r["historical_observations_used"], r["topic"]))
        target_cats = set(brief.target_categories)
        highlighted = (
            [f for f in findings if f["topic"] in target_cats]
            if target_cats
            else findings[:3]
        )
        if not highlighted:
            highlighted = findings[:3]

        sufficient_cnt = sum(1 for f in findings if f["trend_classification"] != "insufficient_evidence")
        sparse_cats = [f["topic"] for f in findings if f["trend_classification"] == "insufficient_evidence"]

        evidence = [
            (
                f"Forecasted {len(findings)} YouTube content categories ({sufficient_cnt} with sufficient "
                f"cadence; {len(sparse_cats)} insufficient_evidence) over a +{horizon_weeks}w horizon "
                f"using causal Log1p EWMA up to completed week {last_completed_week.date().isoformat()} UTC."
            ),
            *[
                (
                    f"{f['topic']}: {f['trend_classification']} (est {f['estimated_growth_pct']:+.1f}%, "
                    f"+{f['forecast_horizon_weeks']}w forecast {f['forecast_median_views']:,.0f} views "
                    f"[{f['forecast_low_views']:,.0f}–{f['forecast_high_views']:,.0f}], "
                    f"score {f['momentum_score']:.2f}, {f['evidence_count']}w)."
                )
                for f in highlighted[:4]
            ],
        ]

        avg_conf = sum(f["confidence"] for f in highlighted) / max(len(highlighted), 1)
        top_sufficient = next(
            (f for f in findings if f["trend_classification"] != "insufficient_evidence"),
            findings[0],
        )

        return AgentReport(
            agent_name="Trend Scout",
            summary=(
                f"Causal Log1p EWMA +{horizon_weeks}w forecast across {len(findings)} YouTube India "
                f"categories up to {last_completed_week.date().isoformat()} UTC; highest momentum: "
                f"{top_sufficient['topic']} ({top_sufficient['trend_classification']}, "
                f"{top_sufficient['estimated_growth_pct']:+.1f}%, score {top_sufficient['momentum_score']:.2f})."
            ),
            findings=findings,
            evidence=evidence,
            confidence=round(float(avg_conf), 3),
            limitations=[
                "Topics correspond to 15 YouTube India Trending content categories, not granular keyword/sub-niche semantics.",
                (
                    f"Categories marked insufficient_evidence ({', '.join(sparse_cats) or 'none'}) receive a neutral "
                    "0.50 score (1.00x trend multiplier) so sparse series never inflate or penalize creators."
                ),
                "Forecast intervals derive from causal historical walk-forward residuals on trending-chart snapshots.",
            ],
        )
