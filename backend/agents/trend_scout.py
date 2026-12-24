"""Trend Scout specialist agent.

Evaluates topic and category momentum strictly from weekly_topic_data.csv
prior to or at the campaign's as-of timestamp (zero future leakage).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schemas import AgentReport, ParsedBrief


class TrendScoutAgent:
    """Computes category growth, momentum, and forecast signals from weekly topic data."""

    def __init__(self, weekly_topic_csv: Path | None = None) -> None:
        self.weekly_topic_csv = weekly_topic_csv or (
            Path(__file__).resolve().parent.parent / "data" / "processed" / "weekly_topic_data.csv"
        )

    def analyze(
        self,
        brief: ParsedBrief,
        as_of_utc: str | pd.Timestamp | None = None,
    ) -> AgentReport:
        if not self.weekly_topic_csv.exists():
            return AgentReport(
                agent_name="Trend Scout",
                summary="Weekly topic dataset missing; cannot compute category momentum.",
                findings=[],
                evidence=[],
                confidence=0.0,
                limitations=[f"Missing file: {self.weekly_topic_csv}"],
            )

        df = pd.read_csv(self.weekly_topic_csv)
        df["week_dt"] = pd.to_datetime(df["week_start_utc"], utc=True)

        if as_of_utc is not None:
            cutoff = pd.Timestamp(as_of_utc)
            if cutoff.tzinfo is None:
                cutoff = cutoff.tz_localize("UTC")
            df = df.loc[df["week_dt"] <= cutoff].copy()

        if df.empty:
            return AgentReport(
                agent_name="Trend Scout",
                summary="No weekly topic observations available on or before the as-of cutoff.",
                findings=[],
                evidence=[],
                confidence=0.0,
                limitations=["No historical weekly observations precede the requested as-of date."],
            )

        latest_week = df["week_dt"].max()
        recent_start = latest_week - pd.Timedelta(weeks=3)
        baseline_start = latest_week - pd.Timedelta(weeks=11)

        findings: list[dict[str, Any]] = []
        for cat_name, grp in df.groupby("category_name", sort=True):
            grp_sorted = grp.sort_values("week_dt")
            recent = grp_sorted.loc[grp_sorted["week_dt"] >= recent_start]
            prior = grp_sorted.loc[
                (grp_sorted["week_dt"] >= baseline_start)
                & (grp_sorted["week_dt"] < recent_start)
            ]

            recent_med = float(recent["median_views"].median()) if not recent.empty else float(grp_sorted["median_views"].tail(4).median())
            prior_med = float(prior["median_views"].median()) if not prior.empty else recent_med
            growth_pct = ((recent_med - prior_med) / max(prior_med, 1.0)) * 100.0

            recent_vol = float(recent["unique_videos"].mean()) if not recent.empty else 0.0
            prior_vol = float(prior["unique_videos"].mean()) if not prior.empty else recent_vol
            vol_growth_pct = ((recent_vol - prior_vol) / max(prior_vol, 1.0)) * 100.0

            # Momentum score mapped cleanly to [0.1, 0.95] via smooth sigmoid-like clipping
            combined_signal = 0.65 * (growth_pct / 50.0) + 0.35 * (vol_growth_pct / 50.0)
            momentum_score = float(np.clip(0.5 + 0.25 * np.tanh(combined_signal), 0.15, 0.95))

            if growth_pct >= 10.0:
                direction = "accelerating"
            elif growth_pct <= -10.0:
                direction = "cooling"
            else:
                direction = "steady"

            # Simple trend-damped 4-week median views projection
            damped_growth = float(np.clip(growth_pct / 100.0, -0.25, 0.35)) * 0.5
            forecast_median_views = round(recent_med * (1.0 + damped_growth), 1)

            findings.append(
                {
                    "topic": str(cat_name),
                    "category_id": int(grp_sorted["category_id"].iloc[-1]),
                    "historical_growth_pct": round(growth_pct, 2),
                    "volume_growth_pct": round(vol_growth_pct, 2),
                    "momentum_score": round(momentum_score, 4),
                    "momentum_direction": direction,
                    "recent_4w_median_views": round(recent_med, 1),
                    "prior_8w_median_views": round(prior_med, 1),
                    "forecast_median_views": forecast_median_views,
                    "evidence_count": len(grp_sorted),
                    "recent_weeks_observed": len(recent),
                }
            )

        findings.sort(key=lambda r: -r["momentum_score"])
        target_cats = set(brief.target_categories)
        highlighted = (
            [f for f in findings if f["topic"] in target_cats]
            if target_cats
            else findings[:3]
        )
        if not highlighted:
            highlighted = findings[:3]

        evidence = [
            f"Evaluated {len(findings)} categories strictly up to {latest_week.date().isoformat()} UTC.",
            *[
                f"{f['topic']}: {f['momentum_direction']} (views {f['historical_growth_pct']:+.1f}%, momentum {f['momentum_score']:.2f}, {f['evidence_count']} weeks)."
                for f in highlighted[:4]
            ],
        ]

        avg_weeks = sum(f["evidence_count"] for f in findings) / len(findings)
        confidence = min(0.88, max(0.35, 0.40 + 0.004 * avg_weeks))

        return AgentReport(
            agent_name="Trend Scout",
            summary=(
                f"Computed category momentum across {len(findings)} YouTube India topics up to "
                f"{latest_week.date().isoformat()} UTC; top momentum: {findings[0]['topic']} "
                f"({findings[0]['historical_growth_pct']:+.1f}%)."
            ),
            findings=findings,
            evidence=evidence,
            confidence=round(confidence, 3),
            limitations=[
                "Momentum reflects trending-list category activity rather than overall YouTube upload volume.",
                "Short-term damped momentum forecasts do not account for seasonal spikes or external brand events.",
            ],
        )
