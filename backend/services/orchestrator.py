"""Campaign planning, revision, and backtest orchestrator (INR)."""
from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from agents.campaign_auditor import CampaignAuditorAgent
from agents.influencer_intel import InfluencerIntelAgent
from agents.trend_scout import TrendScoutAgent
from config import Settings
from ml.feature_engineering import (
    compute_effective_observation_time,
    dataset_exists,
)
from ml.portfolio_backtest import (
    _select_top_historical_reach_baseline,
    build_as_of_creator_features,
    load_serving_history_and_categories,
    run_rolling_portfolio_backtest,
)
from ml.predictor import QuantilePredictor
from optimizer.allocator import OptimizationConstraints, allocate_budget
from optimizer.pricing import load_pricing_config, simulate_creator_price_inr
from optimizer.scoring import ScoredCandidate, score_creator_candidate
from schemas import (
    AllocatedCreator,
    CampaignBacktestRequest,
    CampaignBacktestResponse,
    CampaignPlanRequest,
    CampaignPlanResponse,
    CampaignRevisionRequest,
    CampaignRevisionResponse,
    CreatorPredictionInterval,
    CreatorsResponse,
    CreatorSummary,
    HealthResponse,
    ModelReportResponse,
    ParsedBrief,
    PlanDiffSummary,
    PortfolioBenchmarkComparison,
    RejectedCreatorSummary,
)
from services.brief_parser import BriefParser, extract_question_creator
from services.coordination import (
    COORDINATION_PRECEDENCE_SUMMARY,
    build_creator_coordination,
)
from services.narrative import build_executive_summary


class PipelineNotReadyError(RuntimeError):
    """Raised when required dataset or trained model artifacts are not available."""

    def __init__(self, message: str, missing_artifacts: list[str]) -> None:
        super().__init__(message)
        self.missing_artifacts = missing_artifacts


class InfeasibleBudgetError(ValueError):
    """Raised when a campaign budget cannot afford any eligible creator or is missing."""


class CampaignOrchestrator:
    """Coordinates status checks, creator catalog, model reports, planning, revision, and backtesting."""

    _logger = logging.getLogger("spend_it_right.orchestrator")

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.predictor = QuantilePredictor(settings.model_artifacts_dir)
        self.brief_parser = BriefParser(settings=settings)
        self._trend_agent: TrendScoutAgent | None = None
        self._intel_agent: InfluencerIntelAgent | None = None
        self._auditor_agent = CampaignAuditorAgent()
        self._creators_cache: dict[tuple[Any, ...], CreatorsResponse] = {}
        self._history_cache: dict[tuple[str, int], tuple[pd.DataFrame, dict[int, str], pd.Timestamp]] = {}
        self._active_features_cache: dict[tuple[str, int, int, int], list[dict[str, Any]]] = {}
        self._rejected_lookup_by_campaign: dict[str, dict[str, RejectedCreatorSummary]] = {}
        self.creators_cache_hits: int = 0
        self.creators_cache_misses: int = 0

    def _get_serving_history(
        self, processed_dir: Path
    ) -> tuple[pd.DataFrame, dict[int, str], pd.Timestamp]:
        hist_path = processed_dir / "creator_history_snapshots.csv.gz"
        post_path = processed_dir / "post_training_data.csv"
        if not hist_path.exists():
            self._logger.warning(
                "Compact history artifact %s missing; falling back to %s (train/serve parity degraded).",
                hist_path,
                post_path,
            )
        target_path = hist_path if hist_path.exists() else post_path
        mtime = target_path.stat().st_mtime_ns if target_path.exists() else 0
        cache_key = (str(target_path.resolve()), mtime)
        cached = self._history_cache.get(cache_key)
        if cached is not None:
            return cached

        hist_df, cat_names, _ = load_serving_history_and_categories(processed_dir)
        if "observed_at" in hist_df.columns:
            hist_df["effective_observed_at"] = compute_effective_observation_time(
                hist_df["observed_at"]
            )
            hist_df["_pub_ts"] = pd.to_datetime(hist_df["published_at"], utc=True)
            latest_cutoff = hist_df["effective_observed_at"].max()
        else:
            latest_cutoff = pd.to_datetime(hist_df["target_observed_at"], utc=True).max()

        self._history_cache.clear()
        self._active_features_cache.clear()
        val = (hist_df, cat_names, latest_cutoff)
        self._history_cache[cache_key] = val
        return val

    def _get_active_features_cached(
        self,
        processed_dir: Path,
        lookback_days: int,
        min_prior_posts: int,
    ) -> tuple[list[dict[str, Any]], pd.Timestamp]:
        hist_df, cat_names, latest_cutoff = self._get_serving_history(processed_dir)
        hist_path = processed_dir / "creator_history_snapshots.csv.gz"
        post_path = processed_dir / "post_training_data.csv"
        target_path = hist_path if hist_path.exists() else post_path
        mtime = target_path.stat().st_mtime_ns if target_path.exists() else 0
        fkey = (str(target_path.resolve()), mtime, lookback_days, min_prior_posts)
        cached = self._active_features_cache.get(fkey)
        if cached is not None:
            return cached, latest_cutoff

        rows = build_as_of_creator_features(
            hist_df,
            as_of_ts=latest_cutoff,
            lookback_days=lookback_days,
            min_prior_posts=min_prior_posts,
            category_names=cat_names,
        )
        self._active_features_cache[fkey] = rows
        return rows, latest_cutoff

    def _current_cache_version_key(
        self, catalog_path: Path, post_path: Path
    ) -> tuple[str | None, int, int, int, int]:
        model_cfg_path = self.settings.model_artifacts_dir / "model_config.json"
        model_p50_path = self.settings.model_artifacts_dir / "model_p50.cbm"
        hist_path = catalog_path.parent / "creator_history_snapshots.csv.gz"
        model_version: str | None = None
        if model_cfg_path.exists():
            try:
                cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
                model_version = str(cfg.get("model_version"))
            except (OSError, json.JSONDecodeError):
                model_version = None
        model_mtime = model_p50_path.stat().st_mtime_ns if model_p50_path.exists() else 0
        cat_mtime = catalog_path.stat().st_mtime_ns if catalog_path.exists() else 0
        post_mtime = post_path.stat().st_mtime_ns if post_path.exists() else 0
        hist_mtime = hist_path.stat().st_mtime_ns if hist_path.exists() else 0
        return (model_version, model_mtime, cat_mtime, post_mtime, hist_mtime)

    def clear_creators_cache(self) -> None:
        self._creators_cache.clear()

    def _missing_artifacts(self) -> list[str]:
        missing: list[str] = []
        if not dataset_exists(self.settings.data_dir):
            missing.append("processed/post_training_data.csv")
        missing.extend(self.predictor.missing_artifacts())
        report_path = self.settings.reports_dir / "evaluation.json"
        if not report_path.exists():
            missing.append("evaluation.json")
        return missing

    def health(self) -> HealthResponse:
        ds_ready = dataset_exists(self.settings.data_dir)
        model_ready = self.predictor.is_ready()
        missing = self._missing_artifacts()
        message = (
            "Dataset and trained CatBoost quantile CQR models are ready."
            if ds_ready and model_ready
            else "Backend API is healthy; historical dataset and/or trained CatBoost quantile models are missing."
        )
        return HealthResponse(
            status="ok",
            service=self.settings.app_name,
            version=self.settings.app_version,
            dataset_ready=ds_ready,
            model_ready=model_ready,
            missing_artifacts=missing,
            message=message,
        )

    def get_model_report(self) -> ModelReportResponse:
        report_path: Path = self.settings.reports_dir / "evaluation.json"
        if not report_path.exists():
            return ModelReportResponse(
                available=False,
                status="not_trained",
                limitations=[
                    "No trained CatBoost quantile artifacts or chronological test evaluations exist yet.",
                    "Metrics are never fabricated; run scripts.train_model and scripts.evaluate_model to populate real results.",
                ],
                message="Model evaluation report not found. Complete CatBoost quantile training and evaluation first.",
            )
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        backtest_path = self.settings.reports_dir / "portfolio_backtest.json"
        if backtest_path.exists():
            bt_data = json.loads(backtest_path.read_text(encoding="utf-8"))
            payload["portfolio_backtest"] = bt_data if isinstance(bt_data, list) else [bt_data]
        return ModelReportResponse.model_validate(payload)

    def _simulate_creator_price(
        self,
        creator_id: str,
        historical_median_views: float | None,
        recent_median_views: float | None,
        historical_post_count: int,
        package_type: str = "integrated",
        pricing_cfg: dict[str, Any] | None = None,
    ) -> Any:
        return simulate_creator_price_inr(
            creator_id=creator_id,
            historical_median_views=historical_median_views,
            recent_median_views=recent_median_views,
            historical_post_count=historical_post_count,
            package_type=package_type,
            config=pricing_cfg,
        )

    def get_creators(
        self, limit: int = 100, include_insufficient: bool = False
    ) -> tuple[CreatorsResponse, bool]:
        """Return anonymized creators with safe version-keyed caching.

        Returns (CreatorsResponse, cache_hit). Never caches missing-data or error states.
        """
        catalog_path = self.settings.data_dir / "processed" / "creator_catalog.csv"
        post_path = self.settings.data_dir / "processed" / "post_training_data.csv"
        if not catalog_path.exists() or not post_path.exists():
            return (
                CreatorsResponse(
                    available=False,
                    total_count=0,
                    creators=[],
                    limitations=[
                        "Processed creator catalog has not been built yet.",
                        "All simulated INR fees will be explicitly labelled is_simulated=true once generated.",
                    ],
                    message="Processed creator catalog not found yet.",
                ),
                False,
            )

        version_key = self._current_cache_version_key(catalog_path, post_path)
        cache_key = (*version_key, limit, include_insufficient)
        cached = self._creators_cache.get(cache_key)
        if cached is not None:
            self.creators_cache_hits += 1
            return cached, True

        self.creators_cache_misses += 1
        # Evict stale versions when model_version or dataset mtime changes
        stale_keys = [k for k in self._creators_cache if k[:5] != version_key]
        for k in stale_keys:
            self._creators_cache.pop(k, None)

        # Force predictor reload if underlying model version changed on disk
        if self.predictor._models is not None and version_key[0] is not None:
            loaded_ver = (self.predictor._model_config or {}).get("model_version")
            if loaded_ver != version_key[0]:
                self.predictor._models = None

        catalog_df = pd.read_csv(catalog_path)
        if not include_insufficient:
            catalog_df = catalog_df.loc[catalog_df["evidence_sufficiency"].isin(["sufficient", "limited"])].copy()

        catalog_df = catalog_df.sort_values(
            ["historical_observed_post_count", "hist_median_views"], ascending=[False, False]
        ).head(limit)

        pricing_cfg = load_pricing_config()
        # Attach active planning pricing basis & CatBoost prediction intervals when available
        intervals_by_id: dict[str, CreatorPredictionInterval] = {}
        active_planning_by_id: dict[str, dict[str, Any]] = {}
        if post_path.exists():
            hist_df, cat_names, latest_cutoff = self._get_serving_history(post_path.parent)
            wanted_ids = set(catalog_df["creator_id"].astype(str))
            hist_subset = hist_df.loc[hist_df["creator_id"].astype(str).isin(wanted_ids)]

            active_rows = build_as_of_creator_features(
                hist_subset,
                as_of_ts=latest_cutoff,
                lookback_days=240,
                min_prior_posts=2,
                category_names=cat_names,
            )
            active_planning_by_id = {str(r["creator_id"]): r for r in active_rows}

            if self.predictor.is_ready():
                filtered_rows = build_as_of_creator_features(
                    hist_subset,
                    as_of_ts=latest_cutoff,
                    lookback_days=365,
                    min_prior_posts=1,
                    category_names=cat_names,
                )
                if filtered_rows:
                    preds = self.predictor.predict(filtered_rows)
                    for p in preds:
                        intervals_by_id[p["creator_id"]] = CreatorPredictionInterval(
                            lower_views=p["predicted_views_low"],
                            median_views=p["predicted_views_median"],
                            upper_views=p["predicted_views_high"],
                            nominal_coverage=0.80,
                        )

        creators: list[CreatorSummary] = []
        for row in catalog_df.itertuples(index=False):
            cid = str(row.creator_id)
            active_row = active_planning_by_id.get(cid)
            if active_row is not None:
                recent_views = float(active_row["prev_5_median_views"])
                price_res = self._simulate_creator_price(
                    creator_id=cid,
                    historical_median_views=active_row.get("prev_all_median_views"),
                    recent_median_views=recent_views,
                    historical_post_count=int(active_row["prior_post_count"]),
                    package_type="integrated",
                    pricing_cfg=pricing_cfg,
                )
            else:
                recent_views = float(row.hist_median_views)
                price_res = self._simulate_creator_price(
                    creator_id=cid,
                    historical_median_views=recent_views,
                    recent_median_views=recent_views,
                    historical_post_count=int(row.historical_observed_post_count),
                    package_type="integrated",
                    pricing_cfg=pricing_cfg,
                )
            creators.append(
                CreatorSummary(
                    creator_id=cid,
                    anonymized_handle=str(row.anonymized_handle),
                    primary_category=str(row.primary_category),
                    available_categories=str(row.available_categories).split("|"),
                    historical_observed_post_count=int(row.historical_observed_post_count),
                    recent_median_views=recent_views,
                    estimated_fee_inr=price_res.estimated_fee_inr,
                    currency="INR",
                    is_simulated=True,
                    evidence_sufficiency=str(row.evidence_sufficiency),  # type: ignore[arg-type]
                    prediction=intervals_by_id.get(cid),
                )
            )

        resp = CreatorsResponse(
            available=True,
            dataset_period="2020-08-12 to 2024-04-15 UTC (India Trending Cohort)",
            total_count=len(creators),
            creators=creators,
            limitations=[
                "Catalog represents creators observed in India YouTube daily trending lists, not all YouTube creators.",
                "All estimated_fee_inr values are explicitly SIMULATED demo assumptions in INR under the default 'integrated' (1.00x) format.",
                "Creators in the active 240-day planning cohort (>=2 eligible 5-9d posts) share the exact active planning pricing basis used by POST /api/campaign/plan; inactive catalog creators fall back to all-snapshot catalog medians.",
            ],
            message=f"Loaded {len(creators)} anonymized creators from processed catalog.",
        )
        self._creators_cache[cache_key] = resp
        return resp, False

    def _run_planning_core(
        self,
        parsed_brief: ParsedBrief,
        package_type: str = "integrated",
        max_spend_share_per_creator: float = 0.50,
        min_unique_categories: int = 0,
    ) -> CampaignPlanResponse:
        plan, _ = self._plan_with_full_lookup(
            parsed_brief=parsed_brief,
            package_type=package_type,
            max_spend_share_per_creator=max_spend_share_per_creator,
            min_unique_categories=min_unique_categories,
        )
        return plan

    def _store_rejected_lookup(
        self, campaign_id: str, rejected_map: dict[str, RejectedCreatorSummary]
    ) -> None:
        if len(self._rejected_lookup_by_campaign) >= 64:
            oldest_key = next(iter(self._rejected_lookup_by_campaign))
            self._rejected_lookup_by_campaign.pop(oldest_key, None)
        self._rejected_lookup_by_campaign[campaign_id] = rejected_map

    def explain_creator_decision(
        self,
        creator_id: str,
        selected_creators: list[AllocatedCreator],
        full_rejected_by_id: dict[str, RejectedCreatorSummary],
        fallback_rejected_by_id: dict[str, RejectedCreatorSummary] | None = None,
    ) -> str:
        cid = creator_id.upper()
        sel_map = {c.creator_id.upper(): c for c in selected_creators}
        if cid in sel_map:
            c = sel_map[cid]
            coord = c.coordination
            if coord is not None:
                extra = (
                    f" Coordination: status={coord.final_decision_status} ({coord.decision_precedence_level}). "
                    + (f"Disagreement resolved: {coord.disagreement_summary} " if coord.disagreement_summary else "")
                    + f"{coord.decision_rationale} To change: {coord.what_could_change_decision}"
                )
            else:
                extra = f" ({c.scoring_explanation})"
            return f"{cid} was selected: {c.selection_reason}{extra}"
        if cid in full_rejected_by_id:
            r = full_rejected_by_id[cid]
            coord = r.coordination
            if coord is not None:
                extra = (
                    f" Final status={coord.final_decision_status}. "
                    f"Trend Scout: {coord.trend_assessment} "
                    f"Influencer Intel: {coord.intel_assessment} "
                    f"Campaign Auditor: {coord.auditor_assessment} "
                    + (f"Disagreement: {coord.disagreement_summary} " if coord.disagreement_summary else "")
                    + f"Why: {coord.decision_rationale} To change: {coord.what_could_change_decision}"
                )
            else:
                note = f" Auditor: {r.auditor_summary}" if r.auditor_summary else ""
                extra = note
            return (
                f"{cid} ({r.primary_category}) was rejected ({r.rejection_reason}); "
                f"simulated fee ₹{r.estimated_fee_inr:,.0f}, adjusted value {r.adjusted_value:,.0f}.{extra}"
            )
        if fallback_rejected_by_id and cid in fallback_rejected_by_id:
            r = fallback_rejected_by_id[cid]
            note = f" Auditor: {r.auditor_summary}" if r.auditor_summary else ""
            return (
                f"{cid} ({r.primary_category}) was previously rejected ({r.rejection_reason}); "
                f"simulated fee ₹{r.estimated_fee_inr:,.0f}, adjusted value {r.adjusted_value:,.0f}.{note}"
            )
        return f"{cid} was not in the active candidate pool for the current campaign filters."

    def explain_creator_for_campaign(
        self, plan: CampaignPlanResponse, creator_id: str
    ) -> str:
        """Explain any selected or rejected creator using the full cached lookup if available."""
        full_map = self._rejected_lookup_by_campaign.get(plan.campaign_id)
        if full_map is None:
            full_map = {r.creator_id.upper(): r for r in plan.rejected_creators}
        return self.explain_creator_decision(
            creator_id=creator_id,
            selected_creators=plan.selected_creators,
            full_rejected_by_id=full_map,
        )

    def _plan_with_full_lookup(
        self,
        parsed_brief: ParsedBrief,
        package_type: str = "integrated",
        max_spend_share_per_creator: float = 0.50,
        min_unique_categories: int = 0,
    ) -> tuple[CampaignPlanResponse, dict[str, RejectedCreatorSummary]]:
        missing = self._missing_artifacts()
        if missing:
            raise PipelineNotReadyError(
                "Cannot generate a campaign plan before dataset and trained CatBoost quantile models exist.",
                missing_artifacts=missing,
            )

        if parsed_brief.budget_inr is None or parsed_brief.budget_inr <= 0:
            raise InfeasibleBudgetError(
                "Campaign budget in INR is required (e.g., specify '₹10,00,000' or 'budget_inr')."
            )

        budget_inr = float(parsed_brief.budget_inr)
        processed_dir = self.settings.data_dir / "processed"
        cand_rows, latest_cutoff = self._get_active_features_cached(
            processed_dir=processed_dir,
            lookback_days=240,
            min_prior_posts=2,
        )
        if not cand_rows:
            raise InfeasibleBudgetError("No eligible historical creators found in processed cohort.")

        # Run all three specialist agents (reuse loaded CatBoost predictor across requests)
        topic_csv = processed_dir / "weekly_topic_data.csv"
        if self._trend_agent is None or self._trend_agent.weekly_topic_csv != topic_csv:
            self._trend_agent = TrendScoutAgent(topic_csv)
        if self._intel_agent is None or self._intel_agent.artifacts_dir != self.settings.model_artifacts_dir:
            self._intel_agent = InfluencerIntelAgent(self.settings.model_artifacts_dir)

        trend_report = self._trend_agent.analyze(parsed_brief, as_of_utc=latest_cutoff)
        trend_by_topic = {str(f["topic"]): float(f["momentum_score"]) for f in trend_report.findings}
        trend_finding_by_topic = {str(f["topic"]): f for f in trend_report.findings}

        intel_report = self._intel_agent.analyze(parsed_brief, cand_rows)
        intel_by_id = {str(f["creator_id"]): f for f in intel_report.findings}

        auditor_report = self._auditor_agent.analyze(parsed_brief, cand_rows)
        audit_by_id = {str(f["creator_id"]): f for f in auditor_report.findings}

        pricing_cfg = load_pricing_config()
        price_by_id: dict[str, Any] = {}
        scored_candidates: list[ScoredCandidate] = []
        scored_by_id: dict[str, ScoredCandidate] = {}

        p50_vals = [float(f["predicted_views_median"]) for f in intel_by_id.values() if f.get("predicted_views_median") is not None]
        cohort_median_p50 = float(sorted(p50_vals)[len(p50_vals) // 2]) if p50_vals else 800_000.0

        for row in cand_rows:
            cid = str(row["creator_id"])
            intel = intel_by_id.get(cid)
            audit = audit_by_id.get(cid)
            if audit is None:
                continue

            price_res = self._simulate_creator_price(
                creator_id=cid,
                historical_median_views=row.get("prev_all_median_views"),
                recent_median_views=row.get("prev_5_median_views"),
                historical_post_count=int(row["prior_post_count"]),
                package_type=package_type,
                pricing_cfg=pricing_cfg,
            )
            price_by_id[cid] = price_res
            cat_name = str(row["primary_category"])
            trend_score = trend_by_topic.get(cat_name, 0.50)

            p_low = float(intel["predicted_views_low"]) if intel is not None else 0.0
            p_med = float(intel["predicted_views_median"]) if intel is not None else 0.0
            p_high = float(intel["predicted_views_high"]) if intel is not None else 0.0

            scored = score_creator_candidate(
                creator_id=cid,
                primary_category=cat_name,
                predicted_views_low=p_low,
                predicted_views_median=p_med,
                predicted_views_high=p_high,
                historical_baseline_views=row.get("prev_all_median_views"),
                estimated_fee_inr=price_res.estimated_fee_inr,
                campaign_fit_score=float(audit["campaign_fit_score"]),
                trend_score=trend_score,
                reliability_score=float(audit["reliability_score"]),
                evidence_count=int(row["prior_post_count"]),
                eligibility_status=str(audit["eligibility_status"]),
                risk_tolerance=parsed_brief.risk_tolerance,
                audit_notes=list(audit["audit_notes"]),
            )
            scored_candidates.append(scored)
            scored_by_id[cid] = scored

        constraints = OptimizationConstraints(
            max_spend_share_per_creator=max_spend_share_per_creator,
            max_creators=parsed_brief.max_creators,
            min_unique_categories=min_unique_categories,
            min_evidence_count=2,
            excluded_creator_ids=frozenset(c.upper() for c in parsed_brief.excluded_creator_ids),
            required_creator_ids=frozenset(c.upper() for c in parsed_brief.required_creator_ids),
        )
        alloc = allocate_budget(scored_candidates, budget_inr=budget_inr, constraints=constraints)

        if not alloc.selected:
            raise InfeasibleBudgetError(
                f"Budget ₹{budget_inr:,.0f} could not fit any eligible creator under current constraints "
                f"(minimum simulated fee ₹{pricing_cfg['min_fee_inr']:,.0f}, categories={parsed_brief.target_categories or 'all'})."
            )

        selected_creators: list[AllocatedCreator] = []
        for s in alloc.selected:
            pr = price_by_id[s.creator_id]
            aud = audit_by_id.get(s.creator_id, {})
            tf = trend_finding_by_topic.get(s.primary_category)
            trend_mult = 0.85 + 0.30 * s.trend_score
            if tf is not None:
                t_cls = str(tf.get("trend_classification", tf.get("momentum_direction", "stable")))
                t_gr = float(tf.get("estimated_growth_pct", tf.get("historical_growth_pct", 0.0)))
                t_fc = float(tf.get("forecast_median_views", 0.0))
                t_hz = int(tf.get("forecast_horizon_weeks", 4))
                trend_note = (
                    f"trend={t_cls} ({t_gr:+.1f}%, +{t_hz}w forecast {t_fc:,.0f} views, "
                    f"score {s.trend_score:.2f} -> {trend_mult:.2f}x)"
                )
            else:
                trend_note = f"trend score {s.trend_score:.2f} -> {trend_mult:.2f}x"
            aud_suit = str(aud.get("suitability_classification", "potential_fit"))
            aud_trust = str(aud.get("trust_classification", "no_significant_anomaly"))
            sel_reason = (
                f"Selected by knapsack optimizer for {s.primary_category} ({s.roi_proxy:.2f} adj-views/₹; "
                f"fit {s.campaign_fit_score:.2f} [{aud_suit}], {trend_note}, "
                f"reliability {s.reliability_score:.2f} [{aud_trust}], simulated fee ₹{s.estimated_fee_inr:,.0f})."
            )
            creator_lims = list(s.limitations)
            if aud_trust == "review_recommended":
                creator_lims.append(
                    "Audit warning: statistical engagement/shift outlier flagged for human review (not proof of manipulation)."
                )
            coord_sel = build_creator_coordination(
                scored=s,
                brief=parsed_brief,
                trend_finding=tf,
                intel_finding=intel_by_id.get(s.creator_id),
                audit_finding=aud if aud else None,
                is_selected=True,
                rejection_reason=None,
                cohort_median_p50=cohort_median_p50,
            )
            selected_creators.append(
                AllocatedCreator(
                    creator_id=s.creator_id,
                    anonymized_handle=f"Creator {s.creator_id}",
                    primary_category=s.primary_category,
                    allocated_fee_inr=s.estimated_fee_inr,
                    estimated_fee_inr=s.estimated_fee_inr,
                    currency="INR",
                    is_simulated=True,
                    predicted_views_low=s.predicted_views_low,
                    predicted_views_median=s.predicted_views_median,
                    predicted_views_high=s.predicted_views_high,
                    historical_baseline_views=s.historical_baseline_views,
                    risk_adjusted_views=s.risk_adjusted_views,
                    campaign_fit_score=s.campaign_fit_score,
                    trend_score=s.trend_score,
                    reliability_score=s.reliability_score,
                    uncertainty_score=s.uncertainty_score,
                    roi_proxy=s.roi_proxy,
                    evidence_count=s.evidence_count,
                    eligibility_status=s.eligibility_status,
                    selection_reason=sel_reason,
                    scoring_explanation=s.scoring_explanation,
                    price_calculation_explanation=pr.price_calculation_explanation,
                    limitations=creator_lims,
                    coordination=coord_sel,
                )
            )

        all_rejected_sorted = []
        for r in sorted(alloc.rejected, key=lambda x: (-x.adjusted_value, x.creator_id)):
            aud = audit_by_id.get(r.creator_id, {})
            aud_notes = list(aud.get("audit_notes") or [])
            aud_summary = None
            if aud:
                aud_summary = (
                    f"trust={aud.get('trust_classification')}, "
                    f"suitability={aud.get('suitability_classification')}"
                    + (f" — {aud_notes[0]}" if aud_notes else "")
                )
            sc_obj = scored_by_id.get(r.creator_id)
            intel_obj = intel_by_id.get(r.creator_id)
            tf_rej = trend_finding_by_topic.get(r.primary_category)
            coord_rej = (
                build_creator_coordination(
                    scored=sc_obj,
                    brief=parsed_brief,
                    trend_finding=tf_rej,
                    intel_finding=intel_obj,
                    audit_finding=aud if aud else None,
                    is_selected=False,
                    rejection_reason=r.rejection_reason,
                    cohort_median_p50=cohort_median_p50,
                )
                if sc_obj is not None
                else None
            )
            all_rejected_sorted.append(
                RejectedCreatorSummary(
                    creator_id=r.creator_id,
                    primary_category=r.primary_category,
                    estimated_fee_inr=r.estimated_fee_inr,
                    adjusted_value=r.adjusted_value,
                    rejection_reason=r.rejection_reason,
                    auditor_summary=aud_summary,
                    predicted_views_low=float(intel_obj["predicted_views_low"]) if intel_obj is not None else None,
                    predicted_views_median=float(intel_obj["predicted_views_median"]) if intel_obj is not None else None,
                    predicted_views_high=float(intel_obj["predicted_views_high"]) if intel_obj is not None else None,
                    coordination=coord_rej,
                )
            )
        rejected_creators = all_rejected_sorted[:30]
        full_rejected_by_id = {r.creator_id.upper(): r for r in all_rejected_sorted}

        # Baseline portfolio under identical budget, pool, and simulated INR prices
        base_sel, base_spent, base_unalloc = _select_top_historical_reach_baseline(
            [c for c in scored_candidates if c.creator_id not in constraints.excluded_creator_ids],
            budget_inr=budget_inr,
            max_spend_share_per_creator=max_spend_share_per_creator,
            max_creators=parsed_brief.max_creators,
            min_evidence_count=constraints.min_evidence_count,
        )
        base_pred_med = round(float(sum(c.predicted_views_median for c in base_sel)), 1)
        delta_pct = (
            round(((alloc.predicted_gross_median_views - base_pred_med) / base_pred_med) * 100.0, 2)
            if base_pred_med > 0
            else None
        )

        baseline_comp = PortfolioBenchmarkComparison(
            strategy_name="Top Historical Reach (Proxy; Subscriber Counts Unavailable)",
            creators_selected=len(base_sel),
            allocated_budget_inr=base_spent,
            unallocated_budget_inr=base_unalloc,
            predicted_gross_median_views=base_pred_med,
            delta_vs_baseline_pct=delta_pct,
            note=(
                "Historical subscriber counts are absent in IN_youtube_trending_data.csv; "
                "baseline ranks eligible creators by historical median views under identical INR fees and budget."
            ),
        )

        pricing_assumptions = price_by_id[selected_creators[0].creator_id].pricing_assumptions
        exec_summary = build_executive_summary(
            brief=parsed_brief,
            budget_inr=alloc.budget_inr,
            total_allocated_inr=alloc.total_allocated_inr,
            unallocated_inr=alloc.unallocated_inr,
            predicted_gross_median_views=alloc.predicted_gross_median_views,
            predicted_gross_low_views=alloc.predicted_gross_low_views,
            predicted_gross_high_views=alloc.predicted_gross_high_views,
            selected=selected_creators,
        )

        campaign_id = f"CMP-{uuid.uuid4().hex[:8].upper()}"
        self._store_rejected_lookup(campaign_id, full_rejected_by_id)

        plan_resp = CampaignPlanResponse(
            campaign_id=campaign_id,
            parsed_brief=parsed_brief,
            budget_inr=alloc.budget_inr,
            total_allocated_inr=alloc.total_allocated_inr,
            unallocated_inr=alloc.unallocated_inr,
            total_creators_selected=len(selected_creators),
            predicted_gross_median_views=alloc.predicted_gross_median_views,
            predicted_gross_low_views=alloc.predicted_gross_low_views,
            predicted_gross_high_views=alloc.predicted_gross_high_views,
            risk_adjusted_estimated_views=alloc.risk_adjusted_estimated_views,
            portfolio_risk_summary=alloc.portfolio_risk_summary,
            selected_creators=selected_creators,
            rejected_creators=rejected_creators,
            baseline_comparison=baseline_comp,
            agent_reports=[trend_report, intel_report, auditor_report],
            optimization_explanation=(
                f"{alloc.optimization_explanation} Trend Scout incorporated causal +4w category forecasts "
                f"across {len({s.primary_category for s in selected_creators})} selected category/categories "
                f"(bounded 0.85x–1.15x)."
            ),
            coordination_policy_notes=COORDINATION_PRECEDENCE_SUMMARY,
            pricing_assumptions=pricing_assumptions,
            executive_summary=exec_summary,
            limitations=[
                "Creator fees are explicitly SIMULATED INR assumptions, not real creator rate cards.",
                "Predictions reflect organic near-7-day views of trending-cohort posts, not guaranteed sponsored campaign performance or unique reach.",
                "No verified historical subscriber counts exist in the dataset; baseline uses Top Historical Reach (Proxy).",
            ],
        )
        return plan_resp, full_rejected_by_id

    def plan_campaign(self, request: CampaignPlanRequest) -> CampaignPlanResponse:
        parsed = self.brief_parser.parse(
            request.brief,
            explicit_budget_inr=request.budget_inr,
            explicit_max_creators=request.max_creators,
        )
        plan, full_rej_map = self._plan_with_full_lookup(
            parsed_brief=parsed,
            package_type=request.package_type,
            max_spend_share_per_creator=request.max_spend_share_per_creator,
            min_unique_categories=request.min_unique_categories,
        )
        q_cid, _ = extract_question_creator(request.brief)
        if q_cid:
            answer = self.explain_creator_decision(
                creator_id=q_cid,
                selected_creators=plan.selected_creators,
                full_rejected_by_id=full_rej_map,
            )
            plan = plan.model_copy(
                update={
                    "parsed_brief": plan.parsed_brief.model_copy(
                        update={"notes": [*plan.parsed_brief.notes, answer]}
                    )
                }
            )
        return plan

    def revise_campaign(self, request: CampaignRevisionRequest) -> CampaignRevisionResponse:
        # Compute baseline plan under current constraints for exact before-and-after diff
        prev_brief = self.brief_parser.parse(
            request.original_brief,
            explicit_budget_inr=request.current_budget_inr,
            explicit_max_creators=request.current_max_creators,
        )
        prev_brief = prev_brief.model_copy(
            update={
                "excluded_creator_ids": sorted({c.upper() for c in request.current_excluded_creator_ids}),
                "required_creator_ids": sorted({c.upper() for c in request.current_required_creator_ids}),
                "target_categories": request.current_target_categories or prev_brief.target_categories,
                "risk_tolerance": request.current_risk_tolerance,
            }
        )
        prev_plan, prev_full_rej_map = self._plan_with_full_lookup(
            parsed_brief=prev_brief,
            package_type=request.package_type,
            max_spend_share_per_creator=request.max_spend_share_per_creator,
            min_unique_categories=request.min_unique_categories,
        )

        revised_brief, (q_cid, _q_type) = self.brief_parser.parse_revision(
            original_brief=request.original_brief,
            revision_instruction=request.revision_instruction,
            current_budget_inr=request.current_budget_inr,
            current_excluded_creator_ids=request.current_excluded_creator_ids,
            current_required_creator_ids=request.current_required_creator_ids,
            current_target_categories=request.current_target_categories,
            current_risk_tolerance=request.current_risk_tolerance,
            current_max_creators=request.current_max_creators,
        )
        revised_plan, revised_full_rej_map = self._plan_with_full_lookup(
            parsed_brief=revised_brief,
            package_type=request.package_type,
            max_spend_share_per_creator=request.max_spend_share_per_creator,
            min_unique_categories=request.min_unique_categories,
        )

        prev_ids = [c.creator_id for c in prev_plan.selected_creators]
        new_ids = [c.creator_id for c in revised_plan.selected_creators]
        added = [cid for cid in new_ids if cid not in set(prev_ids)]
        removed = [cid for cid in prev_ids if cid not in set(new_ids)]

        prev_fees = {c.creator_id: c.allocated_fee_inr for c in prev_plan.selected_creators}
        new_fees = {c.creator_id: c.allocated_fee_inr for c in revised_plan.selected_creators}
        changed_fees = [
            {"creator_id": cid, "previous_fee_inr": prev_fees.get(cid, 0.0), "new_fee_inr": new_fees.get(cid, 0.0)}
            for cid in sorted(set(prev_ids) | set(new_ids))
            if prev_fees.get(cid, 0.0) != new_fees.get(cid, 0.0)
        ]

        question_answer: str | None = None
        if q_cid:
            question_answer = self.explain_creator_decision(
                creator_id=q_cid,
                selected_creators=revised_plan.selected_creators,
                full_rejected_by_id=revised_full_rej_map,
                fallback_rejected_by_id=prev_full_rej_map,
            )

        views_delta = round(revised_plan.predicted_gross_median_views - prev_plan.predicted_gross_median_views, 1)
        diff_expl = (
            f"Budget updated from ₹{prev_plan.budget_inr:,.0f} to ₹{revised_plan.budget_inr:,.0f}; "
            f"allocated spend moved from ₹{prev_plan.total_allocated_inr:,.0f} to ₹{revised_plan.total_allocated_inr:,.0f}. "
            f"Added {len(added)} creator(s) ({added or 'none'}), removed {len(removed)} creator(s) ({removed or 'none'}). "
            f"Gross predicted median views changed by {views_delta:+,.0f}."
        )

        return CampaignRevisionResponse(
            revised_plan=revised_plan,
            previous_plan_summary={
                "campaign_id": prev_plan.campaign_id,
                "budget_inr": prev_plan.budget_inr,
                "total_allocated_inr": prev_plan.total_allocated_inr,
                "unallocated_inr": prev_plan.unallocated_inr,
                "selected_creator_ids": prev_ids,
                "predicted_gross_median_views": prev_plan.predicted_gross_median_views,
            },
            diff=PlanDiffSummary(
                previous_budget_inr=prev_plan.budget_inr,
                new_budget_inr=revised_plan.budget_inr,
                previous_allocated_inr=prev_plan.total_allocated_inr,
                new_allocated_inr=revised_plan.total_allocated_inr,
                previous_selected_creator_ids=prev_ids,
                new_selected_creator_ids=new_ids,
                added_creators=added,
                removed_creators=removed,
                changed_fees=changed_fees,
                predicted_median_views_delta=views_delta,
                question_answer=question_answer,
                diff_explanation=diff_expl,
            ),
        )

    def run_backtest(self, request: CampaignBacktestRequest) -> CampaignBacktestResponse:
        missing = self._missing_artifacts()
        if missing:
            raise PipelineNotReadyError(
                "Cannot run portfolio backtest before dataset and trained CatBoost models exist.",
                missing_artifacts=missing,
            )
        processed_dir = self.settings.data_dir / "processed"
        precomputed_path = self.settings.model_artifacts_dir / "portfolio_backtest.json"
        if precomputed_path.exists():
            try:
                saved = json.loads(precomputed_path.read_text(encoding="utf-8"))
                if isinstance(saved, list):
                    for item in saved:
                        if (
                            isinstance(item, dict)
                            and item.get("regime_label") == "non_overlapping_primary"
                            and round(float(item.get("budget_inr", -1.0)), 2)
                            == round(float(request.budget_inr), 2)
                            and int(item.get("eval_window_days", -1)) == int(request.eval_window_days)
                        ):
                            return CampaignBacktestResponse.model_validate(item)
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        hist_df, cat_names, _ = self._get_serving_history(processed_dir)
        topic_csv = processed_dir / "weekly_topic_data.csv"
        if self._trend_agent is None or self._trend_agent.weekly_topic_csv != topic_csv:
            self._trend_agent = TrendScoutAgent(topic_csv)
        if self._intel_agent is None or self._intel_agent.artifacts_dir != self.settings.model_artifacts_dir:
            self._intel_agent = InfluencerIntelAgent(self.settings.model_artifacts_dir)

        result = run_rolling_portfolio_backtest(
            budget_inr=request.budget_inr,
            eval_window_days=request.eval_window_days,
            processed_dir=processed_dir,
            artifacts_dir=self.settings.model_artifacts_dir,
            preloaded_history=(hist_df, cat_names),
            preloaded_trend_agent=self._trend_agent,
            preloaded_intel_agent=self._intel_agent,
            preloaded_auditor_agent=self._auditor_agent,
        )
        return CampaignBacktestResponse.model_validate(result)
