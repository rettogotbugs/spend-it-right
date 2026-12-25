from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    dataset_ready: bool
    model_ready: bool
    missing_artifacts: list[str]
    message: str


class AgentReport(BaseModel):
    agent_name: Literal["Trend Scout", "Influencer Intel", "Campaign Auditor"]
    summary: str
    findings: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    limitations: list[str] = Field(default_factory=list)


class ParsedBrief(BaseModel):
    raw_brief: str
    objective: str
    target_categories: list[str] = Field(default_factory=list)
    excluded_topics: list[str] = Field(default_factory=list)
    brand_constraints: list[str] = Field(default_factory=list)
    target_audience: str | None = None
    budget_inr: float | None = Field(default=None, gt=0)
    risk_tolerance: Literal["conservative", "balanced", "growth"] = "balanced"
    excluded_creator_ids: list[str] = Field(default_factory=list)
    required_creator_ids: list[str] = Field(default_factory=list)
    max_creators: int | None = Field(default=None, ge=1)
    notes: list[str] = Field(default_factory=list)
    parser_mode: Literal["llm", "deterministic"] = "deterministic"


class CreatorPredictionInterval(BaseModel):
    lower_views: float = Field(ge=0.0)
    median_views: float = Field(ge=0.0)
    upper_views: float = Field(ge=0.0)
    nominal_coverage: float = Field(gt=0.0, lt=1.0)


class CreatorSummary(BaseModel):
    creator_id: str
    anonymized_handle: str
    primary_category: str
    available_categories: list[str] = Field(default_factory=list)
    historical_observed_post_count: int = Field(ge=0)
    recent_median_views: float = Field(ge=0.0)
    estimated_fee_inr: float = Field(gt=0.0)
    currency: Literal["INR"] = "INR"
    is_simulated: bool = True
    evidence_sufficiency: Literal["sufficient", "limited", "insufficient"]
    prediction: CreatorPredictionInterval | None = None


class CreatorsResponse(BaseModel):
    available: bool
    dataset_period: str | None = None
    total_count: int = Field(ge=0)
    creators: list[CreatorSummary] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    message: str


class CreatorCoordinationSummary(BaseModel):
    trend_assessment: str
    intel_assessment: str
    auditor_assessment: str
    disagreement_detected: bool = False
    disagreement_type: str | None = None
    disagreement_summary: str | None = None
    final_decision_status: Literal[
        "recommended",
        "recommended_with_review",
        "lower_priority",
        "not_eligible",
        "insufficient_evidence",
    ]
    decision_precedence_level: Literal[
        "A_hard_constraint",
        "B_evidence_and_audit_risk",
        "C_performance_prediction",
        "D_trend_relevance",
    ]
    decision_rationale: str
    what_could_change_decision: str


class AllocatedCreator(BaseModel):
    creator_id: str
    anonymized_handle: str
    primary_category: str
    allocated_fee_inr: float = Field(ge=0.0)
    estimated_fee_inr: float = Field(gt=0.0)
    currency: Literal["INR"] = "INR"
    is_simulated: bool = True
    predicted_views_low: float = Field(ge=0.0)
    predicted_views_median: float = Field(ge=0.0)
    predicted_views_high: float = Field(ge=0.0)
    historical_baseline_views: float | None = None
    risk_adjusted_views: float = Field(ge=0.0)
    campaign_fit_score: float = Field(ge=0.0, le=1.0)
    trend_score: float = Field(ge=0.0, le=1.0)
    reliability_score: float = Field(ge=0.0, le=1.0)
    uncertainty_score: float = Field(ge=0.0, le=1.0)
    roi_proxy: float = Field(ge=0.0)
    evidence_count: int = Field(ge=0)
    eligibility_status: str
    selection_reason: str
    scoring_explanation: str
    price_calculation_explanation: str
    limitations: list[str] = Field(default_factory=list)
    coordination: CreatorCoordinationSummary | None = None


class RejectedCreatorSummary(BaseModel):
    creator_id: str
    primary_category: str
    estimated_fee_inr: float = Field(gt=0.0)
    adjusted_value: float = Field(ge=0.0)
    rejection_reason: str
    auditor_summary: str | None = None
    predicted_views_low: float | None = None
    predicted_views_median: float | None = None
    predicted_views_high: float | None = None
    coordination: CreatorCoordinationSummary | None = None


class PortfolioBenchmarkComparison(BaseModel):
    strategy_name: str
    creators_selected: int = Field(ge=0)
    allocated_budget_inr: float = Field(ge=0.0)
    unallocated_budget_inr: float = Field(ge=0.0)
    predicted_gross_median_views: float = Field(ge=0.0)
    actual_or_backtest_views: float | None = None
    delta_vs_baseline_pct: float | None = None
    note: str


class CampaignPlanRequest(BaseModel):
    brief: str = Field(..., min_length=10, max_length=4000)
    budget_inr: float | None = Field(default=None, gt=0, le=100_000_000)
    package_type: Literal["integrated", "dedicated", "short_mention"] = "integrated"
    max_creators: int | None = Field(default=None, ge=1, le=50)
    max_spend_share_per_creator: float = Field(default=0.50, gt=0.0, le=1.0)
    min_unique_categories: int = Field(default=0, ge=0, le=15)


class CampaignRevisionRequest(BaseModel):
    original_brief: str = Field(..., min_length=10, max_length=4000)
    revision_instruction: str = Field(..., min_length=3, max_length=2000)
    current_budget_inr: float = Field(..., gt=0, le=100_000_000)
    current_excluded_creator_ids: list[str] = Field(default_factory=list)
    current_required_creator_ids: list[str] = Field(default_factory=list)
    current_target_categories: list[str] = Field(default_factory=list)
    current_risk_tolerance: Literal["conservative", "balanced", "growth"] = "balanced"
    current_max_creators: int | None = Field(default=None, ge=1, le=50)
    package_type: Literal["integrated", "dedicated", "short_mention"] = "integrated"
    max_spend_share_per_creator: float = Field(default=0.50, gt=0.0, le=1.0)
    min_unique_categories: int = Field(default=0, ge=0, le=15)


class CampaignPlanResponse(BaseModel):
    campaign_id: str
    parsed_brief: ParsedBrief
    budget_inr: float = Field(gt=0.0)
    total_allocated_inr: float = Field(ge=0.0)
    unallocated_inr: float = Field(ge=0.0)
    total_creators_selected: int = Field(ge=0)
    predicted_gross_median_views: float = Field(ge=0.0)
    predicted_gross_low_views: float = Field(ge=0.0)
    predicted_gross_high_views: float = Field(ge=0.0)
    risk_adjusted_estimated_views: float = Field(ge=0.0)
    portfolio_risk_summary: str
    views_disclaimer: str = (
        "Illustrative combined gross near-7-day trending-cohort post views; "
        "NOT deduplicated unique reach and NOT guaranteed sponsored campaign outcomes."
    )
    selected_creators: list[AllocatedCreator]
    rejected_creators: list[RejectedCreatorSummary]
    baseline_comparison: PortfolioBenchmarkComparison
    agent_reports: list[AgentReport]
    optimization_explanation: str
    coordination_policy_notes: list[str] = Field(default_factory=list)
    pricing_assumptions: list[str]
    executive_summary: str
    limitations: list[str]


class PlanDiffSummary(BaseModel):
    previous_budget_inr: float
    new_budget_inr: float
    previous_allocated_inr: float
    new_allocated_inr: float
    previous_selected_creator_ids: list[str]
    new_selected_creator_ids: list[str]
    added_creators: list[str]
    removed_creators: list[str]
    changed_fees: list[dict[str, Any]] = Field(default_factory=list)
    predicted_median_views_delta: float
    question_answer: str | None = None
    diff_explanation: str


class CampaignRevisionResponse(BaseModel):
    revised_plan: CampaignPlanResponse
    previous_plan_summary: dict[str, Any]
    diff: PlanDiffSummary


class CampaignBacktestRequest(BaseModel):
    budget_inr: float = Field(default=1_000_000.0, gt=0, le=100_000_000)
    eval_window_days: int = Field(default=45, ge=14, le=120)


class CampaignBacktestResponse(BaseModel):
    budget_inr: float
    eval_window_days: int
    num_cutoffs: int
    pricing_model_version: str
    pricing_is_simulated: bool
    subscriber_baseline_status: dict[str, Any]
    aggregate_summary: dict[str, Any]
    cutoffs: list[dict[str, Any]]
    limitations: list[str]


class ModelMetricComparison(BaseModel):
    model_name: str
    split: Literal["validation", "chronological_test"]
    mae: float | None = None
    rmse: float | None = None
    rmsle: float | None = None
    r2: float | None = None
    r2_log: float | None = None
    mape_pct: float | None = None
    median_ae: float | None = None
    spearman_rho: float | None = None
    sample_size: int = Field(ge=0)
    notes: str | None = None


class CalibrationMetrics(BaseModel):
    nominal_coverage: float = Field(gt=0.0, lt=1.0)
    empirical_coverage: float | None = None
    raw_empirical_coverage: float | None = None
    val_raw_coverage: float | None = None
    val_calibrated_coverage: float | None = None
    q_hat_log: float | None = None
    mean_interval_width_views: float | None = None
    median_interval_width_views: float | None = None
    raw_mean_interval_width_views: float | None = None
    quantile_crossing_rate_test: float | None = None
    quantile_crossing_rate_val: float | None = None
    pinball_loss_lower: float | None = None
    pinball_loss_median: float | None = None
    pinball_loss_upper: float | None = None
    pinball_loss_log: dict[str, float] | None = None
    sample_size: int = Field(ge=0)


class RecentAverageMetricsBlock(BaseModel):
    mae: float
    median_ae: float
    rmse: float
    rmsle: float
    r2: float
    r2_log: float
    mape_pct: float
    spearman_rho: float
    sample_size: int = Field(ge=0)


class RecentAverageComparison(BaseModel):
    baseline_name: str
    window_size: int = Field(ge=1)
    target_window_days: str
    observability_cutoff_policy: str
    methodology_summary: str
    total_test_samples: int = Field(ge=0)
    common_sample_size: int = Field(ge=0)
    unavailable_sample_size: int = Field(ge=0)
    unavailable_cold_start_no_snapshots: int = Field(ge=0)
    unavailable_no_observable_5_to_9d_outcome: int = Field(ge=0)
    baseline_coverage_pct: float = Field(ge=0.0, le=100.0)
    covered_creators_count: int = Field(ge=0)
    total_test_creators_count: int = Field(ge=0)
    history_post_count_distribution: dict[str, int] = Field(default_factory=dict)
    catboost_all_test: RecentAverageMetricsBlock
    catboost_common_subset: RecentAverageMetricsBlock
    recent_average_baseline: RecentAverageMetricsBlock
    metric_deltas_catboost_minus_baseline: dict[str, float] = Field(default_factory=dict)
    honest_takeaway: str


class ModelReportResponse(BaseModel):
    available: bool
    status: Literal["trained", "not_trained"]
    model_version: str | None = None
    target_definition: str | None = None
    dataset_period: str | None = None
    train_size: int = Field(default=0, ge=0)
    validation_size: int = Field(default=0, ge=0)
    test_size: int = Field(default=0, ge=0)
    model_comparisons: list[ModelMetricComparison] = Field(default_factory=list)
    recent_average_comparison: RecentAverageComparison | None = None
    calibration: CalibrationMetrics | None = None
    llm_baseline: dict[str, Any] | None = None
    trend_evaluation: dict[str, Any] | None = None
    auditor_evaluation: dict[str, Any] | None = None
    segment_evaluation: dict[str, Any] | None = None
    portfolio_backtest: list[dict[str, Any]] = Field(default_factory=list)
    feature_importance: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    message: str
