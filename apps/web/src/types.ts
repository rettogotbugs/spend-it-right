export type BackendConnectionState = "ONLINE" | "WAKING_UP" | "OFFLINE";

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  dataset_ready: boolean;
  model_ready: boolean;
  missing_artifacts: string[];
  message: string;
}

export interface AgentReport {
  agent_name: "Trend Scout" | "Influencer Intel" | "Campaign Auditor";
  summary: string;
  findings: Record<string, unknown>[];
  evidence: string[];
  confidence: number;
  limitations: string[];
}

export interface ParsedBrief {
  raw_brief: string;
  objective: string;
  target_categories: string[];
  excluded_topics?: string[];
  brand_constraints?: string[];
  target_audience?: string | null;
  budget_inr: number | null;
  risk_tolerance: "conservative" | "balanced" | "growth";
  excluded_creator_ids: string[];
  required_creator_ids: string[];
  max_creators: number | null;
  notes: string[];
  parser_mode: "llm" | "deterministic";
}

export interface CreatorPredictionInterval {
  lower_views: number;
  median_views: number;
  upper_views: number;
  nominal_coverage: number;
}

export interface CreatorSummary {
  creator_id: string;
  anonymized_handle: string;
  primary_category: string;
  available_categories: string[];
  historical_observed_post_count: number;
  recent_median_views: number;
  estimated_fee_inr: number;
  currency: "INR";
  is_simulated: boolean;
  evidence_sufficiency: "sufficient" | "limited" | "insufficient";
  prediction: CreatorPredictionInterval | null;
}

export interface CreatorsResponse {
  available: boolean;
  dataset_period: string | null;
  total_count: number;
  creators: CreatorSummary[];
  limitations: string[];
  message: string;
}

export interface CreatorCoordinationSummary {
  trend_assessment: string;
  intel_assessment: string;
  auditor_assessment: string;
  disagreement_detected: boolean;
  disagreement_type?: string | null;
  disagreement_summary?: string | null;
  final_decision_status:
    | "recommended"
    | "recommended_with_review"
    | "lower_priority"
    | "not_eligible"
    | "insufficient_evidence";
  decision_precedence_level:
    | "A_hard_constraint"
    | "B_evidence_and_audit_risk"
    | "C_performance_prediction"
    | "D_trend_relevance";
  decision_rationale: string;
  what_could_change_decision: string;
}

export interface AllocatedCreator {
  creator_id: string;
  anonymized_handle: string;
  primary_category: string;
  allocated_fee_inr: number;
  estimated_fee_inr: number;
  currency: "INR";
  is_simulated: boolean;
  predicted_views_low: number;
  predicted_views_median: number;
  predicted_views_high: number;
  historical_baseline_views: number | null;
  risk_adjusted_views: number;
  campaign_fit_score: number;
  trend_score: number;
  reliability_score: number;
  uncertainty_score: number;
  roi_proxy: number;
  evidence_count: number;
  eligibility_status: string;
  selection_reason: string;
  scoring_explanation: string;
  price_calculation_explanation: string;
  limitations: string[];
  coordination?: CreatorCoordinationSummary | null;
}

export interface RejectedCreatorSummary {
  creator_id: string;
  primary_category: string;
  estimated_fee_inr: number;
  adjusted_value: number;
  rejection_reason: string;
  auditor_summary?: string | null;
  predicted_views_low?: number | null;
  predicted_views_median?: number | null;
  predicted_views_high?: number | null;
  coordination?: CreatorCoordinationSummary | null;
}

export interface PortfolioBenchmarkComparison {
  strategy_name: string;
  creators_selected: number;
  allocated_budget_inr: number;
  unallocated_budget_inr: number;
  predicted_gross_median_views: number;
  actual_or_backtest_views: number | null;
  delta_vs_baseline_pct: number | null;
  note: string;
}

export interface CampaignPlanRequest {
  brief: string;
  budget_inr?: number;
  package_type?: "integrated" | "dedicated" | "short_mention";
  max_creators?: number;
  max_spend_share_per_creator?: number;
  min_unique_categories?: number;
}

export interface CampaignPlanResponse {
  campaign_id: string;
  parsed_brief: ParsedBrief;
  budget_inr: number;
  total_allocated_inr: number;
  unallocated_inr: number;
  total_creators_selected: number;
  predicted_gross_median_views: number;
  predicted_gross_low_views: number;
  predicted_gross_high_views: number;
  risk_adjusted_estimated_views: number;
  portfolio_risk_summary: string;
  views_disclaimer: string;
  selected_creators: AllocatedCreator[];
  rejected_creators: RejectedCreatorSummary[];
  baseline_comparison: PortfolioBenchmarkComparison;
  agent_reports: AgentReport[];
  optimization_explanation: string;
  coordination_policy_notes?: string[];
  pricing_assumptions: string[];
  executive_summary: string;
  limitations: string[];
}

export interface CampaignRevisionRequest {
  original_brief: string;
  revision_instruction: string;
  current_budget_inr: number;
  current_excluded_creator_ids: string[];
  current_required_creator_ids: string[];
  current_target_categories?: string[];
  current_risk_tolerance?: "conservative" | "balanced" | "growth";
  current_max_creators?: number | null;
  package_type?: "integrated" | "dedicated" | "short_mention";
}

export interface PlanDiffSummary {
  previous_budget_inr: number;
  new_budget_inr: number;
  previous_allocated_inr: number;
  new_allocated_inr: number;
  previous_selected_creator_ids: string[];
  new_selected_creator_ids: string[];
  added_creators: string[];
  removed_creators: string[];
  changed_fees: {
    creator_id: string;
    previous_fee_inr: number;
    new_fee_inr: number;
  }[];
  predicted_median_views_delta: number;
  question_answer: string | null;
  diff_explanation: string;
}

export interface CampaignRevisionResponse {
  revised_plan: CampaignPlanResponse;
  previous_plan_summary: {
    campaign_id: string;
    budget_inr: number;
    total_allocated_inr: number;
    unallocated_inr: number;
    selected_creator_ids: string[];
    predicted_gross_median_views: number;
  };
  diff: PlanDiffSummary;
}

export interface ModelMetricComparison {
  model_name: string;
  split: "validation" | "chronological_test";
  mae: number | null;
  rmse: number | null;
  rmsle: number | null;
  r2: number | null;
  r2_log: number | null;
  mape_pct: number | null;
  median_ae: number | null;
  spearman_rho: number | null;
  sample_size: number;
  notes?: string | null;
}

export interface CalibrationMetrics {
  nominal_coverage: number;
  empirical_coverage: number | null;
  raw_empirical_coverage: number | null;
  val_raw_coverage: number | null;
  val_calibrated_coverage: number | null;
  q_hat_log: number | null;
  mean_interval_width_views: number | null;
  median_interval_width_views: number | null;
  raw_mean_interval_width_views: number | null;
  quantile_crossing_rate_test: number | null;
  quantile_crossing_rate_val: number | null;
  pinball_loss_lower: number | null;
  pinball_loss_median: number | null;
  pinball_loss_upper: number | null;
  pinball_loss_log: Record<string, number> | null;
  sample_size: number;
}

export interface LlmEvalMetricBlock {
  mae: number;
  median_ae: number;
  rmse?: number;
  rmsle: number;
  r2?: number;
  r2_log?: number;
  mape_pct?: number;
  spearman_rho: number;
  sample_size: number;
  coverage_pct?: number;
}

export interface LlmBaselineStatus {
  provider: string;
  model_id: string | null;
  prompt_version: string;
  prompt_hash?: string;
  temperature: number;
  methodology_summary?: string;
  missing_env_vars?: string[];
  total_test_samples?: number;
  sample_size: number;
  valid_prediction_count?: number;
  failed_prediction_count?: number;
  coverage_pct?: number;
  status: "pending_credentials" | "completed" | "partial" | "failed";
  message?: string;
  metrics: LlmEvalMetricBlock | null;
  catboost_all_test?: LlmEvalMetricBlock;
  recent_average_reference?: LlmEvalMetricBlock;
  catboost_on_llm_subset: LlmEvalMetricBlock;
  recent_baseline_on_llm_subset: LlmEvalMetricBlock;
  common_all_three?: {
    sample_size: number;
    coverage_pct: number;
    catboost: LlmEvalMetricBlock;
    recent_average: LlmEvalMetricBlock;
    llm: LlmEvalMetricBlock;
  } | null;
}

export interface AgeBandSegment {
  age_band: string;
  sample_size: number;
  empirical_coverage: number;
  mean_interval_width: number;
  mae: number;
  rmsle: number;
}

export interface HistorySegment {
  segment: string;
  sample_size: number;
  empirical_coverage: number;
  mae: number;
  median_ae: number;
  rmsle: number;
  spearman_rho: number;
}

export interface FeatureImportanceItem {
  feature_name: string;
  importance: number;
}

export interface BacktestStrategySummary {
  strategy_name?: string;
  total_selected_slots: number;
  total_observed_posts: number;
  unique_selected_creators?: number;
  repeated_observed_videos?: number;
  portfolio_observation_coverage: number;
  total_simulated_spend_inr: number;
  total_unallocated_inr: number;
  total_realized_gross_views: number;
  realized_views_per_1000_inr: number;
}

export interface BacktestCutoffRow {
  cutoff_utc: string;
  evaluation_window_end_utc: string;
  candidate_pool_size: number;
  optimized: {
    selected_creators: number;
    allocated_inr: number;
    unallocated_inr: number;
    predicted_gross_median_views: number;
    observed_post_count: number;
    unobserved_creator_count: number;
    observation_coverage: number;
    realized_gross_views: number;
    realized_views_per_1000_inr: number;
  };
  baseline_proxy: {
    strategy_name: string;
    selected_creators: number;
    allocated_inr: number;
    unallocated_inr: number;
    observed_post_count: number;
    unobserved_creator_count: number;
    observation_coverage: number;
    realized_gross_views: number;
    realized_views_per_1000_inr: number;
  };
}

export interface CampaignBacktestResponse {
  budget_inr: number;
  eval_window_days: number;
  num_cutoffs: number;
  pricing_model_version: string;
  pricing_is_simulated: boolean;
  subscriber_baseline_status: {
    subscriber_baseline_available: boolean;
    proxy_strategy_name: string;
    reason: string;
    missing_data_requirement?: string | null;
  };
  aggregate_summary: {
    optimized: BacktestStrategySummary;
    baseline_proxy: BacktestStrategySummary;
    views_per_1000_inr_delta_pct: number | null;
  };
  cutoffs: BacktestCutoffRow[];
  limitations: string[];
}

export interface RecentAverageMetricsBlock {
  mae: number;
  median_ae: number;
  rmse: number;
  rmsle: number;
  r2: number;
  r2_log: number;
  mape_pct: number;
  spearman_rho: number;
  sample_size: number;
}

export interface RecentAverageComparison {
  baseline_name: string;
  window_size: number;
  target_window_days: string;
  observability_cutoff_policy: string;
  methodology_summary: string;
  total_test_samples: number;
  common_sample_size: number;
  unavailable_sample_size: number;
  unavailable_cold_start_no_snapshots: number;
  unavailable_no_observable_5_to_9d_outcome: number;
  baseline_coverage_pct: number;
  covered_creators_count: number;
  total_test_creators_count: number;
  history_post_count_distribution: Record<string, number>;
  catboost_all_test: RecentAverageMetricsBlock;
  catboost_common_subset: RecentAverageMetricsBlock;
  recent_average_baseline: RecentAverageMetricsBlock;
  metric_deltas_catboost_minus_baseline: Record<string, number>;
  honest_takeaway: string;
}

export interface ModelReportResponse {
  available: boolean;
  status: "trained" | "not_trained";
  model_version: string | null;
  target_definition: string | null;
  dataset_period: string | null;
  train_size: number;
  validation_size: number;
  test_size: number;
  model_comparisons: ModelMetricComparison[];
  recent_average_comparison?: RecentAverageComparison | null;
  calibration: CalibrationMetrics | null;
  llm_baseline: LlmBaselineStatus | null;
  segment_evaluation: {
    by_target_age_band: AgeBandSegment[];
    by_history_sufficiency: HistorySegment[];
    by_category_top: {
      category_name: string;
      sample_size: number;
      empirical_coverage: number;
      mae: number;
      median_ae: number;
      rmsle: number;
    }[];
  } | null;
  trend_evaluation?: TrendEvaluationReport | null;
  auditor_evaluation?: AuditorEvaluationReport | null;
  portfolio_backtest: CampaignBacktestResponse[];
  feature_importance: FeatureImportanceItem[];
  limitations: string[];
  message: string;
}

export interface TrendForecastMetricBlock {
  mae: number;
  rmse: number;
  smape_pct: number;
  mase: number | null;
  sample_size: number;
}

export interface TrendHorizonMetric extends TrendForecastMetricBlock {
  horizon_weeks: number;
}

export interface TrendModelSummary {
  overall: TrendForecastMetricBlock;
  sufficient_cadence_subset: TrendForecastMetricBlock;
  by_horizon: TrendHorizonMetric[];
}

export interface TrendEvaluationReport {
  available: boolean;
  message?: string;
  target_series?: string;
  topic_granularity?: string;
  method_name?: string;
  forecast_horizon_weeks?: number;
  rolling_origins_count?: number;
  origin_range_utc?: {
    first_origin: string;
    last_origin: string;
  };
  categories_evaluated_count?: number;
  categories_sufficient_cadence_count?: number;
  categories_always_sufficient_count?: number;
  categories_mixed_cadence?: string[];
  mixed_category_origin_counts?: Record<string, { sufficient_origins: number; sparse_origins: number }>;
  categories_always_sparse?: string[];
  categories_sparse_or_insufficient?: string[];
  category_cadence_breakdown?: string;
  interval_evaluation?: {
    band_type: string;
    is_conformal_calibrated: boolean;
    nominal_quantile_target_pct: number;
    covered_all: number;
    total_all: number;
    empirical_coverage_all_pct: number;
    covered_sufficient: number;
    total_sufficient: number;
    empirical_coverage_sufficient_pct: number;
    covered_1w: number;
    total_1w: number;
    empirical_coverage_1w_pct: number;
    mean_relative_width: number;
    note: string;
  } | null;
  model_comparisons?: Record<string, TrendModelSummary>;
  volume_comparisons?: Record<string, TrendForecastMetricBlock>;
  mae_delta_vs_naive_pct?: number;
  mae_delta_vs_ma4_pct?: number;
  limitations?: string[];
}

export interface AuditorEvaluationReport {
  available: boolean;
  message?: string;
  ground_truth_labels_available?: boolean;
  used_trained_ml_classifier?: boolean;
  cutoff_utc?: string;
  cohort_evaluated_count?: number;
  min_peer_group_size?: number;
  global_cohort_reference?: {
    like_median: number;
    comment_median: number;
  };
  peer_fallback_creator_count?: number;
  trust_classification_counts?: Record<string, number>;
  suitability_classification_counts?: Record<string, number>;
  review_signal_counts?: Record<string, number>;
  review_recommended_rate_pct?: number;
  insufficient_evidence_rate_pct?: number;
  limitations?: string[];
}

export interface SessionRevisionEntry {
  id: string;
  timestamp: string;
  instruction: string;
  diff: PlanDiffSummary;
}
