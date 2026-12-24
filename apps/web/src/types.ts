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
}

export interface RejectedCreatorSummary {
  creator_id: string;
  primary_category: string;
  estimated_fee_inr: number;
  adjusted_value: number;
  rejection_reason: string;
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

export interface LlmBaselineStatus {
  provider: string;
  model_id: string | null;
  prompt_version: string;
  temperature: number;
  sample_size: number;
  status: "pending_credentials" | "completed" | "failed";
  message?: string;
  metrics: {
    mae: number;
    median_ae: number;
    rmse: number;
    rmsle: number;
    spearman_rho: number;
    sample_size: number;
  } | null;
  catboost_on_llm_subset: {
    mae: number;
    median_ae: number;
    rmsle: number;
    spearman_rho: number;
    sample_size: number;
  };
  recent_baseline_on_llm_subset: {
    mae: number;
    median_ae: number;
    rmsle: number;
    spearman_rho: number;
    sample_size: number;
  };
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
  };
  aggregate_summary: {
    optimized: BacktestStrategySummary;
    baseline_proxy: BacktestStrategySummary;
    views_per_1000_inr_delta_pct: number | null;
  };
  cutoffs: BacktestCutoffRow[];
  limitations: string[];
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
  portfolio_backtest: CampaignBacktestResponse[];
  feature_importance: FeatureImportanceItem[];
  limitations: string[];
  message: string;
}

export interface SessionRevisionEntry {
  id: string;
  timestamp: string;
  instruction: string;
  diff: PlanDiffSummary;
}
