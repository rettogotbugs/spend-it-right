import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import App from "./App";
import { API_TIMEOUTS_MS, ApiClientError, createCampaignPlan, isTransientConnectionError } from "./api";
import { formatInr } from "./formatters";
import type {
  CampaignPlanResponse,
  CampaignRevisionResponse,
  CreatorsResponse,
  HealthResponse,
  ModelReportResponse,
} from "./types";

beforeAll(() => {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const MOCK_HEALTH: HealthResponse = {
  status: "ok",
  service: "SPEND IT RIGHT API",
  version: "0.1.0",
  dataset_ready: true,
  model_ready: true,
  missing_artifacts: [],
  message: "Dataset and trained CatBoost quantile CQR models are ready.",
};

const MOCK_PLAN_10L: CampaignPlanResponse = {
  campaign_id: "CMP-10LTEST",
  parsed_brief: {
    raw_brief:
      "We're launching an affordable sunscreen for college students in India. Our budget is ₹10 lakh.",
    objective: "We're launching an affordable sunscreen for college students in India",
    target_categories: ["Education"],
    budget_inr: 1_000_000,
    risk_tolerance: "balanced",
    excluded_creator_ids: [],
    required_creator_ids: [],
    max_creators: null,
    notes: [],
    parser_mode: "deterministic",
  },
  budget_inr: 1_000_000,
  total_allocated_inr: 995_000,
  unallocated_inr: 5_000,
  total_creators_selected: 2,
  predicted_gross_median_views: 12_800_000,
  predicted_gross_low_views: 6_200_000,
  predicted_gross_high_views: 24_500_000,
  risk_adjusted_estimated_views: 10_820_000,
  portfolio_risk_summary:
    "Illustrative arithmetic sum; NOT a calibrated joint portfolio confidence interval.",
  views_disclaimer:
    "Illustrative combined gross near-7-day trending-cohort post views; NOT deduplicated unique reach.",
  selected_creators: [
    {
      creator_id: "CR-2748",
      anonymized_handle: "Creator CR-2748",
      primary_category: "Education",
      allocated_fee_inr: 500_000,
      estimated_fee_inr: 500_000,
      currency: "INR",
      is_simulated: true,
      predicted_views_low: 3_500_000,
      predicted_views_median: 7_500_000,
      predicted_views_high: 14_000_000,
      historical_baseline_views: 6_800_000,
      risk_adjusted_views: 6_300_000,
      campaign_fit_score: 1.0,
      trend_score: 0.72,
      reliability_score: 0.88,
      uncertainty_score: 0.45,
      roi_proxy: 15.2,
      evidence_count: 14,
      eligibility_status: "eligible",
      selection_reason: "High risk-adjusted ROI in Education.",
      scoring_explanation: "Deterministic knapsack pick.",
      price_calculation_explanation: "Simulated INR CPM fee ₹5,00,000.",
      limitations: ["Trending cohort bias applies."],
      coordination: {
        trend_assessment: "Education: rising (+11.4% EWMA trajectory, +4w forecast 1,240,000 views/wk -> 1.07x multiplier).",
        intel_assessment: "CatBoost P50 7,500,000 near-7d views (CQR interval 3,500,000–14,000,000).",
        auditor_assessment: "Trust=review_recommended, Suitability=strong_fit, Eligibility=review_required.",
        disagreement_detected: true,
        disagreement_type: "trend_and_intel_vs_audit_anomaly",
        disagreement_summary:
          "Trend Scout (rising) and Influencer Intel (7,500,000 P50 views) look positive, but Campaign Auditor flagged statistical_like_ratio_outlier for review.",
        final_decision_status: "recommended_with_review",
        decision_precedence_level: "B_evidence_and_audit_risk",
        decision_rationale:
          "Selected with 0.85x audit & 0.85x reliability moderation under balanced ROI optimization.",
        what_could_change_decision:
          "Manager confirmation or exclusion via Decision Copilot triggers immediate recalculation.",
      },
    },
    {
      creator_id: "CR-1627",
      anonymized_handle: "Creator CR-1627",
      primary_category: "Education",
      allocated_fee_inr: 495_000,
      estimated_fee_inr: 495_000,
      currency: "INR",
      is_simulated: true,
      predicted_views_low: 2_700_000,
      predicted_views_median: 5_300_000,
      predicted_views_high: 10_500_000,
      historical_baseline_views: 4_900_000,
      risk_adjusted_views: 4_520_000,
      campaign_fit_score: 1.0,
      trend_score: 0.72,
      reliability_score: 0.84,
      uncertainty_score: 0.49,
      roi_proxy: 11.4,
      evidence_count: 9,
      eligibility_status: "eligible",
      selection_reason: "Strong consistency in Education.",
      scoring_explanation: "Deterministic knapsack pick.",
      price_calculation_explanation: "Simulated INR CPM fee ₹4,95,000.",
      limitations: [],
    },
  ],
  rejected_creators: [
    {
      creator_id: "CR-009",
      primary_category: "Gaming",
      estimated_fee_inr: 300_000,
      adjusted_value: 0,
      rejection_reason: "hard_incompatibility_or_zero_value",
      predicted_views_low: 1_100_000,
      predicted_views_median: 2_200_000,
      predicted_views_high: 4_100_000,
      coordination: {
        trend_assessment: "Gaming: rising (+18.0% EWMA trajectory).",
        intel_assessment: "CatBoost P50 2,200,000 near-7d views.",
        auditor_assessment: "Trust=explicit_conflict, Suitability=conflict_with_explicit_constraints.",
        disagreement_detected: true,
        disagreement_type: "trend_or_intel_vs_brand_conflict",
        disagreement_summary: "Trend/prediction signals cannot override explicit campaign/topic conflict for Gaming.",
        final_decision_status: "not_eligible",
        decision_precedence_level: "A_hard_constraint",
        decision_rationale: "Precedence A (Hard Constraint): Gaming excluded by brief target constraints.",
        what_could_change_decision: "Relax target_categories or excluded_topics.",
      },
    },
  ],
  baseline_comparison: {
    strategy_name: "Top Historical Reach (Proxy; Subscriber Counts Unavailable)",
    creators_selected: 2,
    allocated_budget_inr: 990_000,
    unallocated_budget_inr: 10_000,
    predicted_gross_median_views: 11_000_000,
    actual_or_backtest_views: null,
    delta_vs_baseline_pct: 16.36,
    note: "Proxy baseline using historical views.",
  },
  agent_reports: [
    {
      agent_name: "Trend Scout",
      summary: "Education is rising (+11.4% EWMA trajectory).",
      findings: [
        {
          topic: "Education",
          category_name: "Education",
          momentum_direction: "rising",
          trend_classification: "rising",
          historical_growth_pct: 4.2,
          estimated_growth_pct: 11.4,
          forecast_horizon_weeks: 4,
          forecast_median_views: 1_240_000,
          forecast_low_views: 720_000,
          forecast_high_views: 2_140_000,
          evidence_count: 180,
          historical_observations_used: 180,
          data_provenance: "weekly_topic_data.csv (180 observed / 192 calendar weeks)",
        },
      ],
      evidence: ["Evaluated 15 YouTube India Trending categories."],
      confidence: 0.85,
      limitations: ["Trending list only."],
    },
    {
      agent_name: "Influencer Intel",
      summary: "Scored 240 creators with CatBoost P10/P50/P90.",
      findings: [{ creator_id: "CR-2748", prediction_evidence: ["14 prior posts observed."] }],
      evidence: ["Model version catboost_quantile_cqr_v1.0.0."],
      confidence: 0.82,
      limitations: ["Trending posts only."],
    },
    {
      agent_name: "Campaign Auditor",
      summary: "Audited 240 creators.",
      findings: [
        {
          creator_id: "CR-2748",
          trust_classification: "no_significant_anomaly",
          suitability_classification: "strong_fit",
          flags: ["ordinary_variation_clear"],
          anomaly_signals: [],
          audit_notes: [],
          suitability_evidence: ["Primary category matches brief targets ['Education']."],
          missing_metadata: ["Full video audio/visuals omitted."],
        },
      ],
      evidence: ["Cohort medians checked."],
      confidence: 0.84,
      limitations: ["Statistical audit only."],
    },
  ],
  optimization_explanation: "Knapsack optimizer selected 2 creators.",
  pricing_assumptions: ["EXPLICITLY SIMULATED DEMO ASSUMPTION."],
  executive_summary: "Allocated ₹9,95,000 of ₹10,00,000 across 2 creators.",
  limitations: ["Simulated INR prices."],
};

const MOCK_REVISION_6L: CampaignRevisionResponse = {
  revised_plan: {
    ...MOCK_PLAN_10L,
    campaign_id: "CMP-6LREV",
    budget_inr: 600_000,
    total_allocated_inr: 500_000,
    unallocated_inr: 100_000,
    total_creators_selected: 1,
    predicted_gross_median_views: 7_500_000,
    selected_creators: [MOCK_PLAN_10L.selected_creators[0]],
    executive_summary: "Allocated ₹5,00,000 of ₹6,00,000 across 1 creator.",
  },
  previous_plan_summary: {
    campaign_id: "CMP-10LTEST",
    budget_inr: 1_000_000,
    total_allocated_inr: 995_000,
    unallocated_inr: 5_000,
    selected_creator_ids: ["CR-2748", "CR-1627"],
    predicted_gross_median_views: 12_800_000,
  },
  diff: {
    previous_budget_inr: 1_000_000,
    new_budget_inr: 600_000,
    previous_allocated_inr: 995_000,
    new_allocated_inr: 500_000,
    previous_selected_creator_ids: ["CR-2748", "CR-1627"],
    new_selected_creator_ids: ["CR-2748"],
    added_creators: [],
    removed_creators: ["CR-1627"],
    changed_fees: [{ creator_id: "CR-1627", previous_fee_inr: 495_000, new_fee_inr: 0 }],
    predicted_median_views_delta: -5_300_000,
    question_answer: null,
    diff_explanation: "Budget reduced from ₹10,00,000 to ₹6,00,000; removed CR-1627.",
  },
};

const MOCK_REPORT: ModelReportResponse = {
  available: true,
  status: "trained",
  model_version: "catboost_quantile_cqr_v1.0.0",
  target_definition: "near-seven-day observed views (5.0-9.0 days post-publication)",
  dataset_period: "2020-08-12 to 2024-04-15 UTC",
  train_size: 5630,
  validation_size: 1206,
  test_size: 1207,
  model_comparisons: [
    {
      model_name: "CatBoost Strict v2 (P50, All Test)",
      split: "chronological_test",
      mae: 4_796_962,
      rmse: 11_839_174,
      rmsle: 0.769,
      r2: 0.3229,
      r2_log: 0.559,
      mape_pct: 78.9,
      median_ae: 1_523_895,
      spearman_rho: 0.7713,
      sample_size: 1207,
    },
  ],
  recent_average_comparison: {
    baseline_name: "Creator Recent 5-Post Average (5-9d Target Window)",
    window_size: 5,
    target_window_days: "5.0-9.0 days post-publication",
    observability_cutoff_policy:
      "Same creator only, target excluded, date-only 00:00:00Z clamped to 23:59:59Z <= target.published_at.",
    methodology_summary:
      "Arithmetic mean of up to 5 recent observable 5-9d outcomes strictly before target publication.",
    total_test_samples: 1207,
    common_sample_size: 1043,
    unavailable_sample_size: 164,
    unavailable_cold_start_no_snapshots: 51,
    unavailable_no_observable_5_to_9d_outcome: 113,
    baseline_coverage_pct: 86.41,
    covered_creators_count: 359,
    total_test_creators_count: 474,
    history_post_count_distribution: { "0": 164, "1": 97, "2": 71, "3": 64, "4": 63, "5": 748 },
    catboost_all_test: {
      mae: 4_796_962,
      median_ae: 1_523_895,
      rmse: 11_839_174,
      rmsle: 0.769,
      r2: 0.3229,
      r2_log: 0.559,
      mape_pct: 78.9,
      spearman_rho: 0.7713,
      sample_size: 1207,
    },
    catboost_common_subset: {
      mae: 4_981_095,
      median_ae: 1_550_328,
      rmse: 11_739_828,
      rmsle: 0.7398,
      r2: 0.3463,
      r2_log: 0.5827,
      mape_pct: 74.76,
      spearman_rho: 0.7878,
      sample_size: 1043,
    },
    recent_average_baseline: {
      mae: 4_933_612,
      median_ae: 1_638_276,
      rmse: 10_620_605,
      rmsle: 0.7311,
      r2: 0.465,
      r2_log: 0.5926,
      mape_pct: 88.31,
      spearman_rho: 0.7907,
      sample_size: 1043,
    },
    metric_deltas_catboost_minus_baseline: {
      mae_diff: 47483.58,
      median_ae_diff: -87947.73,
      rmsle_diff: 0.008774,
      r2_log_diff: -0.009838,
      spearman_diff: -0.002956,
    },
    honest_takeaway:
      "On the shared 1,043-post subset (86.41% coverage), Creator Recent Average outperforms CatBoost Strict v2 on MAE, RMSLE, log R², and Spearman ρ, while CatBoost covers 100% of test posts and provides CQR intervals.",
  },
  calibration: {
    nominal_coverage: 0.8,
    empirical_coverage: 0.8277,
    raw_empirical_coverage: 0.6487,
    val_raw_coverage: 0.6484,
    val_calibrated_coverage: 0.8018,
    q_hat_log: 0.243918,
    mean_interval_width_views: 15_608_190,
    median_interval_width_views: 9_386_027,
    raw_mean_interval_width_views: 10_937_555,
    quantile_crossing_rate_test: 0.0,
    quantile_crossing_rate_val: 0.0,
    pinball_loss_lower: 654_976.8,
    pinball_loss_median: 2_376_926.0,
    pinball_loss_upper: 1_869_585.4,
    pinball_loss_log: { p10: 0.1141, p50: 0.2868, p90: 0.1421 },
    sample_size: 1207,
  },
  llm_baseline: {
    provider: "none",
    model_id: null,
    prompt_version: "llm_baseline_v2.1.0_strict_prepub",
    prompt_hash: "ea86837fcd015a62c0bb77016e6a7432a74b392d51fd25e7587edf848a1ddf9a",
    temperature: 0.0,
    methodology_summary:
      "Independent zero-shot predictions at temperature=0.0 from strict pre-publication history.",
    missing_env_vars: ["LLM_PROVIDER (openai | gemini | anthropic)", "OPENAI_API_KEY"],
    total_test_samples: 1207,
    sample_size: 1207,
    valid_prediction_count: 0,
    failed_prediction_count: 0,
    coverage_pct: 0.0,
    status: "pending_credentials",
    message: "LLM credentials are not configured.",
    metrics: null,
    catboost_on_llm_subset: {
      mae: 4_796_962,
      median_ae: 1_523_895,
      rmsle: 0.769,
      r2_log: 0.559,
      spearman_rho: 0.7713,
      sample_size: 1207,
      coverage_pct: 100.0,
    },
    recent_baseline_on_llm_subset: {
      mae: 4_933_612,
      median_ae: 1_638_276,
      rmsle: 0.7311,
      r2_log: 0.5926,
      spearman_rho: 0.7907,
      sample_size: 1043,
      coverage_pct: 86.41,
    },
    common_all_three: null,
  },
  segment_evaluation: {
    by_target_age_band: [
      { age_band: "5.0-6.0d", sample_size: 755, empirical_coverage: 0.8106, mean_interval_width: 12_691_170, mae: 2_813_796, rmsle: 0.7154 },
    ],
    by_history_sufficiency: [
      { segment: "5_plus_prior_posts (stronger)", sample_size: 1088, empirical_coverage: 0.831, mae: 4_715_521, median_ae: 1_545_459, rmsle: 0.7257, spearman_rho: 0.8145 },
    ],
    by_category_top: [],
  },
  trend_evaluation: {
    available: true,
    topic_granularity: "15 YouTube India Trending content categories (not open-ended semantic topics)",
    method_name: "Causal Log1p EWMA (alpha=0.25, fast/slow trajectory alpha=0.35/0.12)",
    forecast_horizon_weeks: 4,
    rolling_origins_count: 39,
    origin_range_utc: {
      first_origin: "2023-06-20T00:00:00+00:00",
      last_origin: "2024-03-12T00:00:00+00:00",
    },
    categories_evaluated_count: 15,
    categories_sufficient_cadence_count: 14,
    categories_always_sufficient_count: 13,
    categories_mixed_cadence: ["Category 29"],
    mixed_category_origin_counts: { "Category 29": { sufficient_origins: 4, sparse_origins: 35 } },
    categories_always_sparse: ["Pets & Animals"],
    categories_sparse_or_insufficient: ["Category 29", "Pets & Animals"],
    category_cadence_breakdown:
      "15 total categories across 39 origins: 13 always sufficient, 1 mixed (Category 29), 1 always sparse (Pets & Animals).",
    interval_evaluation: {
      band_type: "uncalibrated_walk_forward_1step_residual_q80",
      is_conformal_calibrated: false,
      nominal_quantile_target_pct: 80.0,
      covered_all: 1507,
      total_all: 2047,
      empirical_coverage_all_pct: 73.62,
      covered_sufficient: 1480,
      total_sufficient: 2015,
      empirical_coverage_sufficient_pct: 73.45,
      covered_1w: 382,
      total_1w: 512,
      empirical_coverage_1w_pct: 74.61,
      mean_relative_width: 1.67,
      note: "Uncalibrated walk-forward residual q80 bands achieve 73.62% out-of-time coverage.",
    },
    mae_delta_vs_naive_pct: -24.04,
    mae_delta_vs_ma4_pct: -12.04,
    model_comparisons: {
      "Trend Scout (Log1p EWMA alpha=0.25)": {
        overall: { mae: 358_321.1, rmse: 836_713.4, smape_pct: 40.81, mase: 0.6119, sample_size: 2047 },
        sufficient_cadence_subset: { mae: 363_442.2, rmse: 845_775.4, smape_pct: 40.14, mase: 0.6119, sample_size: 1995 },
        by_horizon: [
          { horizon_weeks: 1, mae: 356_415.2, rmse: 827_346.6, smape_pct: 40.5, mase: 0.6087, sample_size: 512 },
        ],
      },
      "Naive Baseline (Last Observed Week)": {
        overall: { mae: 471_737.6, rmse: 1_106_387.4, smape_pct: 49.88, mase: 0.8064, sample_size: 2047 },
        sufficient_cadence_subset: { mae: 480_177.2, rmse: 1_118_719.0, smape_pct: 49.26, mase: 0.8087, sample_size: 1995 },
        by_horizon: [
          { horizon_weeks: 1, mae: 454_476.3, rmse: 1_051_255.1, smape_pct: 48.03, mase: 0.7793, sample_size: 512 },
        ],
      },
      "4-Week Moving Average Baseline": {
        overall: { mae: 407_348.2, rmse: 926_510.9, smape_pct: 44.3, mase: 0.6815, sample_size: 2047 },
        sufficient_cadence_subset: { mae: 413_413.2, rmse: 936_411.5, smape_pct: 43.75, mase: 0.6821, sample_size: 1995 },
        by_horizon: [
          { horizon_weeks: 1, mae: 400_983.5, rmse: 917_936.9, smape_pct: 43.54, mase: 0.6725, sample_size: 512 },
        ],
      },
    },
    limitations: ["Categories represent 15 YouTube India Trending content categories."],
  },
  auditor_evaluation: {
    available: true,
    ground_truth_labels_available: false,
    used_trained_ml_classifier: false,
    cutoff_utc: "2024-04-15T23:59:59+00:00",
    cohort_evaluated_count: 2050,
    min_peer_group_size: 15,
    peer_fallback_creator_count: 4,
    review_recommended_rate_pct: 8.2,
    insufficient_evidence_rate_pct: 6.24,
    limitations: ["Zero ground-truth fraud labels exist in IN_youtube_trending_data.csv."],
  },
  portfolio_backtest: [
    {
      budget_inr: 1_000_000,
      eval_window_days: 45,
      num_cutoffs: 8,
      pricing_model_version: "sim_cpm_inr_v1.0.0",
      pricing_is_simulated: true,
      subscriber_baseline_status: {
        subscriber_baseline_available: false,
        proxy_strategy_name: "Top Historical Reach (Proxy)",
        reason: "No historical subscriber counts in CSV.",
        missing_data_requirement: "Requires verified point-in-time subscriber snapshots recorded <= cutoff.",
      },
      aggregate_summary: {
        optimized: {
          total_selected_slots: 40,
          total_observed_posts: 13,
          unique_selected_creators: 25,
          portfolio_observation_coverage: 0.325,
          total_simulated_spend_inr: 7_958_000,
          total_unallocated_inr: 42_000,
          total_realized_gross_views: 444_409_927,
          realized_views_per_1000_inr: 55_844.4,
        },
        baseline_proxy: {
          strategy_name: "Top Historical Reach (Proxy)",
          total_selected_slots: 24,
          total_observed_posts: 14,
          unique_selected_creators: 8,
          portfolio_observation_coverage: 0.5833,
          total_simulated_spend_inr: 7_893_000,
          total_unallocated_inr: 107_000,
          total_realized_gross_views: 537_355_727,
          realized_views_per_1000_inr: 68_080.0,
        },
        views_per_1000_inr_delta_pct: -17.97,
      },
      cutoffs: [
        {
          cutoff_utc: "2023-07-01T00:00:00+00:00",
          evaluation_window_end_utc: "2023-08-15T00:00:00+00:00",
          candidate_pool_size: 254,
          optimized: { selected_creators: 5, allocated_inr: 1_000_000, unallocated_inr: 0, predicted_gross_median_views: 79_000_000, observed_post_count: 2, unobserved_creator_count: 3, observation_coverage: 0.4, realized_gross_views: 37_451_598, realized_views_per_1000_inr: 37_451.6 },
          baseline_proxy: { strategy_name: "Top Historical Reach (Proxy)", selected_creators: 3, allocated_inr: 993_000, unallocated_inr: 7_000, observed_post_count: 2, unobserved_creator_count: 1, observation_coverage: 0.6667, realized_gross_views: 53_614_966, realized_views_per_1000_inr: 53_992.9 },
        },
      ],
      limitations: ["Trending dataset caveat."],
    },
  ],
  feature_importance: [{ feature_name: "prev_5_mean_views", importance: 21.33 }],
  limitations: ["Trending-list selection bias."],
  message: "Evaluated.",
};

const MOCK_CREATORS: CreatorsResponse = {
  available: true,
  dataset_period: "2020-08-12 to 2024-04-15 UTC",
  total_count: 100,
  creators: [],
  limitations: [],
  message: "Loaded",
};

function setupFetchMock(overrides?: { planError?: boolean; planDelayMs?: number }) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/health")) {
      return new Response(JSON.stringify(MOCK_HEALTH), { status: 200 });
    }
    if (url.endsWith("/api/model/report")) {
      return new Response(JSON.stringify(MOCK_REPORT), { status: 200 });
    }
    if (url.includes("/api/creators")) {
      return new Response(JSON.stringify(MOCK_CREATORS), { status: 200 });
    }
    if (url.endsWith("/api/campaign/plan")) {
      if (overrides?.planDelayMs) {
        await new Promise((r) => setTimeout(r, overrides.planDelayMs));
      }
      if (overrides?.planError) {
        return new Response(
          JSON.stringify({ detail: { code: "INFEASIBLE_BUDGET", message: "Budget too low." } }),
          { status: 422 }
        );
      }
      return new Response(JSON.stringify(MOCK_PLAN_10L), { status: 200 });
    }
    if (url.endsWith("/api/campaign/revise")) {
      return new Response(JSON.stringify(MOCK_REVISION_6L), { status: 200 });
    }
    return new Response("Not Found", { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("SPEND IT RIGHT Frontend", () => {
  it("formats INR values using Indian numbering", () => {
    expect(formatInr(1_000_000)).toBe("₹10,00,000");
    expect(formatInr(600_000)).toBe("₹6,00,000");
  });

  it("validates brief and budget before API submission", async () => {
    const fetchMock = setupFetchMock();
    render(<App />);

    const submitBtn = screen.getByRole("button", { name: /Generate Campaign Plan/i });
    fireEvent.click(submitBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent(/at least 10 characters/i);

    const briefBox = screen.getByLabelText(/Campaign Brief/i);
    fireEvent.change(briefBox, { target: { value: "Valid sunscreen campaign brief for India." } });
    const budgetBox = screen.getByLabelText(/Campaign Budget \(INR\)/i);
    fireEvent.change(budgetBox, { target: { value: "0" } });
    fireEvent.click(submitBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent(/positive campaign budget/i);
    expect(fetchMock).not.toHaveBeenCalledWith(expect.stringContaining("/api/campaign/plan"), expect.anything());
  });

  it("shows API error gracefully on infeasible budget", async () => {
    setupFetchMock({ planError: true });
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /Skincare launch/i }));
    fireEvent.click(screen.getByRole("button", { name: /Generate Campaign Plan/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Budget too low.");
  });

  it("runs full ₹10L plan, opens creator detail panel, and revises to ₹6L", async () => {
    setupFetchMock({ planDelayMs: 40 });
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /Skincare launch/i }));
    fireEvent.click(screen.getByRole("button", { name: /Generate Campaign Plan/i }));

    expect(screen.getByRole("button", { name: /Optimizing Plan/i })).toBeDisabled();

    // Workspace renders INR values and creators
    expect((await screen.findAllByText(/CMP-10LTEST/i)).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("₹10,00,000").length).toBeGreaterThanOrEqual(1);
    const creatorCells = screen.getAllByText("CR-2748");
    expect(creatorCells.length).toBeGreaterThanOrEqual(1);

    // Clicking creator opens detail side panel
    fireEvent.click(screen.getByLabelText("Inspect CR-2748"));
    expect(await screen.findByLabelText(/Creator details for CR-2748/i)).toBeInTheDocument();
    expect(screen.getByText(/High risk-adjusted ROI in Education/i)).toBeInTheDocument();
    expect(screen.getByText(/Next-4w weekly category median forecast/i)).toBeInTheDocument();
    expect(screen.getByText(/Three-Agent Coordination & Arbitration/i)).toBeInTheDocument();
    expect(screen.getByText(/Disagreement Resolved:/i)).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Close creator details"));

    // Expand rejected candidates & check Decision Copilot reject suggestion
    fireEvent.click(screen.getByRole("button", { name: /Inspect Top Rejected Candidates/i }));
    expect(await screen.findByText(/Trend\/prediction signals cannot override explicit campaign\/topic conflict/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Why did you reject CR-009\?/i })).toBeInTheDocument();

    // Revise to ₹6 lakh via Decision Copilot
    const revInput = screen.getByLabelText("Revision instruction");
    fireEvent.change(revInput, { target: { value: "Reduce the budget to ₹6 lakh." } });
    fireEvent.click(screen.getByRole("button", { name: /Apply Revision/i }));

    expect((await screen.findAllByText(/CMP-6LREV/i)).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Budget reduced from ₹10,00,000 to ₹6,00,000/i)).toBeInTheDocument();
  });

  it("renders Model Evidence with pending LLM baseline and Portfolio Backtest with caveats via mobile nav", async () => {
    setupFetchMock();
    render(<App />);

    // Open mobile nav drawer and navigate to Model Evidence
    fireEvent.click(screen.getByLabelText("Toggle navigation"));
    const evidenceButtons = screen.getAllByRole("button", { name: /Model Evidence/i });
    fireEvent.click(evidenceButtons[0]);

    expect(await screen.findByText(/Model Evidence & Calibration Report/i)).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: /Does AI outperform a creator's own recent average\?/i })
    ).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: /How does our trained model compare with an LLM\?/i })
    ).toBeInTheDocument();
    expect(screen.getAllByText(/86\.41%/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/0\.7311/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/0\.7907/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/Pending Credentials/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/82\.8%|82\.77%/i)).toBeInTheDocument();
    expect(
      screen.getByRole("heading", {
        name: /Does Trend Scout forecast category trajectories better than simple baselines\?/i,
      })
    ).toBeInTheDocument();
    expect(screen.getByText(/-24\.04%/i)).toBeInTheDocument();
    expect(screen.getByText(/Mixed: Category 29/i)).toBeInTheDocument();
    expect(screen.getByText(/Always sparse: Pets & Animals/i)).toBeInTheDocument();
    expect(screen.getByText(/73\.6%/i)).toBeInTheDocument();
    expect(screen.getByText(/40\.81%/i)).toBeInTheDocument();
    expect(screen.queryByText(/4081\.0%/i)).not.toBeInTheDocument();
    expect(
      screen.getByRole("heading", {
        name: /Rule-Based Numerical Trust & Metadata Suitability Audit/i,
      })
    ).toBeInTheDocument();
    expect(screen.getByText(/8\.20%/i)).toBeInTheDocument();
    expect(screen.getByText(/6\.24%/i)).toBeInTheDocument();
    expect(screen.getByText(/No Ground-Truth Fraud Labels/i)).toBeInTheDocument();

    // Navigate to Portfolio Backtest
    const backtestButtons = screen.getAllByRole("button", { name: /Portfolio Backtest/i });
    fireEvent.click(backtestButtons[0]);

    expect(
      await screen.findByText(/The underlying dataset contains trending videos rather than every published video/i)
    ).toBeInTheDocument();
    expect(screen.getAllByText(/Top Historical Reach \(Proxy\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Reach Proxy \(No Followers Data\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Requires verified point-in-time subscriber snapshots/i)).toBeInTheDocument();
  });

  it("classifies transient Render gateway errors separately from application 503 MODEL_NOT_READY", () => {
    expect(isTransientConnectionError(new ApiClientError("net", 0, "NETWORK_ERROR"))).toBe(true);
    expect(isTransientConnectionError(new ApiClientError("timeout", 408, "TIMEOUT"))).toBe(true);
    expect(isTransientConnectionError(new ApiClientError("bad gw", 502, "HTTP_ERROR"))).toBe(true);
    expect(isTransientConnectionError(new ApiClientError("render waking", 503, "HTTP_ERROR"))).toBe(true);
    expect(
      isTransientConnectionError(new ApiClientError("not trained", 503, "MODEL_NOT_READY"))
    ).toBe(false);
    expect(
      isTransientConnectionError(new ApiClientError("bad budget", 422, "INFEASIBLE_BUDGET"))
    ).toBe(false);
    expect(API_TIMEOUTS_MS.coldStart).toBeGreaterThanOrEqual(90_000);
  });

  it("shows Waking up state during transient cold-start failures and recovers to Online", async () => {
    let healthCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        healthCalls += 1;
        if (healthCalls === 1) {
          return new Response("Service waking up", { status: 503 });
        }
        return new Response(JSON.stringify(MOCK_HEALTH), { status: 200 });
      }
      if (url.endsWith("/api/model/report")) {
        return new Response(JSON.stringify(MOCK_REPORT), { status: 200 });
      }
      if (url.includes("/api/creators")) {
        return new Response(JSON.stringify(MOCK_CREATORS), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App wakeBaseDelayMs={10} slowNoticeDelayMs={5} wakeMaxTotalMs={5_000} />);

    expect(await screen.findByText(/Waking up Spend It Right\.\.\./i)).toBeInTheDocument();
    expect(screen.getByTestId("backend-status-label")).toHaveTextContent("Waking up");

    expect(await screen.findByText(/CatBoost Quantile Models & Historical Cohort Ready/i)).toBeInTheDocument();
    expect(screen.getByTestId("backend-status-label")).toHaveTextContent("Online");
    expect(healthCalls).toBe(2);
  });

  it("transitions to Connection unavailable when retries fail, preserves brief, and recovers on Retry", async () => {
    let allowHealth = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        if (!allowHealth) {
          throw new TypeError("Failed to fetch");
        }
        return new Response(JSON.stringify(MOCK_HEALTH), { status: 200 });
      }
      if (url.endsWith("/api/model/report")) {
        return new Response(JSON.stringify(MOCK_REPORT), { status: 200 });
      }
      if (url.includes("/api/creators")) {
        return new Response(JSON.stringify(MOCK_CREATORS), { status: 200 });
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <App
        wakeBaseDelayMs={5}
        slowNoticeDelayMs={2}
        wakeMaxAttempts={2}
        wakeMaxTotalMs={2_000}
      />
    );

    const briefBox = screen.getByLabelText(/Campaign Brief/i) as HTMLTextAreaElement;
    fireEvent.change(briefBox, {
      target: { value: "Launching an Ayurvedic skincare range across tier-1 Indian cities." },
    });
    const budgetBox = screen.getByLabelText(/Campaign Budget \(INR\)/i) as HTMLInputElement;
    fireEvent.change(budgetBox, { target: { value: "850000" } });

    await waitFor(() =>
      expect(screen.getByTestId("backend-status-label")).toHaveTextContent(
        "Connection unavailable"
      )
    );
    expect(screen.getByRole("button", { name: /Retry Connection/i })).toBeInTheDocument();
    expect(briefBox.value).toContain("Ayurvedic skincare range");
    expect(budgetBox.value).toBe("850000");

    allowHealth = true;
    fireEvent.click(screen.getByRole("button", { name: /Retry Connection/i }));

    expect(await screen.findByText(/CatBoost Quantile Models & Historical Cohort Ready/i)).toBeInTheDocument();
    expect(screen.getByTestId("backend-status-label")).toHaveTextContent("Online");
    expect(briefBox.value).toContain("Ayurvedic skincare range");
    expect(budgetBox.value).toBe("850000");
  });

  it("never blindly retries non-idempotent POST plan requests and uses 90s cold-start timeout", async () => {
    let planCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        return new Response(JSON.stringify(MOCK_HEALTH), { status: 200 });
      }
      if (url.endsWith("/api/model/report")) {
        return new Response(JSON.stringify(MOCK_REPORT), { status: 200 });
      }
      if (url.includes("/api/creators")) {
        return new Response(JSON.stringify(MOCK_CREATORS), { status: 200 });
      }
      if (url.endsWith("/api/campaign/plan")) {
        planCalls += 1;
        return new Response("Bad Gateway", { status: 502 });
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    // Direct API test confirms coldStart timeout is 90s and POST runs once without blind retry
    const timeoutSpy = vi.spyOn(globalThis, "setTimeout");
    await expect(
      createCampaignPlan(
        { brief: "Launch test campaign in India with ₹10 lakh budget.", budget_inr: 1_000_000 },
        { coldStart: true }
      )
    ).rejects.toThrow(/502/);
    expect(planCalls).toBe(1);
    expect(timeoutSpy).toHaveBeenCalledWith(expect.any(Function), API_TIMEOUTS_MS.coldStart);
    timeoutSpy.mockRestore();

    planCalls = 0;
    render(<App wakeBaseDelayMs={5} slowNoticeDelayMs={5} />);
    await screen.findByText(/CatBoost Quantile Models & Historical Cohort Ready/i);

    fireEvent.click(screen.getByRole("button", { name: /Skincare launch/i }));
    fireEvent.click(screen.getByRole("button", { name: /Generate Campaign Plan/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/brief and budget are preserved/i);
    expect(planCalls).toBe(1);
    expect((screen.getByLabelText(/Campaign Brief/i) as HTMLTextAreaElement).value).toContain(
      "affordable sunscreen"
    );
  });
});
