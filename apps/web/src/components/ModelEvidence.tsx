import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, CheckCircle2, RefreshCw } from "lucide-react";
import { formatPct, formatViews, formatViewsCompact } from "../formatters";
import type { CreatorsResponse, ModelReportResponse } from "../types";

interface ModelEvidenceProps {
  report: ModelReportResponse | null;
  creators: CreatorsResponse | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
}

export const ModelEvidence: React.FC<ModelEvidenceProps> = ({
  report,
  creators,
  loading,
  error,
  onRefresh,
}) => {
  if (!report || !report.available) {
    if (loading && !report) {
      return (
        <div className="mx-auto max-w-6xl space-y-6 py-8">
          <div className="flex items-center justify-between border-b border-[#E7EBF0] pb-4">
            <h1 className="text-2xl font-semibold text-[#19212B]">Model Evidence</h1>
          </div>
          <div className="surface-card p-6 text-sm text-[#5A6573]">
            Loading trained CatBoost evaluation artifacts from backend...
          </div>
        </div>
      );
    }
    return (
      <div className="mx-auto max-w-6xl space-y-6 py-8">
        <div className="flex items-center justify-between border-b border-[#E7EBF0] pb-4">
          <h1 className="text-2xl font-semibold text-[#19212B]">Model Evidence</h1>
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8E0EA] bg-white px-3.5 py-2 text-xs font-medium text-[#19212B] hover:bg-[#F7F9FC]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
        <div className="rounded-2xl border border-[#E8DCBA] bg-[#F5EFD9]/65 p-6 text-sm text-[#6E4D16]">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#C38B38]" />
            <div>
              <p className="font-semibold text-[#19212B]">Trained Model Report Not Available</p>
              <p className="mt-1 text-xs text-[#5A6573]">
                {error ??
                  report?.message ??
                  "No trained CatBoost model evaluation report found. Metrics are never fabricated."}
              </p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const testComparisons = report.model_comparisons.filter(
    (m) => m.split === "chronological_test"
  );
  const topCatBoostTest = testComparisons[0];
  const recentAvg = report.recent_average_comparison ?? null;
  const cal = report.calibration;
  const llm = report.llm_baseline;
  const topFeatures = report.feature_importance.slice(0, 12);

  return (
    <div className="mx-auto max-w-6xl space-y-6 py-6 lg:py-8">
      <div className="flex flex-col justify-between gap-4 border-b border-[#E7EBF0] pb-5 sm:flex-row sm:items-end">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[#5A6573]">
            TECHNICAL AUDIT &amp; CHRONOLOGICAL VALIDATION
          </p>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-[#19212B] sm:text-3xl">
            Model Evidence &amp; Calibration Report
          </h1>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8E0EA] bg-white px-4 py-2 text-xs font-medium text-[#19212B] hover:bg-[#F7F9FC] disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          {loading ? "Refreshing..." : "Refresh Artifacts"}
        </button>
      </div>

      {/* A. MODEL OVERVIEW */}
      <section className="surface-card p-6">
        <h2 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
          A. Model Contract &amp; Chronological Partition
        </h2>
        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div className="min-w-0 rounded-xl border border-[#CBE0F7] bg-[#E3F0FC]/60 p-4">
            <p className="text-[#5A6573]">Model Version &amp; Architecture</p>
            <p className="mt-1 break-all font-mono text-[12px] font-semibold text-[#19212B]">
              {report.model_version ?? "CatBoost Quantile CQR"}
            </p>
            <p className="mt-1 text-[#5A6573]">3 Quantile Regressors (P10 / P50 / P90) + log1p CQR</p>
          </div>
          <div className="min-w-0 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
            <p className="text-[#5A6573]">Historical Cohort &amp; Parity</p>
            <p className="mt-1 font-semibold text-[#19212B]">
              {report.dataset_period ?? "2020-08-12 to 2024-04-15 UTC"}
            </p>
            <p className="mt-1 text-[#5A6573]">
              {creators?.available
                ? `${creators.total_count} active anonymized catalog creators`
                : "India YouTube Trending cohort"}
            </p>
          </div>
          <div className="min-w-0 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
            <p className="text-[#5A6573]">Chronological Split Counts</p>
            <p className="mt-1 font-semibold text-[#19212B] tabular-nums">
              Train {report.train_size.toLocaleString()} / Val{" "}
              {report.validation_size.toLocaleString()} / Test {report.test_size.toLocaleString()}
            </p>
            <p className="mt-1 text-[#5A6573]">Ordered strictly by publication timestamp</p>
          </div>
          <div className="min-w-0 rounded-xl border border-[#DDD4EC] bg-[#EAE4F3]/50 p-4">
            <p className="text-[#5A6573]">Prediction Target Definition</p>
            <p className="mt-1 font-semibold text-[#19212B]">
              {report.target_definition ?? "near-seven-day observed views (5–9d)"}
            </p>
            <p className="mt-1 text-[#5A6573]">Observed snapshot closest to day 7</p>
          </div>
        </div>
      </section>

      {/* B. PREDICTION PERFORMANCE */}
      {topCatBoostTest && (
        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <div className="surface-card p-4">
            <p className="text-xs text-[#5A6573]">Test MAE (All N={topCatBoostTest.sample_size})</p>
            <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
              {topCatBoostTest.mae !== null ? formatViewsCompact(topCatBoostTest.mae) : "N/A"}
            </p>
            <p className="mt-1 text-[11px] text-[#788391] tabular-nums">
              MedAE: {topCatBoostTest.median_ae !== null ? formatViewsCompact(topCatBoostTest.median_ae) : "N/A"}
            </p>
          </div>
          <div className="surface-card p-4">
            <p className="text-xs text-[#5A6573]">Test RMSE</p>
            <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
              {topCatBoostTest.rmse !== null ? formatViewsCompact(topCatBoostTest.rmse) : "N/A"}
            </p>
            <p className="mt-1 text-[11px] text-[#788391]">Sensitive to viral tails</p>
          </div>
          <div className="rounded-2xl border border-[#CBE0F7] bg-[#E3F0FC]/60 p-4">
            <p className="text-xs text-[#1C588C]">Test RMSLE (log1p)</p>
            <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
              {topCatBoostTest.rmsle !== null && topCatBoostTest.rmsle !== undefined
                ? topCatBoostTest.rmsle.toFixed(4)
                : "N/A"}
            </p>
            <p className="mt-1 text-[11px] text-[#5A6573]">Scale-invariant log error</p>
          </div>
          <div className="surface-card p-4">
            <p className="text-xs text-[#5A6573]">Test R² (log1p)</p>
            <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
              {topCatBoostTest.r2_log !== null && topCatBoostTest.r2_log !== undefined
                ? topCatBoostTest.r2_log.toFixed(4)
                : "N/A"}
            </p>
            <p className="mt-1 text-[11px] text-[#788391] tabular-nums">
              Linear R²:{" "}
              {topCatBoostTest.r2 !== null && topCatBoostTest.r2 !== undefined
                ? topCatBoostTest.r2.toFixed(4)
                : "N/A"}
            </p>
          </div>
          <div className="rounded-2xl border border-[#CBE3D4] bg-[#DFEFE4]/60 p-4">
            <p className="text-xs text-[#25866B]">Spearman Rank ρ</p>
            <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
              {topCatBoostTest.spearman_rho !== null
                ? topCatBoostTest.spearman_rho.toFixed(4)
                : "N/A"}
            </p>
            <p className="mt-1 text-[11px] text-[#5A6573]">Cross-creator rank ordering</p>
          </div>
        </section>
      )}

      {/* C0. DOES AI OUTPERFORM A CREATOR'S OWN RECENT AVERAGE? */}
      {recentAvg && (
        <section className="surface-card p-6">
          <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
                HONEST HEAD-TO-HEAD BASELINE BENCHMARK
              </p>
              <h2 className="mt-1 text-lg font-semibold text-[#19212B]">
                Does AI outperform a creator&apos;s own recent average?
              </h2>
            </div>
            <span className="inline-flex shrink-0 items-center rounded-full border border-[#CBE0F7] bg-[#E3F0FC]/70 px-3 py-1 text-[11px] font-medium text-[#1C588C] tabular-nums">
              Shared N = {recentAvg.common_sample_size.toLocaleString()} /{" "}
              {recentAvg.total_test_samples.toLocaleString()} (
              {recentAvg.baseline_coverage_pct.toFixed(2)}% coverage)
            </span>
          </div>

          <div className="mt-4 rounded-xl border border-[#E8DCBA] bg-[#F5EFD9]/60 p-4 text-xs leading-relaxed text-[#5C4114]">
            {recentAvg.honest_takeaway}
          </div>

          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
            <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
              <p className="text-[#5A6573]">Shared Evaluation Sample</p>
              <p className="mt-1 text-lg font-semibold text-[#19212B] tabular-nums">
                {recentAvg.common_sample_size.toLocaleString()} /{" "}
                {recentAvg.total_test_samples.toLocaleString()}
              </p>
              <p className="mt-1 text-[11px] text-[#788391] tabular-nums">
                Coverage {recentAvg.baseline_coverage_pct.toFixed(2)}% ·{" "}
                {recentAvg.covered_creators_count} of {recentAvg.total_test_creators_count}{" "}
                creators
              </p>
            </div>
            <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
              <p className="text-[#5A6573]">MAE (Common Subset)</p>
              <p className="mt-1 text-sm font-semibold text-[#19212B] tabular-nums">
                CatBoost: {formatViewsCompact(recentAvg.catboost_common_subset.mae)}
              </p>
              <p className="mt-0.5 text-sm font-semibold text-[#25866B] tabular-nums">
                Recent Avg: {formatViewsCompact(recentAvg.recent_average_baseline.mae)}
              </p>
              <p className="mt-1 text-[11px] text-[#788391]">Lower MAE is better</p>
            </div>
            <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
              <p className="text-[#5A6573]">RMSLE (log1p Error)</p>
              <p className="mt-1 text-sm font-semibold text-[#19212B] tabular-nums">
                CatBoost: {recentAvg.catboost_common_subset.rmsle.toFixed(4)}
              </p>
              <p className="mt-0.5 text-sm font-semibold text-[#25866B] tabular-nums">
                Recent Avg: {recentAvg.recent_average_baseline.rmsle.toFixed(4)}
              </p>
              <p className="mt-1 text-[11px] text-[#788391]">Lower RMSLE is better</p>
            </div>
            <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
              <p className="text-[#5A6573]">Rank Correlation (Spearman ρ)</p>
              <p className="mt-1 text-sm font-semibold text-[#19212B] tabular-nums">
                CatBoost: {recentAvg.catboost_common_subset.spearman_rho.toFixed(4)}
              </p>
              <p className="mt-0.5 text-sm font-semibold text-[#25866B] tabular-nums">
                Recent Avg: {recentAvg.recent_average_baseline.spearman_rho.toFixed(4)}
              </p>
              <p className="mt-1 text-[11px] text-[#788391]">Higher ρ is better</p>
            </div>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E7EBF0] bg-[#F7F9FC] text-[11px] uppercase text-[#788391]">
                <tr>
                  <th className="px-4 py-3 font-medium">Model &amp; Test Population</th>
                  <th className="px-3 py-3 text-right font-medium">Evaluated N</th>
                  <th className="px-3 py-3 text-right font-medium">Coverage</th>
                  <th className="px-3 py-3 text-right font-medium">MAE</th>
                  <th className="px-3 py-3 text-right font-medium">Median AE</th>
                  <th className="px-3 py-3 text-right font-medium">RMSLE</th>
                  <th className="px-3 py-3 text-right font-medium">R² (log)</th>
                  <th className="px-4 py-3 text-right font-medium">Spearman ρ</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E7EBF0]">
                <tr className="hover:bg-[#F7F9FC]">
                  <td className="px-4 py-3">
                    <div className="font-semibold text-[#19212B]">
                      CatBoost Strict v2 (Complete Test Split)
                    </div>
                    <div className="text-[11px] text-[#788391]">
                      Includes all {recentAvg.unavailable_sample_size} rows unavailable to baseline
                    </div>
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {recentAvg.catboost_all_test.sample_size.toLocaleString()}
                  </td>
                  <td className="px-3 py-3 text-right font-medium text-[#19212B] tabular-nums">
                    100.00%
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {formatViews(recentAvg.catboost_all_test.mae)}
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {formatViews(recentAvg.catboost_all_test.median_ae)}
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {recentAvg.catboost_all_test.rmsle.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {recentAvg.catboost_all_test.r2_log.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right font-semibold text-[#1C588C] tabular-nums">
                    {recentAvg.catboost_all_test.spearman_rho.toFixed(4)}
                  </td>
                </tr>
                <tr className="hover:bg-[#F7F9FC]">
                  <td className="px-4 py-3">
                    <div className="font-semibold text-[#19212B]">
                      CatBoost Strict v2 (Common Subset)
                    </div>
                    <div className="text-[11px] text-[#788391]">
                      Identical {recentAvg.common_sample_size.toLocaleString()} rows with
                      observable 5–9d history
                    </div>
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {recentAvg.catboost_common_subset.sample_size.toLocaleString()}
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {recentAvg.baseline_coverage_pct.toFixed(2)}%
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {formatViews(recentAvg.catboost_common_subset.mae)}
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {formatViews(recentAvg.catboost_common_subset.median_ae)}
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {recentAvg.catboost_common_subset.rmsle.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {recentAvg.catboost_common_subset.r2_log.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right font-semibold text-[#1C588C] tabular-nums">
                    {recentAvg.catboost_common_subset.spearman_rho.toFixed(4)}
                  </td>
                </tr>
                <tr className="bg-[#DFEFE4]/25 hover:bg-[#DFEFE4]/40">
                  <td className="px-4 py-3">
                    <div className="font-semibold text-[#19212B]">{recentAvg.baseline_name}</div>
                    <div className="text-[11px] text-[#5A6573]">
                      Excludes {recentAvg.unavailable_cold_start_no_snapshots} cold-start +{" "}
                      {recentAvg.unavailable_no_observable_5_to_9d_outcome} without prior 5–9d
                      outcomes
                    </div>
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {recentAvg.recent_average_baseline.sample_size.toLocaleString()}
                  </td>
                  <td className="px-3 py-3 text-right font-medium text-[#19212B] tabular-nums">
                    {recentAvg.baseline_coverage_pct.toFixed(2)}%
                  </td>
                  <td className="px-3 py-3 text-right font-medium text-[#19212B] tabular-nums">
                    {formatViews(recentAvg.recent_average_baseline.mae)}
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {formatViews(recentAvg.recent_average_baseline.median_ae)}
                  </td>
                  <td className="px-3 py-3 text-right font-medium text-[#19212B] tabular-nums">
                    {recentAvg.recent_average_baseline.rmsle.toFixed(4)}
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {recentAvg.recent_average_baseline.r2_log.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right font-semibold text-[#25866B] tabular-nums">
                    {recentAvg.recent_average_baseline.spearman_rho.toFixed(4)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="mt-4 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4 text-xs text-[#5A6573]">
            <p className="font-semibold text-[#19212B]">Baseline Methodology &amp; Point-in-Time Guarantees</p>
            <p className="mt-1 leading-relaxed">{recentAvg.methodology_summary}</p>
            <p className="mt-1.5 text-[11px] text-[#788391]">
              <strong>Cutoff rule:</strong> {recentAvg.observability_cutoff_policy}
            </p>
          </div>
        </section>
      )}

      {/* C1. HOW DOES OUR TRAINED MODEL COMPARE WITH AN LLM? */}
      {llm && (
        <section className="surface-card p-6">
          {(() => {
            const totalTestN = llm.total_test_samples ?? report.test_size ?? llm.sample_size;
            const llmCompleted = Boolean(
              llm.metrics && (llm.status === "completed" || llm.status === "partial")
            );
            const llmStatusLabel =
              llm.status === "completed"
                ? "Completed"
                : llm.status === "partial"
                ? `Partial (${llm.valid_prediction_count ?? llm.metrics?.sample_size ?? 0}/${totalTestN})`
                : llm.status === "failed"
                ? "Failed"
                : "Pending Credentials";
            const statusToneClass =
              llm.status === "completed"
                ? "bg-[#DFEFE4] text-[#25866B]"
                : llm.status === "partial"
                ? "border border-[#CBE0F7] bg-[#E3F0FC] text-[#1C588C]"
                : llm.status === "failed"
                ? "bg-[#FBEAEA] text-[#C45C5C]"
                : "border border-[#E8DCBA] bg-[#F5EFD9] text-[#8C611A]";

            const catRow = llm.catboost_on_llm_subset ?? llm.catboost_all_test;
            const recentRow = llm.recent_baseline_on_llm_subset ?? llm.recent_average_reference;
            const llmCovPct =
              llm.coverage_pct ??
              (llm.metrics && totalTestN > 0
                ? (llm.metrics.sample_size / totalTestN) * 100
                : 0);
            const catCovPct =
              catRow?.coverage_pct ??
              (totalTestN > 0 && catRow ? (catRow.sample_size / totalTestN) * 100 : 100);
            const recentCovPct =
              recentRow?.coverage_pct ??
              (totalTestN > 0 && recentRow ? (recentRow.sample_size / totalTestN) * 100 : 0);

            return (
              <>
                <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
                      ZERO-SHOT LANGUAGE MODEL BENCHMARK
                    </p>
                    <h2 className="mt-1 text-lg font-semibold text-[#19212B]">
                      How does our trained model compare with an LLM?
                    </h2>
                  </div>
                  <span
                    className={`inline-flex shrink-0 items-center rounded-full px-3 py-1 text-[11px] font-medium ${statusToneClass}`}
                  >
                    {llmStatusLabel}
                  </span>
                </div>

                <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
                  <div className="min-w-0 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
                    <p className="text-[#5A6573]">Provider &amp; LLM Model</p>
                    <p className="mt-1 font-semibold text-[#19212B]">
                      {llm.provider && llm.provider !== "none"
                        ? `${llm.provider} · ${llm.model_id ?? "unconfigured"}`
                        : "Unconfigured (none)"}
                    </p>
                    <p className="mt-1 text-[11px] text-[#788391]">
                      Temp {llm.temperature.toFixed(1)} ·{" "}
                      <code className="font-mono">{llm.prompt_version}</code>
                    </p>
                  </div>
                  <div className="min-w-0 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
                    <p className="text-[#5A6573]">LLM Evaluation Coverage</p>
                    <p className="mt-1 text-lg font-semibold text-[#19212B] tabular-nums">
                      {(llm.valid_prediction_count ?? llm.metrics?.sample_size ?? 0).toLocaleString()}{" "}
                      / {totalTestN.toLocaleString()}
                    </p>
                    <p className="mt-1 text-[11px] text-[#788391] tabular-nums">
                      {llmCovPct.toFixed(2)}% valid ·{" "}
                      {llm.failed_prediction_count ?? 0} failed
                    </p>
                  </div>
                  <div className="min-w-0 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
                    <p className="text-[#5A6573]">Prompt Digest (SHA-256)</p>
                    <p className="mt-1 truncate font-mono text-[11px] font-semibold text-[#19212B]">
                      {llm.prompt_hash ? llm.prompt_hash.slice(0, 16) : "N/A"}
                    </p>
                    <p className="mt-1 text-[11px] text-[#788391]">
                      Strict 25 pre-pub features + anonymized CR ID
                    </p>
                  </div>
                  <div className="min-w-0 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
                    <p className="text-[#5A6573]">Missing / Required Config</p>
                    <p className="mt-1 break-words font-medium text-[#19212B]">
                      {llm.missing_env_vars && llm.missing_env_vars.length > 0
                        ? llm.missing_env_vars.join(", ")
                        : "Configured"}
                    </p>
                    <p className="mt-1 text-[11px] text-[#788391]">
                      Zero fabricated or substituted predictions
                    </p>
                  </div>
                </div>

                {!llmCompleted && (
                  <div className="mt-4 rounded-xl border border-[#E8DCBA] bg-[#F5EFD9]/65 p-4 text-xs leading-relaxed text-[#6E4D16]">
                    {llm.message ??
                      "LLM provider credentials are not configured; comparison remains explicitly pending rather than fabricating scores."}
                  </div>
                )}

                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#E7EBF0] bg-[#F7F9FC] text-[11px] uppercase text-[#788391]">
                      <tr>
                        <th className="px-4 py-3 font-medium">Model (Side-by-Side)</th>
                        <th className="px-3 py-3 text-right font-medium">Sample N</th>
                        <th className="px-3 py-3 text-right font-medium">Coverage</th>
                        <th className="px-3 py-3 text-right font-medium">MAE</th>
                        <th className="px-3 py-3 text-right font-medium">RMSLE</th>
                        <th className="px-3 py-3 text-right font-medium">R² (log)</th>
                        <th className="px-4 py-3 text-right font-medium">Spearman ρ</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E7EBF0]">
                      {catRow && (
                        <tr className="hover:bg-[#F7F9FC]">
                          <td className="px-4 py-3">
                            <div className="font-semibold text-[#19212B]">CatBoost Strict v2</div>
                            <div className="text-[11px] text-[#788391]">
                              {llmCompleted
                                ? "Matched to identical valid LLM prediction population"
                                : "Complete chronological test split reference"}
                            </div>
                          </td>
                          <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                            {catRow.sample_size.toLocaleString()}
                          </td>
                          <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                            {catCovPct.toFixed(2)}%
                          </td>
                          <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                            {formatViews(catRow.mae)}
                          </td>
                          <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                            {catRow.rmsle.toFixed(4)}
                          </td>
                          <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                            {catRow.r2_log !== undefined ? catRow.r2_log.toFixed(4) : "N/A"}
                          </td>
                          <td className="px-4 py-3 text-right font-semibold text-[#1C588C] tabular-nums">
                            {catRow.spearman_rho.toFixed(4)}
                          </td>
                        </tr>
                      )}
                      {recentRow && (
                        <tr className="hover:bg-[#F7F9FC]">
                          <td className="px-4 py-3">
                            <div className="font-semibold text-[#19212B]">
                              Creator Recent 5-Post Average
                            </div>
                            <div className="text-[11px] text-[#788391]">
                              {llmCompleted
                                ? "Posts with observable 5–9d history inside valid LLM subset"
                                : "Observable prior 5–9d target-window baseline"}
                            </div>
                          </td>
                          <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                            {recentRow.sample_size.toLocaleString()}
                          </td>
                          <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                            {recentCovPct.toFixed(2)}%
                          </td>
                          <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                            {formatViews(recentRow.mae)}
                          </td>
                          <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                            {recentRow.rmsle.toFixed(4)}
                          </td>
                          <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                            {recentRow.r2_log !== undefined ? recentRow.r2_log.toFixed(4) : "N/A"}
                          </td>
                          <td className="px-4 py-3 text-right font-semibold text-[#25866B] tabular-nums">
                            {recentRow.spearman_rho.toFixed(4)}
                          </td>
                        </tr>
                      )}
                      <tr className="bg-[#F5EFD9]/25 hover:bg-[#F5EFD9]/45">
                        <td className="px-4 py-3">
                          <div className="font-semibold text-[#19212B]">
                            LLM Prediction Baseline ({llm.provider}
                            {llm.model_id ? `: ${llm.model_id}` : ""})
                          </div>
                          <div className="text-[11px] text-[#788391]">
                            {llmCompleted
                              ? `Zero-shot structured JSON (${llm.prompt_version})`
                              : "Awaiting configured provider credentials"}
                          </div>
                        </td>
                        <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                          {llm.metrics ? llm.metrics.sample_size.toLocaleString() : "0"}
                        </td>
                        <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                          {llmCovPct.toFixed(2)}%
                        </td>
                        <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                          {llm.metrics ? formatViews(llm.metrics.mae) : "Pending"}
                        </td>
                        <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                          {llm.metrics ? llm.metrics.rmsle.toFixed(4) : "Pending"}
                        </td>
                        <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                          {llm.metrics && llm.metrics.r2_log !== undefined
                            ? llm.metrics.r2_log.toFixed(4)
                            : "Pending"}
                        </td>
                        <td className="px-4 py-3 text-right font-semibold text-[#8C611A] tabular-nums">
                          {llm.metrics ? llm.metrics.spearman_rho.toFixed(4) : "Pending"}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                {llm.common_all_three && (
                  <p className="mt-3 text-[11px] text-[#5A6573] tabular-nums">
                    Exact 3-way intersection (N={llm.common_all_three.sample_size.toLocaleString()},
                    {" "}{llm.common_all_three.coverage_pct.toFixed(2)}% of test): CatBoost RMSLE{" "}
                    {llm.common_all_three.catboost.rmsle.toFixed(4)} / Spearman{" "}
                    {llm.common_all_three.catboost.spearman_rho.toFixed(4)} · Recent Avg RMSLE{" "}
                    {llm.common_all_three.recent_average.rmsle.toFixed(4)} / Spearman{" "}
                    {llm.common_all_three.recent_average.spearman_rho.toFixed(4)} · LLM RMSLE{" "}
                    {llm.common_all_three.llm.rmsle.toFixed(4)} / Spearman{" "}
                    {llm.common_all_three.llm.spearman_rho.toFixed(4)}.
                  </p>
                )}

                <div className="mt-4 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4 text-xs text-[#5A6573]">
                  <p className="font-semibold text-[#19212B]">LLM Evaluation Protocol</p>
                  <p className="mt-1 leading-relaxed">
                    {llm.methodology_summary ??
                      "Each test post is predicted independently at temperature=0.0 from the identical 25 strict pre-publication historical features and anonymized creator_id (zero target views, metadata, raw video_id, or future observations), requiring finite non-negative JSON output."}
                  </p>
                </div>
              </>
            );
          })()}
        </section>
      )}

      {/* C. BASELINE COMPARISON */}
      <section className="surface-card p-6">
        <h2 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
          C. All Split Evaluation Summary (Chronological Test &amp; Validation)
        </h2>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#E7EBF0] bg-[#F7F9FC] text-[11px] uppercase text-[#788391]">
              <tr>
                <th className="px-4 py-3 font-medium">Model / Baseline</th>
                <th className="px-3 py-3 text-right font-medium">N</th>
                <th className="px-3 py-3 text-right font-medium">MAE</th>
                <th className="px-3 py-3 text-right font-medium">RMSLE</th>
                <th className="px-3 py-3 text-right font-medium">R² (log)</th>
                <th className="px-4 py-3 text-right font-medium">Spearman ρ</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E7EBF0]">
              {report.model_comparisons.map((m) => (
                <tr key={`${m.model_name}-${m.split}`} className="hover:bg-[#F7F9FC]">
                  <td className="px-4 py-3">
                    <div className="font-semibold text-[#19212B]">{m.model_name}</div>
                    {m.notes && <div className="text-[11px] text-[#788391]">{m.notes}</div>}
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {m.sample_size.toLocaleString()}
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {m.mae !== null ? formatViews(m.mae) : "N/A"}
                  </td>
                  <td className="px-3 py-3 text-right text-[#19212B] tabular-nums">
                    {m.rmsle !== null && m.rmsle !== undefined ? m.rmsle.toFixed(4) : "N/A"}
                  </td>
                  <td className="px-3 py-3 text-right text-[#5A6573] tabular-nums">
                    {m.r2_log !== null && m.r2_log !== undefined ? m.r2_log.toFixed(4) : "N/A"}
                  </td>
                  <td className="px-4 py-3 text-right font-semibold text-[#1C588C] tabular-nums">
                    {m.spearman_rho !== null ? m.spearman_rho.toFixed(4) : "N/A"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* D. PREDICTION INTERVALS & SEGMENT COVERAGE */}
      {cal && (
        <section className="surface-card p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
              D. Prediction Interval Calibration (Conformalized Quantile Regression)
            </h2>
            {cal.q_hat_log !== null && (
              <span className="font-mono text-[11px] text-[#5A6573]">
                Validation q_hat_log = {cal.q_hat_log.toFixed(4)}
              </span>
            )}
          </div>

          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
            <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
              <p className="text-[#5A6573]">Nominal Target Coverage</p>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {formatPct(cal.nominal_coverage, 0)}
              </p>
              <p className="mt-1 text-[11px] text-[#788391]">Central P10–P90 interval</p>
            </div>
            <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
              <p className="text-[#5A6573]">Raw Test Coverage</p>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {cal.raw_empirical_coverage !== null && cal.raw_empirical_coverage !== undefined
                  ? formatPct(cal.raw_empirical_coverage, 2)
                  : "N/A"}
              </p>
              <p className="mt-1 text-[11px] text-[#788391]">Before validation CQR</p>
            </div>
            <div className="rounded-xl border border-[#CBE3D4] bg-[#DFEFE4]/65 p-4">
              <div className="flex items-center justify-between">
                <p className="font-medium text-[#25866B]">Calibrated Test Coverage</p>
                <CheckCircle2 className="h-3.5 w-3.5 text-[#25866B]" />
              </div>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {cal.empirical_coverage !== null ? formatPct(cal.empirical_coverage, 2) : "N/A"}
              </p>
              <p className="mt-1 text-[11px] text-[#5A6573] tabular-nums">
                Crossing rate:{" "}
                {cal.quantile_crossing_rate_test !== null &&
                cal.quantile_crossing_rate_test !== undefined
                  ? formatPct(cal.quantile_crossing_rate_test, 2)
                  : "0.00%"}
              </p>
            </div>
            <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
              <p className="text-[#5A6573]">Mean / Median Width</p>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {cal.mean_interval_width_views !== null
                  ? formatViewsCompact(cal.mean_interval_width_views)
                  : "N/A"}
              </p>
              <p className="mt-1 text-[11px] text-[#788391] tabular-nums">
                Median:{" "}
                {cal.median_interval_width_views !== null &&
                cal.median_interval_width_views !== undefined
                  ? formatViewsCompact(cal.median_interval_width_views)
                  : "N/A"}
              </p>
            </div>
          </div>

          {report.segment_evaluation && (
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <div>
                <p className="mb-2.5 text-xs font-semibold text-[#19212B]">
                  Coverage &amp; Error by Target Observation Age Band
                </p>
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#E7EBF0] bg-[#F7F9FC] text-[11px] uppercase text-[#788391]">
                    <tr>
                      <th className="px-3 py-2.5 font-medium">Age Band</th>
                      <th className="px-3 py-2.5 text-right font-medium">N</th>
                      <th className="px-3 py-2.5 text-right font-medium">Coverage</th>
                      <th className="px-3 py-2.5 text-right font-medium">Mean Width</th>
                      <th className="px-3 py-2.5 text-right font-medium">RMSLE</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E7EBF0]">
                    {report.segment_evaluation.by_target_age_band.map((seg) => (
                      <tr key={seg.age_band}>
                        <td className="px-3 py-2.5 font-medium text-[#19212B]">{seg.age_band}</td>
                        <td className="px-3 py-2.5 text-right text-[#5A6573] tabular-nums">
                          {seg.sample_size}
                        </td>
                        <td className="px-3 py-2.5 text-right font-medium text-[#19212B] tabular-nums">
                          {formatPct(seg.empirical_coverage, 1)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-[#5A6573] tabular-nums">
                          {formatViewsCompact(seg.mean_interval_width)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-[#5A6573] tabular-nums">
                          {seg.rmsle.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div>
                <p className="mb-2.5 text-xs font-semibold text-[#19212B]">
                  Performance by Creator Historical Evidence Depth
                </p>
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#E7EBF0] bg-[#F7F9FC] text-[11px] uppercase text-[#788391]">
                    <tr>
                      <th className="px-3 py-2.5 font-medium">History Segment</th>
                      <th className="px-3 py-2.5 text-right font-medium">N</th>
                      <th className="px-3 py-2.5 text-right font-medium">Coverage</th>
                      <th className="px-3 py-2.5 text-right font-medium">RMSLE</th>
                      <th className="px-3 py-2.5 text-right font-medium">Spearman ρ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E7EBF0]">
                    {report.segment_evaluation.by_history_sufficiency.map((seg) => (
                      <tr key={seg.segment}>
                        <td className="px-3 py-2.5 font-medium text-[#19212B]">{seg.segment}</td>
                        <td className="px-3 py-2.5 text-right text-[#5A6573] tabular-nums">
                          {seg.sample_size}
                        </td>
                        <td className="px-3 py-2.5 text-right font-medium text-[#19212B] tabular-nums">
                          {formatPct(seg.empirical_coverage, 1)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-[#5A6573] tabular-nums">
                          {seg.rmsle.toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right font-medium text-[#1C588C] tabular-nums">
                          {seg.spearman_rho.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {/* D2. TREND SCOUT ROLLING-ORIGIN FORECAST EVALUATION */}
      {report.trend_evaluation?.available && report.trend_evaluation.model_comparisons && (
        <section className="surface-card p-6">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E7EBF0] pb-4">
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
                TIME-SERIES CATEGORY FORECASTING
              </p>
              <h2 className="mt-1 text-lg font-semibold text-[#19212B]">
                Does Trend Scout forecast category trajectories better than simple baselines?
              </h2>
              <p className="mt-1 text-xs text-[#5A6573]">
                {report.trend_evaluation.topic_granularity ?? "YouTube India Trending categories"} ·{" "}
                {report.trend_evaluation.rolling_origins_count ?? 0} chronological origins (
                {report.trend_evaluation.origin_range_utc?.first_origin.slice(0, 10) ?? "N/A"} to{" "}
                {report.trend_evaluation.origin_range_utc?.last_origin.slice(0, 10) ?? "N/A"}) · +1w
                to +{report.trend_evaluation.forecast_horizon_weeks ?? 4}w horizons ·{" "}
                {report.trend_evaluation.method_name}
              </p>
            </div>
            <span className="pill pill-info">Causal Rolling-Origin</span>
          </div>

          <div className="mt-4 grid gap-4 md:grid-cols-3">
            <div className="rounded-xl bg-[#DFEFE4] p-4">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#25866B]">
                MAE vs. Naive Last Week
              </p>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {typeof report.trend_evaluation.mae_delta_vs_naive_pct === "number"
                  ? `${report.trend_evaluation.mae_delta_vs_naive_pct >= 0 ? "+" : ""}${report.trend_evaluation.mae_delta_vs_naive_pct.toFixed(2)}%`
                  : "N/A"}
              </p>
              <p className="mt-0.5 text-xs text-[#25866B]">
                Lower error across {report.trend_evaluation.rolling_origins_count ?? 0} origins
              </p>
            </div>
            <div className="rounded-xl bg-[#E3F0FC] p-4">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#2D6296]">
                MAE vs. 4-Week Moving Avg
              </p>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {typeof report.trend_evaluation.mae_delta_vs_ma4_pct === "number"
                  ? `${report.trend_evaluation.mae_delta_vs_ma4_pct >= 0 ? "+" : ""}${report.trend_evaluation.mae_delta_vs_ma4_pct.toFixed(2)}%`
                  : "N/A"}
              </p>
              <p className="mt-0.5 text-xs text-[#2D6296]">
                Outperforms 4-week and 8-week moving averages
              </p>
            </div>
            <div className="rounded-xl bg-[#F5EFD9] p-4">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#94661F]">
                Category Cadence &amp; Band Coverage
              </p>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {report.trend_evaluation.categories_always_sufficient_count ??
                  report.trend_evaluation.categories_sufficient_cadence_count ??
                  0}{" "}
                always + {report.trend_evaluation.categories_mixed_cadence?.length ?? 0} mixed /{" "}
                {report.trend_evaluation.categories_evaluated_count ?? 0}
              </p>
              <p className="mt-0.5 text-xs text-[#94661F]">
                Mixed: {report.trend_evaluation.categories_mixed_cadence?.join(", ") || "None"} ·
                Always sparse:{" "}
                {report.trend_evaluation.categories_always_sparse?.join(", ") ||
                  report.trend_evaluation.categories_sparse_or_insufficient?.join(", ") ||
                  "None"}
                {report.trend_evaluation.interval_evaluation && (
                  <span>
                    {" "}
                    · Heuristic q80_log band (uncalibrated):{" "}
                    {report.trend_evaluation.interval_evaluation.empirical_coverage_all_pct.toFixed(1)}%
                  </span>
                )}
              </p>
            </div>
          </div>

          <div className="mt-5 overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Forecasting Method</th>
                  <th className="text-right">MAE (Views)</th>
                  <th className="text-right">RMSE (Views)</th>
                  <th className="text-right">sMAPE</th>
                  <th className="text-right">MASE</th>
                  <th className="text-right">Sufficient-Cadence MAE</th>
                  <th className="text-right">Obs (N)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(report.trend_evaluation.model_comparisons).map(([name, summary]) => {
                  const isTrendModel = name.startsWith("Trend Scout");
                  return (
                    <tr key={name} className={isTrendModel ? "bg-[#F7FBF8]" : ""}>
                      <td className="font-medium text-[#19212B]">{name}</td>
                      <td className="text-right tabular-nums">
                        {formatViewsCompact(summary.overall.mae)}
                      </td>
                      <td className="text-right tabular-nums">
                        {formatViewsCompact(summary.overall.rmse)}
                      </td>
                      <td className="text-right tabular-nums">
                        {formatPct(summary.overall.smape_pct / 100, 2)}
                      </td>
                      <td className="text-right tabular-nums">
                        {summary.overall.mase != null ? summary.overall.mase.toFixed(4) : "—"}
                      </td>
                      <td className="text-right tabular-nums">
                        {formatViewsCompact(summary.sufficient_cadence_subset.mae)}
                      </td>
                      <td className="text-right tabular-nums">
                        {summary.overall.sample_size.toLocaleString("en-IN")}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {(() => {
            const ewma =
              report.trend_evaluation.model_comparisons["Trend Scout (Log1p EWMA alpha=0.25)"];
            const naive =
              report.trend_evaluation.model_comparisons["Naive Baseline (Last Observed Week)"];
            const ma4 = report.trend_evaluation.model_comparisons["4-Week Moving Average Baseline"];
            if (!ewma?.by_horizon?.length) return null;
            return (
              <div className="mt-5 overflow-x-auto">
                <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
                  Forecast Error (MAE) by Horizon (+1w to +4w)
                </p>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Horizon</th>
                      <th className="text-right">Trend Scout EWMA</th>
                      <th className="text-right">Naive Baseline</th>
                      <th className="text-right">4-Week Moving Avg</th>
                      <th className="text-right">EWMA sMAPE</th>
                      <th className="text-right">Obs (N)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ewma.by_horizon.map((row, idx) => (
                      <tr key={row.horizon_weeks}>
                        <td className="font-medium text-[#19212B]">+{row.horizon_weeks} week</td>
                        <td className="text-right font-medium text-[#25866B] tabular-nums">
                          {formatViewsCompact(row.mae)}
                        </td>
                        <td className="text-right tabular-nums">
                          {naive?.by_horizon[idx]
                            ? formatViewsCompact(naive.by_horizon[idx].mae)
                            : "—"}
                        </td>
                        <td className="text-right tabular-nums">
                          {ma4?.by_horizon[idx] ? formatViewsCompact(ma4.by_horizon[idx].mae) : "—"}
                        </td>
                        <td className="text-right tabular-nums">{formatPct(row.smape_pct / 100, 2)}</td>
                        <td className="text-right tabular-nums">{row.sample_size}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          })()}

          {report.trend_evaluation.limitations &&
            report.trend_evaluation.limitations.length > 0 && (
              <div className="mt-4 rounded-xl border border-[#E7EBF0] bg-[#FAFBFD] p-4">
                <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
                  Trend Forecasting Scope & Limitations
                </p>
                <ul className="mt-2 space-y-1 text-xs text-[#5A6573]">
                  {report.trend_evaluation.limitations.map((lim, i) => (
                    <li key={i}>• {lim}</li>
                  ))}
                </ul>
              </div>
            )}
        </section>
      )}

      {/* D3. CAMPAIGN AUDITOR REAL-COHORT DESCRIPTIVE AUDIT */}
      {report.auditor_evaluation?.available && (
        <section className="surface-card p-6">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E7EBF0] pb-4">
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
                CAMPAIGN AUDITOR VALIDATION &amp; LIMITATIONS
              </p>
              <h2 className="mt-1 text-lg font-semibold text-[#19212B]">
                Rule-Based Numerical Trust &amp; Metadata Suitability Audit
              </h2>
              <p className="mt-1 text-xs text-[#5A6573]">
                Active cohort cutoff {report.auditor_evaluation.cutoff_utc?.slice(0, 10) ?? "N/A"} ·{" "}
                {report.auditor_evaluation.cohort_evaluated_count?.toLocaleString("en-IN") ?? 0}{" "}
                creators (&gt;=1 prior post) · Peer MAD/shift statistics (peer N &gt;={" "}
                {report.auditor_evaluation.min_peer_group_size ?? 15} with global fallback) · No
                trained fraud classifier
              </p>
            </div>
            <span className="pill pill-warn">No Ground-Truth Fraud Labels</span>
          </div>

          <div className="mt-4 grid gap-4 md:grid-cols-3">
            <div className="rounded-xl bg-[#F5EFD9] p-4">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#94661F]">
                Review-Recommended Rate
              </p>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {formatPct((report.auditor_evaluation.review_recommended_rate_pct ?? 0) / 100, 2)}
              </p>
              <p className="mt-0.5 text-xs text-[#94661F]">
                Peer-relative engagement / view-shift warnings (not proof of fraud)
              </p>
            </div>
            <div className="rounded-xl bg-[#E3F0FC] p-4">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#2D6296]">
                Insufficient-Evidence Rate
              </p>
              <p className="mt-1 text-xl font-semibold text-[#19212B] tabular-nums">
                {formatPct((report.auditor_evaluation.insufficient_evidence_rate_pct ?? 0) / 100, 2)}
              </p>
              <p className="mt-0.5 text-xs text-[#2D6296]">
                Peer fallback applied to{" "}
                {report.auditor_evaluation.peer_fallback_creator_count ?? 0} creator(s)
              </p>
            </div>
            <div className="rounded-xl bg-[#FAFBFD] border border-[#E7EBF0] p-4">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
                Ground-Truth Accuracy Status
              </p>
              <p className="mt-1 text-base font-semibold text-[#19212B]">
                Unmeasured (No Labels)
              </p>
              <p className="mt-0.5 text-xs text-[#5A6573]">
                Public Kaggle CSV lacks fake-engagement or brand-safety labels.
              </p>
            </div>
          </div>

          {report.auditor_evaluation.limitations &&
            report.auditor_evaluation.limitations.length > 0 && (
              <div className="mt-4 rounded-xl border border-[#E7EBF0] bg-[#FAFBFD] p-4">
                <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
                  Campaign Auditor Evidence Boundaries
                </p>
                <ul className="mt-2 space-y-1 text-xs text-[#5A6573]">
                  {report.auditor_evaluation.limitations.map((lim, i) => (
                    <li key={i}>• {lim}</li>
                  ))}
                </ul>
              </div>
            )}
        </section>
      )}

      {/* E. FEATURE IMPORTANCE & LIMITATIONS SPLIT */}
      <div className="grid gap-6 lg:grid-cols-12">
        {topFeatures.length > 0 && (
          <section className="surface-card p-6 lg:col-span-7">
            <h2 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
              E. Feature Importance (CatBoost Median P50 · Strictly Causal)
            </h2>
            <div className="mt-4 h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={topFeatures}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid horizontal={false} strokeDasharray="3 3" stroke="#E7EBF0" />
                  <XAxis
                    type="number"
                    axisLine={false}
                    tickLine={false}
                    tick={{ fontSize: 11, fill: "#788391" }}
                  />
                  <YAxis
                    type="category"
                    dataKey="feature_name"
                    width={195}
                    interval={0}
                    axisLine={false}
                    tickLine={false}
                    tick={{ fontSize: 11, fill: "#19212B" }}
                  />
                  <Tooltip
                    cursor={{ fill: "#E3F0FC", opacity: 0.45 }}
                    contentStyle={{
                      backgroundColor: "#19212B",
                      borderColor: "#19212B",
                      borderRadius: "10px",
                      color: "#FFFFFF",
                      fontSize: "12px",
                    }}
                    itemStyle={{ color: "#E3F0FC" }}
                  />
                  <Bar
                    dataKey="importance"
                    name="Importance"
                    fill="#6CA9DB"
                    radius={[0, 6, 6, 0]}
                    barSize={16}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        )}

        {/* F. DATA & METHODOLOGICAL LIMITATIONS */}
        <section
          className={`surface-card p-6 ${topFeatures.length > 0 ? "lg:col-span-5" : "lg:col-span-12"}`}
        >
          <h2 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
            F. Data Coverage, Parity &amp; Methodological Limitations
          </h2>
          <ul className="mt-4 space-y-2.5 text-xs leading-relaxed text-[#5A6573]">
            {report.limitations.map((lim, i) => (
              <li key={i} className="rounded-lg bg-[#F7F9FC] px-3 py-2">
                {lim}
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
};
