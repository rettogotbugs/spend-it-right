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

      {/* C. BASELINE COMPARISON */}
      <section className="surface-card p-6">
        <h2 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
          C. Baseline Comparison (Chronological Test &amp; Validation)
        </h2>

        <div className="mt-4 grid gap-6 lg:grid-cols-3">
          <div className="overflow-x-auto lg:col-span-2">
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

          {/* LLM Baseline Status Card */}
          <div className="min-w-0 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-[#19212B]">LLM Zero-Shot Baseline</span>
              <span
                className={`shrink-0 rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                  llm?.status === "completed"
                    ? "bg-[#DFEFE4] text-[#25866B]"
                    : "border border-[#E8DCBA] bg-[#F5EFD9] text-[#8C611A]"
                }`}
              >
                {llm?.status === "completed" ? "Completed" : "Pending Credentials"}
              </span>
            </div>
            {llm ? (
              <div className="mt-3 space-y-2.5 text-[#5A6573]">
                <p className="break-words leading-relaxed">
                  Prompt:{" "}
                  <code className="break-all font-mono text-[11px] text-[#19212B]">
                    {llm.prompt_version}
                  </code>{" "}
                  · Temp: {llm.temperature.toFixed(1)} · Subset N={llm.sample_size}
                </p>
                {llm.status !== "completed" ? (
                  <p className="rounded-lg bg-[#F5EFD9]/70 p-2.5 text-[#6E4D16]">
                    {llm.message ??
                      "LLM API credentials are not configured; evaluation is marked pending rather than fabricating scores."}
                  </p>
                ) : (
                  llm.metrics && (
                    <p className="font-medium text-[#19212B] tabular-nums">
                      LLM MAE: {formatViews(llm.metrics.mae)} · RMSLE:{" "}
                      {llm.metrics.rmsle.toFixed(4)} · Spearman:{" "}
                      {llm.metrics.spearman_rho.toFixed(4)}
                    </p>
                  )
                )}
                <div className="border-t border-[#E7EBF0] pt-3 text-[11px]">
                  <p className="font-semibold text-[#19212B]">
                    Benchmarks on identical {llm.sample_size}-row subset:
                  </p>
                  <p className="mt-1 tabular-nums">
                    CatBoost P50: RMSLE {llm.catboost_on_llm_subset.rmsle.toFixed(4)}, Spearman{" "}
                    {llm.catboost_on_llm_subset.spearman_rho.toFixed(4)}
                  </p>
                  <p className="tabular-nums">
                    Recent 5-Post Median (N={llm.recent_baseline_on_llm_subset.sample_size}): RMSLE{" "}
                    {llm.recent_baseline_on_llm_subset.rmsle.toFixed(4)}, Spearman{" "}
                    {llm.recent_baseline_on_llm_subset.spearman_rho.toFixed(4)}
                  </p>
                </div>
              </div>
            ) : (
              <p className="mt-2 text-[#5A6573]">LLM baseline metadata unavailable.</p>
            )}
          </div>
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
