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
import { AlertTriangle, RefreshCw } from "lucide-react";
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
        <div className="mx-auto max-w-5xl space-y-6 py-8">
          <div className="flex items-center justify-between border-b border-[#DFD9CC] pb-4">
            <h1 className="font-editorial text-3xl text-[#1C1F23]">Model Evidence</h1>
          </div>
          <div className="rounded-lg border border-[#DFD9CC] bg-white p-6 text-sm text-[#586069]">
            Loading trained CatBoost evaluation artifacts from backend...
          </div>
        </div>
      );
    }
    return (
      <div className="mx-auto max-w-5xl space-y-6 py-8">
        <div className="flex items-center justify-between border-b border-[#DFD9CC] pb-4">
          <h1 className="font-editorial text-3xl text-[#1C1F23]">Model Evidence</h1>
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#C9C1B0] bg-white px-3 py-1.5 text-xs font-medium text-[#1C1F23] hover:bg-[#FAF9F5]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
        <div className="rounded-lg border border-[#EAB308]/40 bg-[#FEF9C3]/55 p-6 text-sm text-[#854D0E]">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" />
            <div>
              <p className="font-semibold">Trained Model Report Not Available</p>
              <p className="mt-1 text-xs">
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
      <div className="flex flex-col justify-between gap-4 border-b border-[#DFD9CC] pb-5 sm:flex-row sm:items-end">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[#1A6B68]">
            Technical Audit &amp; Chronological Validation
          </p>
          <h1 className="font-editorial mt-1 text-3xl text-[#1C1F23]">
            Model Evidence &amp; Calibration Report
          </h1>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-md border border-[#C9C1B0] bg-white px-3.5 py-2 text-xs font-medium text-[#1C1F23] hover:bg-[#FAF9F5] disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          {loading ? "Refreshing..." : "Refresh Artifacts"}
        </button>
      </div>

      {/* A. MODEL OVERVIEW */}
      <section className="rounded-lg border border-[#DFD9CC] bg-white p-5">
        <h2 className="text-xs font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
          A. Model Overview
        </h2>
        <div className="mt-3 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div>
            <p className="text-[#788089]">Model Version &amp; Architecture</p>
            <p className="mt-1 font-semibold text-[#1C1F23]">
              {report.model_version ?? "CatBoost Quantile CQR"}
            </p>
            <p className="text-[#586069]">3 Quantile Regressors (P10 / P50 / P90) + log1p CQR</p>
          </div>
          <div>
            <p className="text-[#788089]">Historical Dataset Cohort</p>
            <p className="mt-1 font-semibold text-[#1C1F23]">
              {report.dataset_period ?? "2020-08-12 to 2024-04-15 UTC"}
            </p>
            <p className="text-[#586069]">
              {creators?.available
                ? `${creators.total_count} active anonymized catalog creators`
                : "India YouTube Trending cohort"}
            </p>
          </div>
          <div>
            <p className="text-[#788089]">Chronological Split Counts</p>
            <p className="mt-1 font-semibold text-[#1C1F23] tabular-nums">
              Train {report.train_size.toLocaleString()} / Val{" "}
              {report.validation_size.toLocaleString()} / Test {report.test_size.toLocaleString()}
            </p>
            <p className="text-[#586069]">Strictly ordered by publication timestamp</p>
          </div>
          <div>
            <p className="text-[#788089]">Prediction Target Definition</p>
            <p className="mt-1 font-semibold text-[#1C1F23]">
              {report.target_definition ?? "near-seven-day observed views (5–9d)"}
            </p>
            <p className="text-[#586069]">Observed snapshot closest to day 7</p>
          </div>
        </div>
      </section>

      {/* B. PREDICTION PERFORMANCE */}
      {topCatBoostTest && (
        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
            <p className="text-xs text-[#586069]">Test MAE (All N={topCatBoostTest.sample_size})</p>
            <p className="mt-1 text-xl font-semibold text-[#1C1F23] tabular-nums">
              {topCatBoostTest.mae !== null ? formatViewsCompact(topCatBoostTest.mae) : "N/A"}
            </p>
            <p className="text-[11px] text-[#788089] tabular-nums">
              MedAE: {topCatBoostTest.median_ae !== null ? formatViewsCompact(topCatBoostTest.median_ae) : "N/A"}
            </p>
          </div>
          <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
            <p className="text-xs text-[#586069]">Test RMSE</p>
            <p className="mt-1 text-xl font-semibold text-[#1C1F23] tabular-nums">
              {topCatBoostTest.rmse !== null ? formatViewsCompact(topCatBoostTest.rmse) : "N/A"}
            </p>
            <p className="text-[11px] text-[#788089]">Sensitive to viral tails</p>
          </div>
          <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
            <p className="text-xs text-[#586069]">Test RMSLE (log1p)</p>
            <p className="mt-1 text-xl font-semibold text-[#1A6B68] tabular-nums">
              {topCatBoostTest.rmsle !== null && topCatBoostTest.rmsle !== undefined
                ? topCatBoostTest.rmsle.toFixed(4)
                : "N/A"}
            </p>
            <p className="text-[11px] text-[#788089]">Scale-invariant log error</p>
          </div>
          <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
            <p className="text-xs text-[#586069]">Test R² (log1p / linear)</p>
            <p className="mt-1 text-xl font-semibold text-[#1C1F23] tabular-nums">
              {topCatBoostTest.r2_log !== null && topCatBoostTest.r2_log !== undefined
                ? topCatBoostTest.r2_log.toFixed(4)
                : "N/A"}
            </p>
            <p className="text-[11px] text-[#788089] tabular-nums">
              Linear R²:{" "}
              {topCatBoostTest.r2 !== null && topCatBoostTest.r2 !== undefined
                ? topCatBoostTest.r2.toFixed(4)
                : "N/A"}
            </p>
          </div>
          <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
            <p className="text-xs text-[#586069]">Spearman Rank ρ</p>
            <p className="mt-1 text-xl font-semibold text-[#1A6B68] tabular-nums">
              {topCatBoostTest.spearman_rho !== null
                ? topCatBoostTest.spearman_rho.toFixed(4)
                : "N/A"}
            </p>
            <p className="text-[11px] text-[#788089]">Cross-creator ordering</p>
          </div>
        </section>
      )}

      {/* C. BASELINE COMPARISON */}
      <section className="rounded-lg border border-[#DFD9CC] bg-white p-5">
        <h2 className="text-xs font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
          C. Baseline Comparison (Chronological Test &amp; Validation)
        </h2>

        <div className="mt-4 grid gap-6 lg:grid-cols-3">
          <div className="overflow-x-auto lg:col-span-2">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#FAF9F5] text-[11px] uppercase text-[#586069]">
                <tr>
                  <th className="px-3 py-2.5 font-medium">Model / Baseline</th>
                  <th className="px-3 py-2.5 text-right font-medium">N</th>
                  <th className="px-3 py-2.5 text-right font-medium">MAE</th>
                  <th className="px-3 py-2.5 text-right font-medium">RMSLE</th>
                  <th className="px-3 py-2.5 text-right font-medium">R² (log)</th>
                  <th className="px-3 py-2.5 text-right font-medium">Spearman ρ</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EDE9DF]">
                {report.model_comparisons.map((m) => (
                  <tr key={`${m.model_name}-${m.split}`}>
                    <td className="px-3 py-2.5">
                      <div className="font-medium text-[#1C1F23]">{m.model_name}</div>
                      {m.notes && <div className="text-[11px] text-[#788089]">{m.notes}</div>}
                    </td>
                    <td className="px-3 py-2.5 text-right tabular-nums">
                      {m.sample_size.toLocaleString()}
                    </td>
                    <td className="px-3 py-2.5 text-right tabular-nums">
                      {m.mae !== null ? formatViews(m.mae) : "N/A"}
                    </td>
                    <td className="px-3 py-2.5 text-right tabular-nums">
                      {m.rmsle !== null && m.rmsle !== undefined ? m.rmsle.toFixed(4) : "N/A"}
                    </td>
                    <td className="px-3 py-2.5 text-right tabular-nums">
                      {m.r2_log !== null && m.r2_log !== undefined ? m.r2_log.toFixed(4) : "N/A"}
                    </td>
                    <td className="px-3 py-2.5 text-right font-medium text-[#1A6B68] tabular-nums">
                      {m.spearman_rho !== null ? m.spearman_rho.toFixed(4) : "N/A"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* LLM Baseline Status Card */}
          <div className="rounded-md border border-[#EDE9DF] bg-[#FAF9F5] p-4 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[#1C1F23]">LLM Zero-Shot Baseline</span>
              <span
                className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                  llm?.status === "completed"
                    ? "bg-[#E8F1F0] text-[#1A6B68]"
                    : "border border-[#EAB308]/40 bg-[#FEF9C3] text-[#854D0E]"
                }`}
              >
                {llm?.status === "completed" ? "Completed" : "Pending Credentials"}
              </span>
            </div>
            {llm ? (
              <div className="mt-2.5 space-y-2 text-[#586069]">
                <p>
                  Prompt: <code>{llm.prompt_version}</code> · Temp: {llm.temperature.toFixed(1)} ·
                  Deterministic Subset N={llm.sample_size}
                </p>
                {llm.status !== "completed" ? (
                  <p className="text-[#854D0E]">
                    {llm.message ??
                      "LLM API credentials are not configured; evaluation is marked pending rather than fabricating scores."}
                  </p>
                ) : (
                  llm.metrics && (
                    <p className="text-[#1C1F23] tabular-nums">
                      LLM MAE: {formatViews(llm.metrics.mae)} · RMSLE:{" "}
                      {llm.metrics.rmsle.toFixed(4)} · Spearman:{" "}
                      {llm.metrics.spearman_rho.toFixed(4)}
                    </p>
                  )
                )}
                <div className="border-t border-[#DFD9CC] pt-2 text-[11px]">
                  <p className="font-medium text-[#1C1F23]">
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
              <p className="mt-2 text-[#586069]">LLM baseline metadata unavailable.</p>
            )}
          </div>
        </div>
      </section>

      {/* D. PREDICTION INTERVALS & SEGMENT COVERAGE */}
      {cal && (
        <section className="rounded-lg border border-[#DFD9CC] bg-white p-5">
          <h2 className="text-xs font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
            D. Prediction Interval Calibration (Conformalized Quantile Regression)
          </h2>

          <div className="mt-3 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
            <div className="rounded border border-[#EDE9DF] bg-[#FAF9F5] p-3">
              <p className="text-[#586069]">Nominal Target Coverage</p>
              <p className="mt-1 text-lg font-semibold tabular-nums">
                {formatPct(cal.nominal_coverage, 0)}
              </p>
              <p className="text-[11px] text-[#788089]">Central P10–P90 interval</p>
            </div>
            <div className="rounded border border-[#EDE9DF] bg-[#FAF9F5] p-3">
              <p className="text-[#586069]">Raw Test Coverage</p>
              <p className="mt-1 text-lg font-semibold tabular-nums">
                {cal.raw_empirical_coverage !== null && cal.raw_empirical_coverage !== undefined
                  ? formatPct(cal.raw_empirical_coverage, 2)
                  : "N/A"}
              </p>
              <p className="text-[11px] text-[#788089]">Before validation CQR</p>
            </div>
            <div className="rounded border border-[#1A6B68]/30 bg-[#E8F1F0]/60 p-3">
              <p className="text-[#1A6B68]">Calibrated Test Coverage</p>
              <p className="mt-1 text-lg font-semibold text-[#1A6B68] tabular-nums">
                {cal.empirical_coverage !== null ? formatPct(cal.empirical_coverage, 2) : "N/A"}
              </p>
              <p className="text-[11px] text-[#586069] tabular-nums">
                Crossing rate:{" "}
                {cal.quantile_crossing_rate_test !== null &&
                cal.quantile_crossing_rate_test !== undefined
                  ? formatPct(cal.quantile_crossing_rate_test, 2)
                  : "0.00%"}
              </p>
            </div>
            <div className="rounded border border-[#EDE9DF] bg-[#FAF9F5] p-3">
              <p className="text-[#586069]">Mean / Median Width</p>
              <p className="mt-1 text-lg font-semibold tabular-nums">
                {cal.mean_interval_width_views !== null
                  ? formatViewsCompact(cal.mean_interval_width_views)
                  : "N/A"}
              </p>
              <p className="text-[11px] text-[#788089] tabular-nums">
                Median:{" "}
                {cal.median_interval_width_views !== null &&
                cal.median_interval_width_views !== undefined
                  ? formatViewsCompact(cal.median_interval_width_views)
                  : "N/A"}
              </p>
            </div>
          </div>

          {report.segment_evaluation && (
            <div className="mt-5 grid gap-6 lg:grid-cols-2">
              <div>
                <p className="mb-2 text-xs font-semibold text-[#1C1F23]">
                  Coverage &amp; Error by Target Observation Age Band
                </p>
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#FAF9F5] text-[11px] uppercase text-[#586069]">
                    <tr>
                      <th className="px-3 py-2 font-medium">Age Band</th>
                      <th className="px-3 py-2 text-right font-medium">N</th>
                      <th className="px-3 py-2 text-right font-medium">Coverage</th>
                      <th className="px-3 py-2 text-right font-medium">Mean Width</th>
                      <th className="px-3 py-2 text-right font-medium">RMSLE</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EDE9DF]">
                    {report.segment_evaluation.by_target_age_band.map((seg) => (
                      <tr key={seg.age_band}>
                        <td className="px-3 py-2 font-medium">{seg.age_band}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{seg.sample_size}</td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {formatPct(seg.empirical_coverage, 1)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {formatViewsCompact(seg.mean_interval_width)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {seg.rmsle.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div>
                <p className="mb-2 text-xs font-semibold text-[#1C1F23]">
                  Performance by Creator Historical Evidence Depth
                </p>
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#FAF9F5] text-[11px] uppercase text-[#586069]">
                    <tr>
                      <th className="px-3 py-2 font-medium">History Segment</th>
                      <th className="px-3 py-2 text-right font-medium">N</th>
                      <th className="px-3 py-2 text-right font-medium">Coverage</th>
                      <th className="px-3 py-2 text-right font-medium">RMSLE</th>
                      <th className="px-3 py-2 text-right font-medium">Spearman ρ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EDE9DF]">
                    {report.segment_evaluation.by_history_sufficiency.map((seg) => (
                      <tr key={seg.segment}>
                        <td className="px-3 py-2 font-medium">{seg.segment}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{seg.sample_size}</td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {formatPct(seg.empirical_coverage, 1)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {seg.rmsle.toFixed(4)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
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

      {/* E. FEATURE IMPORTANCE */}
      {topFeatures.length > 0 && (
        <section className="rounded-lg border border-[#DFD9CC] bg-white p-5">
          <h2 className="text-xs font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
            E. Feature Importance (CatBoost Median P50)
          </h2>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topFeatures}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 40, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#EDE9DF" />
                <XAxis type="number" tick={{ fontSize: 11, fill: "#586069" }} />
                <YAxis
                  type="category"
                  dataKey="feature_name"
                  width={165}
                  tick={{ fontSize: 11, fill: "#1C1F23" }}
                />
                <Tooltip />
                <Bar dataKey="importance" name="Importance" fill="#1A6B68" radius={[0, 3, 3, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* F. DATA LIMITATIONS */}
      <section className="rounded-lg border border-[#DFD9CC] bg-white p-5">
        <h2 className="text-xs font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
          F. Data &amp; Methodological Limitations
        </h2>
        <ul className="mt-3 space-y-2 text-xs leading-relaxed text-[#586069]">
          {report.limitations.map((lim, i) => (
            <li key={i}>• {lim}</li>
          ))}
        </ul>
      </section>
    </div>
  );
};
