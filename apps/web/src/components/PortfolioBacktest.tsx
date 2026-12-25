import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { formatInr, formatPct, formatViewsCompact } from "../formatters";
import type { CampaignBacktestResponse } from "../types";

interface PortfolioBacktestProps {
  backtests: CampaignBacktestResponse[];
  loading: boolean;
  onRefresh: () => void;
}

export const PortfolioBacktest: React.FC<PortfolioBacktestProps> = ({
  backtests,
  loading,
  onRefresh,
}) => {
  return (
    <div className="mx-auto max-w-6xl space-y-6 py-6 lg:py-8">
      <div className="flex flex-col justify-between gap-4 border-b border-[#E7EBF0] pb-5 sm:flex-row sm:items-end">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[#5A6573]">
            CHRONOLOGICAL PORTFOLIO EVALUATION
          </p>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-[#19212B] sm:text-3xl">
            Rolling Portfolio Backtest
          </h1>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8E0EA] bg-white px-4 py-2 text-xs font-medium text-[#19212B] hover:bg-[#F7F9FC] disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          {loading ? "Refreshing..." : "Refresh Backtest Report"}
        </button>
      </div>

      {/* Explicit Caveat & Unobserved Denominator Disclosure */}
      <div className="rounded-2xl border border-[#E8DCBA] bg-[#F5EFD9]/65 p-5 text-xs leading-relaxed text-[#6E4D16]">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#C38B38]" />
          <div className="space-y-1.5">
            <p className="text-sm font-semibold text-[#19212B]">
              Exploratory Backtest &amp; Incomplete Observation Caveat
            </p>
            <p>
              The underlying dataset contains trending videos rather than every published video.
              Results are exploratory and observed-post coverage is incomplete.
            </p>
            <p>
              Aggregate <strong>Views per ₹1,000 Spent</strong> divides realized views from observed
              trending posts by total simulated spend across all selected creators (treating
              non-trending unobserved creators as 0 trending-list views, not zero organic views).
            </p>
            <p>
              Historical subscriber counts are unavailable in the source dataset; the benchmark
              uses <strong className="text-[#19212B]">Top Historical Reach (Proxy)</strong> (never
              called Most Followed Creators) and does not claim causal campaign lift.
            </p>
          </div>
        </div>
      </div>

      {backtests.length === 0 ? (
        <div className="surface-card p-6 text-sm text-[#5A6573]">
          No saved rolling portfolio backtest artifact was returned by the backend yet.
        </div>
      ) : (
        backtests.map((bt) => {
          const opt = bt.aggregate_summary.optimized;
          const proxy = bt.aggregate_summary.baseline_proxy;
          const delta = bt.aggregate_summary.views_per_1000_inr_delta_pct;

          const cutoffChartData = bt.cutoffs.map((c) => ({
            cutoff: c.cutoff_utc.slice(0, 10),
            optimized_vpk: c.optimized.realized_views_per_1000_inr,
            proxy_vpk: c.baseline_proxy.realized_views_per_1000_inr,
          }));

          return (
            <section key={bt.budget_inr} className="surface-card space-y-5 p-6">
              <div className="flex flex-col justify-between gap-2 border-b border-[#E7EBF0] pb-4 sm:flex-row sm:items-end">
                <div>
                  <span className="inline-block rounded-lg bg-[#E3F0FC] px-2.5 py-1 text-[11px] font-semibold uppercase tracking-[0.1em] text-[#1C588C]">
                    Budget Cohort: {formatInr(bt.budget_inr)}
                  </span>
                  <h2 className="mt-2 text-lg font-semibold text-[#19212B]">
                    {bt.num_cutoffs} Rolling Cutoffs · {bt.eval_window_days}-Day Evaluation Windows
                  </h2>
                </div>
                <div className="text-xs text-[#5A6573]">
                  Baseline:{" "}
                  <strong className="text-[#19212B]">
                    {bt.subscriber_baseline_status.proxy_strategy_name}
                  </strong>{" "}
                  · Pricing: <code className="text-[#19212B]">{bt.pricing_model_version}</code>{" "}
                  (SIMULATED)
                </div>
              </div>

              {/* Side-by-side Strategy Summary (honest presentation of positive or negative deltas) */}
              <div className="grid gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-[#CBE0F7] bg-[#E3F0FC]/45 p-5">
                  <div className="flex items-center justify-between">
                    <p className="text-xs font-semibold text-[#1C588C]">
                      Optimized Portfolio (Production Allocator)
                    </p>
                    {delta !== null && (
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold tabular-nums ${
                          delta >= 0
                            ? "bg-[#DFEFE4] text-[#25866B]"
                            : "bg-[#FBF0F0] text-[#C45C5C]"
                        }`}
                      >
                        {delta >= 0 ? "+" : ""}
                        {delta.toFixed(2)}% vs Proxy
                      </span>
                    )}
                  </div>
                  <div className="mt-3.5 grid grid-cols-2 gap-3.5 text-xs tabular-nums sm:grid-cols-3">
                    <div>
                      <span className="text-[#5A6573]">Total Simulated Spend</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {formatInr(opt.total_simulated_spend_inr)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Unallocated Budget</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {formatInr(opt.total_unallocated_inr)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Observed / Selected</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {opt.total_observed_posts} / {opt.total_selected_slots} (
                        {formatPct(opt.portfolio_observation_coverage, 1)})
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Unique Creators</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {opt.unique_selected_creators ?? opt.total_selected_slots}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Realized Gross Views</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {formatViewsCompact(opt.total_realized_gross_views)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Views per ₹1,000 Spent</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {opt.realized_views_per_1000_inr.toLocaleString()}
                      </p>
                    </div>
                  </div>
                </div>

                <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-5">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs font-semibold text-[#19212B]">
                      {proxy.strategy_name ?? bt.subscriber_baseline_status.proxy_strategy_name}
                    </p>
                    <span className="shrink-0 rounded-full border border-[#E8DCBA] bg-[#F5EFD9] px-2.5 py-0.5 text-[10px] font-semibold text-[#8C611A]">
                      {bt.subscriber_baseline_status.subscriber_baseline_available
                        ? "True Subscriber Ranking"
                        : "Reach Proxy (No Followers Data)"}
                    </span>
                  </div>
                  <div className="mt-3.5 grid grid-cols-2 gap-3.5 text-xs tabular-nums sm:grid-cols-3">
                    <div>
                      <span className="text-[#5A6573]">Total Simulated Spend</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {formatInr(proxy.total_simulated_spend_inr)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Unallocated Budget</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {formatInr(proxy.total_unallocated_inr)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Observed / Selected</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {proxy.total_observed_posts} / {proxy.total_selected_slots} (
                        {formatPct(proxy.portfolio_observation_coverage, 1)})
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Unique Creators</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {proxy.unique_selected_creators ?? proxy.total_selected_slots}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Realized Gross Views</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {formatViewsCompact(proxy.total_realized_gross_views)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#5A6573]">Views per ₹1,000 Spent</span>
                      <p className="mt-0.5 text-sm font-semibold text-[#19212B]">
                        {proxy.realized_views_per_1000_inr.toLocaleString()}
                      </p>
                    </div>
                  </div>
                </div>
              </div>

              {/* API-driven explanation: Reach Proxy vs True Most-Followed Creators */}
              <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4 text-xs text-[#5A6573]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="font-semibold text-[#19212B]">
                    Why &ldquo;{bt.subscriber_baseline_status.proxy_strategy_name}&rdquo; is Used Instead of Most-Followed Creators
                  </p>
                  <span className="font-mono text-[11px] text-[#788391]">
                    subscriber_baseline_available:{" "}
                    {String(bt.subscriber_baseline_status.subscriber_baseline_available)}
                  </span>
                </div>
                <p className="mt-1.5 leading-relaxed">{bt.subscriber_baseline_status.reason}</p>
                {bt.subscriber_baseline_status.missing_data_requirement && (
                  <p className="mt-1 text-[11px] text-[#788391]">
                    <strong>Data required for true follower comparison:</strong>{" "}
                    {bt.subscriber_baseline_status.missing_data_requirement}
                  </p>
                )}
              </div>

              {/* Cutoff Chart */}
              <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC]/60 p-4">
                <p className="mb-3 text-xs font-medium text-[#5A6573]">
                  Realized Views per ₹1,000 Spent Across Disjoint Cutoffs
                </p>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={cutoffChartData} margin={{ top: 8, right: 12, left: 4, bottom: 4 }}>
                      <CartesianGrid vertical={false} strokeDasharray="3 3" stroke="#E7EBF0" />
                      <XAxis
                        dataKey="cutoff"
                        axisLine={false}
                        tickLine={false}
                        tick={{ fontSize: 11, fill: "#5A6573" }}
                      />
                      <YAxis
                        axisLine={false}
                        tickLine={false}
                        tick={{ fontSize: 11, fill: "#788391" }}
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
                      />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />
                      <Bar
                        dataKey="optimized_vpk"
                        name="Optimized Portfolio"
                        fill="#6CA9DB"
                        radius={[6, 6, 0, 0]}
                        maxBarSize={28}
                      />
                      <Bar
                        dataKey="proxy_vpk"
                        name="Top Historical Reach (Proxy)"
                        fill="#19212B"
                        radius={[6, 6, 0, 0]}
                        maxBarSize={28}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Cutoff Table */}
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#E7EBF0] bg-[#F7F9FC] text-[11px] uppercase text-[#788391]">
                    <tr>
                      <th className="px-3 py-2.5 font-medium">Cutoff Date</th>
                      <th className="px-3 py-2.5 text-right font-medium">Pool</th>
                      <th className="px-3 py-2.5 text-right font-medium">Opt Spend</th>
                      <th className="px-3 py-2.5 text-right font-medium">Opt Observed</th>
                      <th className="px-3 py-2.5 text-right font-medium">Opt Views/₹1K</th>
                      <th className="px-3 py-2.5 text-right font-medium">Proxy Spend</th>
                      <th className="px-3 py-2.5 text-right font-medium">Proxy Observed</th>
                      <th className="px-3 py-2.5 text-right font-medium">Proxy Views/₹1K</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E7EBF0]">
                    {bt.cutoffs.map((c) => (
                      <tr key={c.cutoff_utc} className="hover:bg-[#F7F9FC]">
                        <td className="px-3 py-2.5 font-mono font-medium text-[#19212B] tabular-nums">
                          {c.cutoff_utc.slice(0, 10)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-[#5A6573] tabular-nums">
                          {c.candidate_pool_size}
                        </td>
                        <td className="px-3 py-2.5 text-right text-[#19212B] tabular-nums">
                          {formatInr(c.optimized.allocated_inr)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-[#5A6573] tabular-nums">
                          {c.optimized.observed_post_count}/{c.optimized.selected_creators} (
                          {formatPct(c.optimized.observation_coverage, 0)})
                        </td>
                        <td className="px-3 py-2.5 text-right font-semibold text-[#1C588C] tabular-nums">
                          {c.optimized.realized_views_per_1000_inr.toLocaleString()}
                        </td>
                        <td className="px-3 py-2.5 text-right text-[#19212B] tabular-nums">
                          {formatInr(c.baseline_proxy.allocated_inr)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-[#5A6573] tabular-nums">
                          {c.baseline_proxy.observed_post_count}/
                          {c.baseline_proxy.selected_creators} (
                          {formatPct(c.baseline_proxy.observation_coverage, 0)})
                        </td>
                        <td className="px-3 py-2.5 text-right font-medium text-[#19212B] tabular-nums">
                          {c.baseline_proxy.realized_views_per_1000_inr.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <ul className="space-y-1 border-t border-[#E7EBF0] pt-3.5 text-[11px] text-[#788391]">
                {bt.limitations.map((lim, i) => (
                  <li key={i}>• {lim}</li>
                ))}
              </ul>
            </section>
          );
        })
      )}
    </div>
  );
};
