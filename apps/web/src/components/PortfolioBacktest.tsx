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
import { AlertTriangle } from "lucide-react";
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
      <div className="flex flex-col justify-between gap-4 border-b border-[#DFD9CC] pb-5 sm:flex-row sm:items-end">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[#1A6B68]">
            Chronological Portfolio Evaluation
          </p>
          <h1 className="font-editorial mt-1 text-3xl text-[#1C1F23]">
            Rolling Portfolio Backtest
          </h1>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="rounded-md border border-[#C9C1B0] bg-white px-3.5 py-2 text-xs font-medium text-[#1C1F23] hover:bg-[#FAF9F5] disabled:opacity-50"
        >
          {loading ? "Refreshing..." : "Refresh Backtest Report"}
        </button>
      </div>

      {/* Explicit Caveat Banner */}
      <div className="rounded-lg border border-[#EAB308]/45 bg-[#FEF9C3]/60 p-4 text-xs leading-relaxed text-[#854D0E]">
        <div className="flex items-start gap-2.5">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div className="space-y-1">
            <p className="font-semibold">Exploratory Backtest &amp; Incomplete Observation Caveat</p>
            <p>
              The underlying dataset contains trending videos rather than every published video.
              Results are exploratory and observed-post coverage is incomplete.
            </p>
            <p>
              Historical subscriber counts are unavailable in the source dataset; the benchmark
              uses <strong>Top Historical Reach (Proxy)</strong> (never called Most Followed
              Creators) and does not claim causal campaign lift.
            </p>
          </div>
        </div>
      </div>

      {backtests.length === 0 ? (
        <div className="rounded-lg border border-[#DFD9CC] bg-white p-6 text-sm text-[#586069]">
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
            <section
              key={bt.budget_inr}
              className="space-y-5 rounded-lg border border-[#DFD9CC] bg-white p-5"
            >
              <div className="flex flex-col justify-between gap-2 border-b border-[#EDE9DF] pb-4 sm:flex-row sm:items-end">
                <div>
                  <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
                    Budget Cohort: {formatInr(bt.budget_inr)}
                  </p>
                  <h2 className="mt-1 text-lg font-semibold text-[#1C1F23]">
                    {bt.num_cutoffs} Rolling Cutoffs · {bt.eval_window_days}-Day Evaluation Windows
                  </h2>
                </div>
                <div className="text-xs text-[#586069]">
                  Baseline: <strong>{bt.subscriber_baseline_status.proxy_strategy_name}</strong> ·
                  Pricing: <code>{bt.pricing_model_version}</code> (SIMULATED)
                </div>
              </div>

              {/* Side-by-side Strategy Summary (no victory badge) */}
              <div className="grid gap-4 md:grid-cols-2">
                <div className="rounded-md border border-[#DFD9CC] bg-[#FAF9F5] p-4">
                  <p className="text-xs font-semibold text-[#1A6B68]">Optimized Portfolio</p>
                  <div className="mt-3 grid grid-cols-2 gap-3 text-xs tabular-nums">
                    <div>
                      <span className="text-[#788089]">Total Simulated Spend</span>
                      <p className="font-semibold text-[#1C1F23]">
                        {formatInr(opt.total_simulated_spend_inr)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#788089]">Observed / Selected Slots</span>
                      <p className="font-semibold text-[#1C1F23]">
                        {opt.total_observed_posts} / {opt.total_selected_slots} (
                        {formatPct(opt.portfolio_observation_coverage, 1)})
                      </p>
                    </div>
                    <div>
                      <span className="text-[#788089]">Realized Gross Views</span>
                      <p className="font-semibold text-[#1C1F23]">
                        {formatViewsCompact(opt.total_realized_gross_views)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#788089]">Views per ₹1,000 Spent</span>
                      <p className="font-semibold text-[#1C1F23]">
                        {opt.realized_views_per_1000_inr.toLocaleString()}
                      </p>
                    </div>
                  </div>
                </div>

                <div className="rounded-md border border-[#DFD9CC] bg-[#FAF9F5] p-4">
                  <p className="text-xs font-semibold text-[#1C1F23]">
                    {proxy.strategy_name ?? "Top Historical Reach (Proxy)"}
                  </p>
                  <div className="mt-3 grid grid-cols-2 gap-3 text-xs tabular-nums">
                    <div>
                      <span className="text-[#788089]">Total Simulated Spend</span>
                      <p className="font-semibold text-[#1C1F23]">
                        {formatInr(proxy.total_simulated_spend_inr)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#788089]">Observed / Selected Slots</span>
                      <p className="font-semibold text-[#1C1F23]">
                        {proxy.total_observed_posts} / {proxy.total_selected_slots} (
                        {formatPct(proxy.portfolio_observation_coverage, 1)})
                      </p>
                    </div>
                    <div>
                      <span className="text-[#788089]">Realized Gross Views</span>
                      <p className="font-semibold text-[#1C1F23]">
                        {formatViewsCompact(proxy.total_realized_gross_views)}
                      </p>
                    </div>
                    <div>
                      <span className="text-[#788089]">Views per ₹1,000 Spent</span>
                      <p className="font-semibold text-[#1C1F23]">
                        {proxy.realized_views_per_1000_inr.toLocaleString()}
                        {delta !== null && (
                          <span className="ml-1.5 text-[11px] font-normal text-[#586069]">
                            (Opt delta: {delta >= 0 ? "+" : ""}
                            {delta.toFixed(1)}%)
                          </span>
                        )}
                      </p>
                    </div>
                  </div>
                </div>
              </div>

              {/* Cutoff Chart */}
              <div>
                <p className="mb-2 text-xs font-medium text-[#586069]">
                  Realized Views per ₹1,000 Spent Across Rolling Cutoffs
                </p>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={cutoffChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#EDE9DF" />
                      <XAxis dataKey="cutoff" tick={{ fontSize: 11, fill: "#1C1F23" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#586069" }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />
                      <Bar
                        dataKey="optimized_vpk"
                        name="Optimized Portfolio"
                        fill="#1A6B68"
                        radius={[3, 3, 0, 0]}
                      />
                      <Bar
                        dataKey="proxy_vpk"
                        name="Top Historical Reach (Proxy)"
                        fill="#94A3B8"
                        radius={[3, 3, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Cutoff Table */}
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#FAF9F5] text-[11px] uppercase text-[#586069]">
                    <tr>
                      <th className="px-3 py-2 font-medium">Cutoff Date</th>
                      <th className="px-3 py-2 text-right font-medium">Pool</th>
                      <th className="px-3 py-2 text-right font-medium">Opt Spend</th>
                      <th className="px-3 py-2 text-right font-medium">Opt Observed</th>
                      <th className="px-3 py-2 text-right font-medium">Opt Views/₹1K</th>
                      <th className="px-3 py-2 text-right font-medium">Proxy Observed</th>
                      <th className="px-3 py-2 text-right font-medium">Proxy Views/₹1K</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EDE9DF]">
                    {bt.cutoffs.map((c) => (
                      <tr key={c.cutoff_utc}>
                        <td className="px-3 py-2 font-medium tabular-nums">
                          {c.cutoff_utc.slice(0, 10)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {c.candidate_pool_size}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {formatInr(c.optimized.allocated_inr)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {c.optimized.observed_post_count}/{c.optimized.selected_creators} (
                          {formatPct(c.optimized.observation_coverage, 0)})
                        </td>
                        <td className="px-3 py-2 text-right font-medium text-[#1A6B68] tabular-nums">
                          {c.optimized.realized_views_per_1000_inr.toLocaleString()}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {c.baseline_proxy.observed_post_count}/
                          {c.baseline_proxy.selected_creators} (
                          {formatPct(c.baseline_proxy.observation_coverage, 0)})
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {c.baseline_proxy.realized_views_per_1000_inr.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <ul className="space-y-1 border-t border-[#EDE9DF] pt-3 text-[11px] text-[#788089]">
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
