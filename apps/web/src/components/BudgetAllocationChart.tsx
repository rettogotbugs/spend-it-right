import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatInr, formatViewsCompact } from "../formatters";
import type { AllocatedCreator } from "../types";

interface BudgetAllocationChartProps {
  budgetInr: number;
  totalAllocatedInr: number;
  unallocatedInr: number;
  selectedCreators: AllocatedCreator[];
  predictedGrossLowViews: number;
  predictedGrossMedianViews: number;
  predictedGrossHighViews: number;
}

export const BudgetAllocationChart: React.FC<BudgetAllocationChartProps> = ({
  budgetInr,
  totalAllocatedInr,
  unallocatedInr,
  selectedCreators,
  predictedGrossLowViews,
  predictedGrossMedianViews,
  predictedGrossHighViews,
}) => {
  const allocatedPct = budgetInr > 0 ? Math.min(100, (totalAllocatedInr / budgetInr) * 100) : 0;

  const chartData = selectedCreators.map((c) => ({
    creator_id: c.creator_id,
    allocated_fee_inr: c.allocated_fee_inr,
    share_pct: budgetInr > 0 ? Number(((c.allocated_fee_inr / budgetInr) * 100).toFixed(1)) : 0,
    category: c.primary_category,
  }));

  return (
    <section className="rounded-lg border border-[#DFD9CC] bg-white p-5">
      <div className="flex flex-col justify-between gap-2 border-b border-[#EDE9DF] pb-4 sm:flex-row sm:items-end">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
            Financial Allocation (Simulated INR)
          </p>
          <h2 className="mt-1 text-base font-semibold text-[#1C1F23]">
            Budget Utilization &amp; Creator Spend Share
          </h2>
        </div>
        <div className="text-xs text-[#586069] tabular-nums">
          {selectedCreators.length} creator(s) · {allocatedPct.toFixed(1)}% utilized
        </div>
      </div>

      {/* Stacked Budget Utilization Bar */}
      <div className="mt-4">
        <div className="mb-1.5 flex items-center justify-between text-xs text-[#586069] tabular-nums">
          <span>
            Allocated: <strong className="text-[#1C1F23]">{formatInr(totalAllocatedInr)}</strong>
          </span>
          <span>
            Remaining: <strong className="text-[#1C1F23]">{formatInr(unallocatedInr)}</strong> of{" "}
            {formatInr(budgetInr)}
          </span>
        </div>
        <div className="h-3 w-full overflow-hidden rounded-sm bg-[#EDE9DF]">
          <div
            className="h-full bg-[#1A6B68] transition-all duration-300"
            style={{ width: `${allocatedPct}%` }}
          />
        </div>
      </div>

      <div className="mt-5 grid gap-6 lg:grid-cols-3">
        {/* Bar Chart by Creator */}
        <div className="lg:col-span-2">
          <p className="mb-2 text-xs font-medium text-[#586069]">
            Simulated Fee Allocation by Creator (INR)
          </p>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: 4, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EDE9DF" />
                <XAxis dataKey="creator_id" tick={{ fontSize: 11, fill: "#1C1F23" }} />
                <YAxis
                  tick={{ fontSize: 11, fill: "#586069" }}
                  tickFormatter={(v: number) => `₹${Math.round(v / 1000)}k`}
                />
                <Tooltip
                  formatter={(value: number) => [formatInr(value), "Simulated Fee"]}
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    borderColor: "#DFD9CC",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="allocated_fee_inr" radius={[3, 3, 0, 0]}>
                  {chartData.map((entry, idx) => (
                    <Cell
                      key={entry.creator_id}
                      fill={idx % 2 === 0 ? "#1A6B68" : "#2D8581"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Share Table & Illustrative Scenario Note */}
        <div className="flex flex-col justify-between rounded-md border border-[#EDE9DF] bg-[#FAF9F5] p-4">
          <div>
            <p className="text-xs font-semibold text-[#1C1F23]">Share of Campaign Budget</p>
            <ul className="mt-2.5 space-y-2">
              {chartData.map((item) => (
                <li
                  key={item.creator_id}
                  className="flex items-center justify-between text-xs tabular-nums"
                >
                  <span className="font-medium text-[#1C1F23]">
                    {item.creator_id}{" "}
                    <span className="font-normal text-[#788089]">({item.category})</span>
                  </span>
                  <span className="text-[#586069]">
                    {formatInr(item.allocated_fee_inr)} ({item.share_pct}%)
                  </span>
                </li>
              ))}
            </ul>
          </div>

          <div className="mt-4 border-t border-[#DFD9CC] pt-3 text-[11px] leading-relaxed text-[#586069]">
            <p className="font-semibold text-[#1C1F23]">
              Combined Illustrative Scenario Sum (Not a Joint Calibrated CI)
            </p>
            <p className="mt-1 tabular-nums">
              Low / Median / High arithmetic sum:{" "}
              <strong>{formatViewsCompact(predictedGrossLowViews)}</strong> /{" "}
              <strong className="text-[#1A6B68]">
                {formatViewsCompact(predictedGrossMedianViews)}
              </strong>{" "}
              / <strong>{formatViewsCompact(predictedGrossHighViews)}</strong>
            </p>
            <p className="mt-1 text-[#788089]">
              Individual creator intervals are CQR-calibrated; summed totals are illustrative only
              and do not imply deduplicated unique reach.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};
