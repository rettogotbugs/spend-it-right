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
    <section className="surface-card p-6">
      <div className="flex flex-col justify-between gap-2 border-b border-[#E7EBF0] pb-4 sm:flex-row sm:items-end">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
            Financial Allocation (Simulated INR)
          </p>
          <h2 className="mt-1 text-base font-semibold text-[#19212B]">
            Budget Utilization &amp; Creator Spend Distribution
          </h2>
        </div>
        <div className="text-xs font-medium text-[#5A6573] tabular-nums">
          {selectedCreators.length} creator(s) · {allocatedPct.toFixed(1)}% utilized
        </div>
      </div>

      {/* Budget Utilization Track */}
      <div className="mt-4">
        <div className="mb-2 flex items-center justify-between text-xs text-[#5A6573] tabular-nums">
          <span>
            Allocated: <strong className="text-[#19212B]">{formatInr(totalAllocatedInr)}</strong>
          </span>
          <span>
            Remaining: <strong className="text-[#19212B]">{formatInr(unallocatedInr)}</strong> of{" "}
            {formatInr(budgetInr)}
          </span>
        </div>
        <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#EDF2F7]">
          <div
            className="h-full rounded-full bg-[#6CA9DB] transition-all duration-300"
            style={{ width: `${allocatedPct}%` }}
          />
        </div>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-12">
        {/* Bar Chart by Creator */}
        <div className="min-w-0 rounded-xl border border-[#E7EBF0] bg-[#F7F9FC]/60 p-4 lg:col-span-7">
          <p className="mb-3 text-xs font-medium text-[#5A6573]">
            Simulated Fee Allocation by Creator (INR)
          </p>
          <div className="h-60 w-full min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid vertical={false} strokeDasharray="3 3" stroke="#E7EBF0" />
                <XAxis
                  dataKey="creator_id"
                  padding={{ left: 4, right: 8 }}
                  axisLine={false}
                  tickLine={false}
                  tick={{ fontSize: 11, fill: "#5A6573" }}
                />
                <YAxis
                  axisLine={false}
                  tickLine={false}
                  tick={{ fontSize: 11, fill: "#788391" }}
                  tickFormatter={(v: number) => `₹${Math.round(v / 1000)}k`}
                />
                <Tooltip
                  cursor={{ fill: "#E3F0FC", opacity: 0.45 }}
                  formatter={(value: number) => [formatInr(value), "Simulated Fee"]}
                  contentStyle={{
                    backgroundColor: "#19212B",
                    borderColor: "#19212B",
                    borderRadius: "10px",
                    color: "#FFFFFF",
                    fontSize: "12px",
                  }}
                  itemStyle={{ color: "#E3F0FC" }}
                  labelStyle={{ color: "#FFFFFF", fontWeight: 600 }}
                />
                <Bar dataKey="allocated_fee_inr" radius={[6, 6, 0, 0]} maxBarSize={26}>
                  {chartData.map((entry, idx) => (
                    <Cell
                      key={entry.creator_id}
                      fill={idx % 2 === 0 ? "#6CA9DB" : "#19212B"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Budget Share Breakdown & Scenario Note */}
        <div className="flex flex-col justify-between rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4 lg:col-span-5">
          <div>
            <p className="text-xs font-semibold text-[#19212B]">Share of Campaign Budget</p>
            <ul className="mt-3 max-h-44 space-y-2 overflow-y-auto pr-1">
              {chartData.map((item) => (
                <li
                  key={item.creator_id}
                  className="flex items-center justify-between text-xs tabular-nums"
                >
                  <span className="truncate font-medium text-[#19212B]">
                    <span className="font-mono">{item.creator_id}</span>{" "}
                    <span className="font-normal text-[#788391]">({item.category})</span>
                  </span>
                  <span className="shrink-0 pl-2 text-[#5A6573]">
                    {formatInr(item.allocated_fee_inr)} ·{" "}
                    <strong className="text-[#19212B]">{item.share_pct}%</strong>
                  </span>
                </li>
              ))}
            </ul>
          </div>

          <div className="mt-4 rounded-xl border border-[#E7EBF0] bg-white p-3.5 text-[11px] leading-relaxed text-[#5A6573]">
            <p className="font-semibold text-[#19212B]">
              Combined Illustrative Scenario Sum (Not a Joint Calibrated CI)
            </p>
            <p className="mt-1 tabular-nums">
              Low / Median / High sum:{" "}
              <strong>{formatViewsCompact(predictedGrossLowViews)}</strong> /{" "}
              <strong className="text-[#1C588C]">
                {formatViewsCompact(predictedGrossMedianViews)}
              </strong>{" "}
              / <strong>{formatViewsCompact(predictedGrossHighViews)}</strong>
            </p>
            <p className="mt-1 text-[#788391]">
              Individual intervals are CQR-calibrated; summed totals are illustrative only and do
              not represent deduplicated unique reach.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};
