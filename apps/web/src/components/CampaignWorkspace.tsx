import React, { useState } from "react";
import { ChevronDown, ChevronUp, ShieldAlert, TrendingUp, Users } from "lucide-react";
import { formatInr, formatPct, formatViews, formatViewsCompact } from "../formatters";
import type { AllocatedCreator, CampaignPlanResponse, SessionRevisionEntry } from "../types";
import { BudgetAllocationChart } from "./BudgetAllocationChart";
import { CreatorDetailPanel } from "./CreatorDetailPanel";
import { DecisionCopilot } from "./DecisionCopilot";

interface CampaignWorkspaceProps {
  plan: CampaignPlanResponse | null;
  loading: boolean;
  error: string | null;
  canRetry?: boolean;
  onRetryConnection?: () => void;
  revisionHistory: SessionRevisionEntry[];
  onRevisePlan: (instruction: string) => Promise<boolean>;
  onNavigateHome: () => void;
}

export const CampaignWorkspace: React.FC<CampaignWorkspaceProps> = ({
  plan,
  loading,
  error,
  canRetry = false,
  onRetryConnection,
  revisionHistory,
  onRevisePlan,
  onNavigateHome,
}) => {
  const [selectedCreator, setSelectedCreator] = useState<AllocatedCreator | null>(null);
  const [showRejected, setShowRejected] = useState(false);

  if (!plan) {
    return (
      <div className="mx-auto max-w-4xl py-16">
        <div className="rounded-lg border border-[#DFD9CC] bg-white p-8 text-center">
          <h2 className="font-editorial text-2xl text-[#1C1F23]">No Active Campaign Plan</h2>
          <p className="mx-auto mt-2 max-w-lg text-sm text-[#586069]">
            Submit a campaign brief on Campaign Planner to execute Trend Scout, Influencer Intel,
            and Campaign Auditor and generate an INR spending plan.
          </p>
          <button
            type="button"
            onClick={onNavigateHome}
            className="mt-5 rounded-md bg-[#1A6B68] px-4 py-2 text-sm font-medium text-white hover:bg-[#145452]"
          >
            Open Campaign Planner
          </button>
        </div>
      </div>
    );
  }

  const utilizationPct =
    plan.budget_inr > 0 ? (plan.total_allocated_inr / plan.budget_inr) * 100 : 0;

  return (
    <div className="mx-auto max-w-6xl space-y-6 py-6 lg:py-8">
      {/* Top Section */}
      <div className="flex flex-col justify-between gap-4 border-b border-[#DFD9CC] pb-5 md:flex-row md:items-end">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[#1A6B68]">
            Campaign Workspace · {plan.campaign_id}
          </p>
          <h1 className="font-editorial mt-1 text-2xl text-[#1C1F23] sm:text-3xl">
            {plan.parsed_brief.objective}
          </h1>
          <p className="mt-1.5 text-xs text-[#586069]">{plan.executive_summary}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded border border-[#DFD9CC] bg-white px-2.5 py-1 font-medium text-[#1C1F23]">
            Budget: {formatInr(plan.budget_inr)}
          </span>
          <span className="rounded border border-[#DFD9CC] bg-white px-2.5 py-1 font-medium text-[#1C1F23]">
            Risk: {plan.parsed_brief.risk_tolerance}
          </span>
          <span className="rounded border border-[#1A6B68]/30 bg-[#E8F1F0] px-2.5 py-1 font-medium text-[#1A6B68]">
            Optimized ({plan.parsed_brief.parser_mode})
          </span>
        </div>
      </div>

      {/* Financial Overview Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
          <p className="text-xs text-[#586069]">Campaign Budget</p>
          <p className="mt-1 text-xl font-semibold text-[#1C1F23] tabular-nums">
            {formatInr(plan.budget_inr)}
          </p>
          <p className="mt-1 text-[11px] text-[#788089]">Hard cap enforced</p>
        </div>

        <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
          <p className="text-xs text-[#586069]">Allocated (Simulated INR)</p>
          <p className="mt-1 text-xl font-semibold text-[#1A6B68] tabular-nums">
            {formatInr(plan.total_allocated_inr)}
          </p>
          <p className="mt-1 text-[11px] text-[#788089] tabular-nums">
            {utilizationPct.toFixed(1)}% of budget
          </p>
        </div>

        <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
          <p className="text-xs text-[#586069]">Unallocated Remainder</p>
          <p className="mt-1 text-xl font-semibold text-[#1C1F23] tabular-nums">
            {formatInr(plan.unallocated_inr)}
          </p>
          <p className="mt-1 text-[11px] text-[#788089]">Preserved unspent balance</p>
        </div>

        <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
          <p className="text-xs text-[#586069]">Selected Creators</p>
          <p className="mt-1 text-xl font-semibold text-[#1C1F23] tabular-nums">
            {plan.total_creators_selected}
          </p>
          <p className="mt-1 text-[11px] text-[#788089]">
            {plan.rejected_creators.length} rejected shown
          </p>
        </div>

        <div className="rounded-lg border border-[#DFD9CC] bg-white p-4">
          <p className="text-xs text-[#586069]">Predicted Gross Median Views</p>
          <p className="mt-1 text-xl font-semibold text-[#1C1F23] tabular-nums">
            {formatViewsCompact(plan.predicted_gross_median_views)}
          </p>
          <p className="mt-1 text-[11px] text-[#788089]">
            Organic historical estimate (not guaranteed)
          </p>
        </div>
      </div>

      {/* Mandatory Disclosures */}
      <div className="rounded-md border border-[#EAB308]/40 bg-[#FEF9C3]/55 px-4 py-3 text-xs leading-relaxed text-[#854D0E]">
        <strong>Simulated Pricing &amp; Estimate Disclosure:</strong> Creator fees are{" "}
        <strong>SIMULATED assumptions in INR</strong>, not real Indian market quotations.{" "}
        {plan.views_disclaimer}
      </div>

      {/* Budget Visualization */}
      <BudgetAllocationChart
        budgetInr={plan.budget_inr}
        totalAllocatedInr={plan.total_allocated_inr}
        unallocatedInr={plan.unallocated_inr}
        selectedCreators={plan.selected_creators}
        predictedGrossLowViews={plan.predicted_gross_low_views}
        predictedGrossMedianViews={plan.predicted_gross_median_views}
        predictedGrossHighViews={plan.predicted_gross_high_views}
      />

      {/* Portfolio Table */}
      <section className="overflow-hidden rounded-lg border border-[#DFD9CC] bg-white">
        <div className="flex flex-col justify-between gap-2 border-b border-[#DFD9CC] px-5 py-3.5 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-sm font-semibold text-[#1C1F23]">
              Recommended Portfolio ({plan.selected_creators.length} Creators)
            </h2>
            <p className="text-xs text-[#586069]">
              Click any creator row to inspect prediction evidence, historical baseline, and audit
              findings.
            </p>
          </div>
          <span className="text-[11px] text-[#788089]">{plan.optimization_explanation}</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#FAF9F5] text-[11px] uppercase tracking-wider text-[#586069]">
              <tr>
                <th className="px-4 py-3 font-medium">Creator ID</th>
                <th className="px-4 py-3 text-right font-medium">Simulated Fee</th>
                <th className="px-4 py-3 text-right font-medium">Lower Views</th>
                <th className="px-4 py-3 text-right font-medium">Median Views</th>
                <th className="px-4 py-3 text-right font-medium">Upper Views</th>
                <th className="px-4 py-3 text-right font-medium">Campaign Fit</th>
                <th className="px-4 py-3 text-right font-medium">Reliability</th>
                <th className="px-4 py-3 font-medium">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EDE9DF]">
              {plan.selected_creators.map((c) => (
                <tr
                  key={c.creator_id}
                  aria-label={`Inspect ${c.creator_id}`}
                  onClick={() => setSelectedCreator(c)}
                  className="cursor-pointer transition-colors hover:bg-[#FAF9F5]"
                >
                  <td className="px-4 py-3 font-medium text-[#1C1F23]">
                    <div className="text-[#1A6B68] underline-offset-2 hover:underline">
                      {c.creator_id}
                    </div>
                    <div className="text-[11px] font-normal text-[#586069]">
                      {c.primary_category} · {c.evidence_count} posts
                    </div>
                  </td>
                  <td className="px-4 py-3 text-right font-medium tabular-nums">
                    <div>{formatInr(c.allocated_fee_inr)}</div>
                    <div className="text-[10px] font-normal text-[#788089]">SIMULATED</div>
                  </td>
                  <td className="px-4 py-3 text-right text-[#586069] tabular-nums">
                    {formatViews(c.predicted_views_low)}
                  </td>
                  <td className="px-4 py-3 text-right font-semibold text-[#1A6B68] tabular-nums">
                    {formatViews(c.predicted_views_median)}
                  </td>
                  <td className="px-4 py-3 text-right text-[#586069] tabular-nums">
                    {formatViews(c.predicted_views_high)}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums">
                    {formatPct(c.campaign_fit_score, 0)}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums">
                    {formatPct(c.reliability_score, 0)}
                  </td>
                  <td className="px-4 py-3">
                    <span className="inline-block rounded border border-[#1A6B68]/30 bg-[#E8F1F0] px-2 py-0.5 text-[11px] font-medium text-[#1A6B68]">
                      Selected ({c.eligibility_status})
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Rejected Candidates Toggle */}
        {plan.rejected_creators.length > 0 && (
          <div className="border-t border-[#DFD9CC] bg-[#FAF9F5]">
            <button
              type="button"
              onClick={() => setShowRejected((prev) => !prev)}
              className="flex w-full items-center justify-between px-5 py-3 text-xs font-medium text-[#1C1F23] hover:bg-[#EDE9DF]/60"
            >
              <span>
                Inspect Top Rejected Candidates ({plan.rejected_creators.length} shown)
              </span>
              {showRejected ? (
                <ChevronUp className="h-4 w-4 text-[#586069]" />
              ) : (
                <ChevronDown className="h-4 w-4 text-[#586069]" />
              )}
            </button>
            {showRejected && (
              <div className="overflow-x-auto border-t border-[#DFD9CC] bg-white">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#FAF9F5] text-[11px] uppercase text-[#586069]">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Creator ID</th>
                      <th className="px-4 py-2.5 font-medium">Category</th>
                      <th className="px-4 py-2.5 text-right font-medium">Simulated Fee</th>
                      <th className="px-4 py-2.5 text-right font-medium">Adjusted Value</th>
                      <th className="px-4 py-2.5 font-medium">Rejection Reason</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EDE9DF]">
                    {plan.rejected_creators.map((r) => (
                      <tr key={r.creator_id}>
                        <td className="px-4 py-2 font-medium text-[#1C1F23]">{r.creator_id}</td>
                        <td className="px-4 py-2 text-[#586069]">{r.primary_category}</td>
                        <td className="px-4 py-2 text-right tabular-nums">
                          {formatInr(r.estimated_fee_inr)}
                        </td>
                        <td className="px-4 py-2 text-right tabular-nums">
                          {formatViews(r.adjusted_value)}
                        </td>
                        <td className="px-4 py-2 text-[#586069]">{r.rejection_reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Baseline Proxy Summary */}
      <section className="rounded-lg border border-[#DFD9CC] bg-white p-4 text-xs text-[#586069]">
        <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
          <div>
            <span className="font-semibold text-[#1C1F23]">
              Same-Budget Baseline ({plan.baseline_comparison.strategy_name}):
            </span>{" "}
            {plan.baseline_comparison.creators_selected} creator(s),{" "}
            {formatInr(plan.baseline_comparison.allocated_budget_inr)} allocated,{" "}
            {formatViewsCompact(plan.baseline_comparison.predicted_gross_median_views)} predicted
            median views
            {plan.baseline_comparison.delta_vs_baseline_pct !== null && (
              <>
                {" "}
                (Optimized delta:{" "}
                <strong className="text-[#1A6B68]">
                  {plan.baseline_comparison.delta_vs_baseline_pct >= 0 ? "+" : ""}
                  {plan.baseline_comparison.delta_vs_baseline_pct.toFixed(1)}%
                </strong>
                )
              </>
            )}
            .
          </div>
        </div>
        <p className="mt-1 text-[11px] text-[#788089]">{plan.baseline_comparison.note}</p>
      </section>

      {/* Three Specialist Agent Sections */}
      <section className="grid gap-4 md:grid-cols-3">
        {plan.agent_reports.map((agent) => {
          const Icon =
            agent.agent_name === "Trend Scout"
              ? TrendingUp
              : agent.agent_name === "Influencer Intel"
                ? Users
                : ShieldAlert;
          const decisionInfluence =
            agent.agent_name === "Trend Scout"
              ? "Influences bounded trend_multiplier [0.85, 1.15] per category."
              : agent.agent_name === "Influencer Intel"
                ? "Supplies calibrated CatBoost P10/P50/P90 intervals and risk_adjusted_views."
                : "Sets eligibility_status, campaign_fit_score, reliability_score, and audit_multiplier.";

          return (
            <div key={agent.agent_name} className="rounded-lg border border-[#DFD9CC] bg-white p-5">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Icon className="h-4 w-4 text-[#1A6B68]" />
                  <h3 className="text-sm font-semibold text-[#1C1F23]">{agent.agent_name}</h3>
                </div>
                <span className="rounded bg-[#EDE9DF] px-2 py-0.5 text-[11px] font-medium text-[#1C1F23] tabular-nums">
                  Conf {(agent.confidence * 100).toFixed(0)}%
                </span>
              </div>
              <p className="mt-2.5 text-xs leading-relaxed text-[#586069]">{agent.summary}</p>
              <p className="mt-2 text-[11px] font-medium text-[#1A6B68]">{decisionInfluence}</p>
              {agent.evidence.length > 0 && (
                <ul className="mt-2.5 space-y-1 border-t border-[#EDE9DF] pt-2.5 text-xs text-[#1C1F23]">
                  {agent.evidence.slice(0, 4).map((ev, idx) => (
                    <li key={idx}>• {ev}</li>
                  ))}
                </ul>
              )}
              {agent.limitations.length > 0 && (
                <p className="mt-2.5 text-[11px] text-[#788089]">
                  Limitation: {agent.limitations[0]}
                </p>
              )}
            </div>
          );
        })}
      </section>

      {/* Decision Copilot */}
      <DecisionCopilot
        loading={loading}
        error={error}
        canRetry={canRetry}
        onRetryConnection={onRetryConnection}
        revisionHistory={revisionHistory}
        sampleCreatorIds={plan.selected_creators.map((c) => c.creator_id)}
        onRevise={onRevisePlan}
      />

      {/* Creator Detail Slide-Over Panel */}
      <CreatorDetailPanel
        creator={selectedCreator}
        agentReports={plan.agent_reports}
        onClose={() => setSelectedCreator(null)}
      />
    </div>
  );
};
