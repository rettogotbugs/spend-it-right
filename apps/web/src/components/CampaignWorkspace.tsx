import React, { useState } from "react";
import { ChevronDown, ChevronUp, Info, ShieldAlert, TrendingUp, Users } from "lucide-react";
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
      <div className="mx-auto max-w-3xl py-16">
        <div className="surface-card p-8 text-center">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#788391]">
            CAMPAIGN WORKSPACE
          </p>
          <h2 className="mt-2 text-2xl font-semibold text-[#19212B]">No Active Campaign Plan</h2>
          <p className="mx-auto mt-2 max-w-md text-sm text-[#5A6573]">
            Submit a campaign brief on Campaign Planner to execute Trend Scout, Influencer Intel,
            and Campaign Auditor and generate a deterministic INR spending plan.
          </p>
          <button
            type="button"
            onClick={onNavigateHome}
            className="mt-6 rounded-xl bg-[#202321] px-5 py-2.5 text-sm font-medium text-white hover:bg-[#2F3532]"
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
      {/* Control-Room Objective Banner */}
      <div className="flex flex-col justify-between gap-4 border-b border-[#E7EBF0] pb-5 md:flex-row md:items-end">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono rounded-md bg-[#E3F0FC] px-2 py-0.5 text-[11px] font-medium text-[#1C588C]">
              {plan.campaign_id}
            </span>
            <span className="text-xs text-[#788391]">Active Portfolio Plan</span>
          </div>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight text-[#19212B]">
            {plan.parsed_brief.objective}
          </h1>
          <p className="mt-1 text-xs text-[#5A6573]">{plan.executive_summary}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded-lg border border-[#E7EBF0] bg-[#F7F9FC] px-3 py-1.5 font-medium text-[#19212B] tabular-nums">
            Cap: {formatInr(plan.budget_inr)}
          </span>
          <span className="rounded-lg border border-[#E7EBF0] bg-[#F7F9FC] px-3 py-1.5 font-medium capitalize text-[#19212B]">
            Risk: {plan.parsed_brief.risk_tolerance}
          </span>
          <span className="rounded-lg bg-[#DFEFE4] px-3 py-1.5 font-medium text-[#25866B]">
            Parser: {plan.parsed_brief.parser_mode}
          </span>
        </div>
      </div>

      {/* Intentional Asymmetric Overview Row (restrained pastel differentiation) */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-12">
        <div className="rounded-2xl border border-[#CBE0F7] bg-[#E3F0FC]/70 p-4 lg:col-span-4">
          <div className="flex items-center justify-between text-xs text-[#5A6573]">
            <span>Allocated Budget (Simulated INR)</span>
            <span className="font-medium text-[#1C588C] tabular-nums">
              {utilizationPct.toFixed(1)}% utilized
            </span>
          </div>
          <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
            {formatInr(plan.total_allocated_inr)}
          </p>
          <p className="mt-1 text-[11px] text-[#5A6573] tabular-nums">
            Budget <strong className="text-[#19212B]">{formatInr(plan.budget_inr)}</strong> ·
            Unallocated {formatInr(plan.unallocated_inr)}
          </p>
        </div>

        <div className="rounded-2xl border border-[#DDD4EC] bg-[#EAE4F3]/60 p-4 lg:col-span-3">
          <p className="text-xs text-[#5A6573]">Predicted Gross Median Views</p>
          <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
            {formatViewsCompact(plan.predicted_gross_median_views)}
          </p>
          <p className="mt-1 text-[11px] text-[#5A6573]">
            Organic historical estimate (not guaranteed)
          </p>
        </div>

        <div className="surface-card p-4 lg:col-span-2">
          <p className="text-xs text-[#5A6573]">Creators Selected</p>
          <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
            {plan.total_creators_selected}
          </p>
          <p className="mt-1 text-[11px] text-[#788391]">
            {plan.rejected_creators.length} rejected shown
          </p>
        </div>

        <div className="rounded-2xl border border-[#E8DCBA] bg-[#F5EFD9]/60 p-4 lg:col-span-3">
          <p className="text-xs text-[#5A6573]">Same-Budget Proxy Delta</p>
          <p className="mt-1.5 text-2xl font-semibold text-[#19212B] tabular-nums">
            {plan.baseline_comparison.delta_vs_baseline_pct !== null
              ? `${plan.baseline_comparison.delta_vs_baseline_pct >= 0 ? "+" : ""}${plan.baseline_comparison.delta_vs_baseline_pct.toFixed(1)}%`
              : "N/A"}
          </p>
          <p className="mt-1 text-[11px] leading-snug text-[#6E4D16]">
            vs. {plan.baseline_comparison.strategy_name}
          </p>
        </div>
      </div>

      {/* Mandatory Simulated Fee & Estimate Disclosure */}
      <div className="flex items-start gap-2.5 rounded-xl border border-[#E8DCBA] bg-[#F5EFD9]/45 px-4 py-3 text-xs leading-relaxed text-[#6E4D16]">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#C38B38]" />
        <p>
          <strong className="text-[#19212B]">Simulated Pricing &amp; Estimate Disclosure:</strong>{" "}
          Creator fees are <strong>SIMULATED assumptions in INR</strong>, not real Indian market
          quotations. {plan.views_disclaimer}
        </p>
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

      {/* Recommended Creators Table */}
      <section className="surface-card overflow-hidden">
        <div className="flex flex-col justify-between gap-2 border-b border-[#E7EBF0] px-6 py-4 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-sm font-semibold text-[#19212B]">
              Recommended Portfolio ({plan.selected_creators.length} Creators)
            </h2>
            <p className="text-xs text-[#788391]">
              Select any creator row to open their quantile evidence dossier and audit breakdown.
            </p>
          </div>
          <span className="max-w-md text-right text-[11px] text-[#788391]">
            {plan.optimization_explanation}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#E7EBF0] bg-[#F7F9FC] text-[11px] font-medium uppercase tracking-wider text-[#788391]">
              <tr>
                <th className="px-6 py-3">Creator</th>
                <th className="px-4 py-3 text-right">Simulated Fee</th>
                <th className="px-4 py-3 text-right">Lower (P10)</th>
                <th className="px-4 py-3 text-right">Median (P50)</th>
                <th className="px-4 py-3 text-right">Upper (P90)</th>
                <th className="px-4 py-3 text-right">Fit</th>
                <th className="px-4 py-3 text-right">Reliability</th>
                <th className="px-6 py-3">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E7EBF0]">
              {plan.selected_creators.map((c) => (
                <tr
                  key={c.creator_id}
                  aria-label={`Inspect ${c.creator_id}`}
                  onClick={() => setSelectedCreator(c)}
                  className="cursor-pointer transition-colors hover:bg-[#F7F9FC]"
                >
                  <td className="px-6 py-3.5">
                    <div className="flex items-center gap-3">
                      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#E3F0FC] font-mono text-[10px] font-semibold text-[#1C588C]">
                        {c.creator_id.replace("CR-", "")}
                      </span>
                      <div>
                        <div className="font-semibold text-[#19212B] hover:underline">
                          {c.creator_id}
                        </div>
                        <div className="text-[11px] text-[#788391]">
                          {c.primary_category} · {c.evidence_count} prior posts
                        </div>
                      </div>
                    </div>
                  </td>
                  <td className="px-4 py-3.5 text-right font-medium text-[#19212B] tabular-nums">
                    <div>{formatInr(c.allocated_fee_inr)}</div>
                    <div className="text-[10px] font-normal text-[#788391]">SIMULATED</div>
                  </td>
                  <td className="px-4 py-3.5 text-right text-[#5A6573] tabular-nums">
                    {formatViews(c.predicted_views_low)}
                  </td>
                  <td className="px-4 py-3.5 text-right font-semibold text-[#19212B] tabular-nums">
                    {formatViews(c.predicted_views_median)}
                  </td>
                  <td className="px-4 py-3.5 text-right text-[#5A6573] tabular-nums">
                    {formatViews(c.predicted_views_high)}
                  </td>
                  <td className="px-4 py-3.5 text-right font-medium text-[#19212B] tabular-nums">
                    {formatPct(c.campaign_fit_score, 0)}
                  </td>
                  <td className="px-4 py-3.5 text-right font-medium text-[#19212B] tabular-nums">
                    {formatPct(c.reliability_score, 0)}
                  </td>
                  <td className="px-6 py-3.5">
                    <span
                      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                        c.coordination?.final_decision_status === "recommended_with_review"
                          ? "bg-[#F5EFD9] text-[#94661F]"
                          : "bg-[#DFEFE4] text-[#25866B]"
                      }`}
                    >
                      {c.coordination?.final_decision_status === "recommended_with_review"
                        ? "Recommended w/ Review"
                        : `Selected (${c.eligibility_status})`}
                    </span>
                    {c.coordination?.disagreement_detected && (
                      <div className="mt-0.5 text-[10px] text-[#94661F]">
                        Agent disagreement noted
                      </div>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Expandable Rejected Candidates */}
        {plan.rejected_creators.length > 0 && (
          <div className="border-t border-[#E7EBF0] bg-[#F7F9FC]">
            <button
              type="button"
              onClick={() => setShowRejected((prev) => !prev)}
              className="flex w-full items-center justify-between px-6 py-3.5 text-xs font-medium text-[#19212B] hover:bg-[#EDF2F7]"
            >
              <span>
                Inspect Top Rejected Candidates ({plan.rejected_creators.length} shown; ask Copilot
                about any creator ID)
              </span>
              {showRejected ? (
                <ChevronUp className="h-4 w-4 text-[#5A6573]" />
              ) : (
                <ChevronDown className="h-4 w-4 text-[#5A6573]" />
              )}
            </button>
            {showRejected && (
              <div className="overflow-x-auto border-t border-[#E7EBF0] bg-white">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#F7F9FC] text-[11px] uppercase text-[#788391]">
                    <tr>
                      <th className="px-6 py-2.5 font-medium">Creator ID</th>
                      <th className="px-4 py-2.5 font-medium">Category</th>
                      <th className="px-4 py-2.5 text-right font-medium">Simulated Fee</th>
                      <th className="px-4 py-2.5 text-right font-medium">CatBoost P50</th>
                      <th className="px-4 py-2.5 text-right font-medium">Adjusted Value</th>
                      <th className="px-6 py-2.5 font-medium">Decision &amp; Conflict Resolution</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E7EBF0]">
                    {plan.rejected_creators.map((r) => (
                      <tr key={r.creator_id}>
                        <td className="px-6 py-2.5 font-mono font-medium text-[#19212B]">
                          {r.creator_id}
                        </td>
                        <td className="px-4 py-2.5 text-[#5A6573]">{r.primary_category}</td>
                        <td className="px-4 py-2.5 text-right tabular-nums">
                          {formatInr(r.estimated_fee_inr)}
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums text-[#5A6573]">
                          {r.predicted_views_median != null
                            ? formatViews(r.predicted_views_median)
                            : "—"}
                        </td>
                        <td className="px-4 py-2.5 text-right tabular-nums">
                          {formatViews(r.adjusted_value)}
                        </td>
                        <td className="px-6 py-2.5 text-[#5A6573]">
                          <span className="font-medium text-[#19212B]">
                            {r.coordination?.final_decision_status
                              ? r.coordination.final_decision_status.replace(/_/g, " ")
                              : r.rejection_reason}
                          </span>{" "}
                          <span className="text-[#788391]">({r.rejection_reason})</span>
                          {(r.coordination?.disagreement_summary || r.auditor_summary) && (
                            <span className="mt-0.5 block text-[11px] text-[#788391]">
                              {r.coordination?.disagreement_summary ?? r.auditor_summary}
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Baseline Proxy Summary Row */}
      <section className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] px-5 py-3.5 text-xs text-[#5A6573]">
        <p>
          <strong className="text-[#19212B]">
            Same-Budget Baseline ({plan.baseline_comparison.strategy_name}):
          </strong>{" "}
          {plan.baseline_comparison.creators_selected} creator(s),{" "}
          {formatInr(plan.baseline_comparison.allocated_budget_inr)} allocated,{" "}
          {formatViewsCompact(plan.baseline_comparison.predicted_gross_median_views)} predicted
          median views.
        </p>
        <p className="mt-1 text-[11px] text-[#788391]">{plan.baseline_comparison.note}</p>
      </section>

      {/* Three Specialist Agents */}
      <section className="grid gap-4 md:grid-cols-3">
        {plan.agent_reports.map((agent) => {
          const isTrend = agent.agent_name === "Trend Scout";
          const isIntel = agent.agent_name === "Influencer Intel";
          const Icon = isTrend ? TrendingUp : isIntel ? Users : ShieldAlert;
          const iconBg = isTrend
            ? "bg-[#E3F0FC] text-[#1C588C]"
            : isIntel
              ? "bg-[#EAE4F3] text-[#5D4B8A]"
              : "bg-[#DFEFE4] text-[#25866B]";
          const decisionInfluence = isTrend
            ? "Influences bounded trend_multiplier [0.85, 1.15] per YouTube India Trending category (1.00x if sparse)."
            : isIntel
              ? "Supplies calibrated CatBoost P10/P50/P90 intervals and risk_adjusted_views."
              : "Sets eligibility_status, campaign_fit_score, reliability_score, and audit_multiplier.";

          const targetCats = new Set(plan.parsed_brief.target_categories);
          const isAuditor = agent.agent_name === "Campaign Auditor";
          const trendPreview = isTrend
            ? [...agent.findings]
                .sort((a, b) => {
                  const aHit = targetCats.has(String(a.category_name ?? a.topic ?? "")) ? 1 : 0;
                  const bHit = targetCats.has(String(b.category_name ?? b.topic ?? "")) ? 1 : 0;
                  return bHit - aHit;
                })
                .slice(0, 4)
            : [];
          const auditTrustSummary = isAuditor
            ? agent.findings.reduce<Record<string, number>>((acc, item) => {
                const key = String(item.trust_classification ?? "no_significant_anomaly");
                acc[key] = (acc[key] ?? 0) + 1;
                return acc;
              }, {})
            : {};

          return (
            <div key={agent.agent_name} className="surface-card flex flex-col justify-between p-5">
              <div>
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <span
                      className={`flex h-8 w-8 items-center justify-center rounded-lg ${iconBg}`}
                    >
                      <Icon className="h-4 w-4" />
                    </span>
                    <h3 className="text-sm font-semibold text-[#19212B]">{agent.agent_name}</h3>
                  </div>
                  <span className="rounded-lg bg-[#F7F9FC] px-2.5 py-1 text-[11px] font-semibold text-[#19212B] tabular-nums">
                    Conf {(agent.confidence * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="mt-3 text-xs leading-relaxed text-[#5A6573]">{agent.summary}</p>
                <p className="mt-2.5 rounded-lg bg-[#F7F9FC] px-3 py-2 text-[11px] font-medium text-[#19212B]">
                  {decisionInfluence}
                </p>
                {isTrend && trendPreview.length > 0 && (
                  <div className="mt-3 space-y-1.5 border-t border-[#E7EBF0] pt-3">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
                      YouTube India Trending Categories (+4w Horizon)
                    </p>
                    {trendPreview.map((item, idx) => {
                      const catLabel = String(item.category_name ?? item.topic ?? "Unknown");
                      const classification = String(
                        item.trend_classification ?? item.momentum_direction ?? "stable"
                      );
                      const growth = Number(
                        item.estimated_growth_pct ?? item.historical_growth_pct ?? 0
                      );
                      const forecastViews = Number(item.forecast_median_views ?? 0);
                      const obsWeeks = Number(
                        item.historical_observations_used ?? item.evidence_count ?? 0
                      );
                      const badgeClass =
                        classification === "rising"
                          ? "bg-[#DFEFE4] text-[#25866B]"
                          : classification === "declining"
                            ? "bg-[#FBEAEA] text-[#C45C5C]"
                            : classification === "insufficient_evidence"
                              ? "bg-[#F5EFD9] text-[#94661F]"
                              : "bg-[#E3F0FC] text-[#2D6296]";
                      return (
                        <div
                          key={`${catLabel}-${idx}`}
                          className="flex items-center justify-between gap-2 rounded-lg border border-[#E7EBF0] px-2.5 py-1.5 text-[11px]"
                        >
                          <div className="min-w-0">
                            <span className="font-medium text-[#19212B]">{catLabel}</span>
                            {forecastViews > 0 && (
                              <span className="ml-1.5 text-[#788391] tabular-nums">
                                ~{formatViewsCompact(forecastViews)}/wk
                              </span>
                            )}
                          </div>
                          <div className="flex shrink-0 items-center gap-1.5">
                            <span className="tabular-nums text-[#5A6573]">
                              {growth >= 0 ? "+" : ""}
                              {growth.toFixed(1)}% · {obsWeeks}w
                            </span>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${badgeClass}`}>
                              {classification === "insufficient_evidence" ? "sparse" : classification}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
                {isAuditor && agent.findings.length > 0 && (
                  <div className="mt-3 space-y-2 border-t border-[#E7EBF0] pt-3">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
                      Trust &amp; Metadata Constraints (Rule-Based)
                    </p>
                    <div className="flex flex-wrap gap-1.5 text-[10px]">
                      <span className="rounded-full bg-[#DFEFE4] px-2 py-0.5 font-medium text-[#25866B] tabular-nums">
                        Clear: {auditTrustSummary.no_significant_anomaly ?? 0}
                      </span>
                      <span className="rounded-full bg-[#F5EFD9] px-2 py-0.5 font-medium text-[#94661F] tabular-nums">
                        Review: {auditTrustSummary.review_recommended ?? 0}
                      </span>
                      <span className="rounded-full bg-[#E3F0FC] px-2 py-0.5 font-medium text-[#2D6296] tabular-nums">
                        Sparse: {auditTrustSummary.insufficient_evidence ?? 0}
                      </span>
                      <span className="rounded-full bg-[#FBEAEA] px-2 py-0.5 font-medium text-[#C45C5C] tabular-nums">
                        Conflict: {auditTrustSummary.explicit_conflict ?? 0}
                      </span>
                    </div>
                    {(plan.parsed_brief.excluded_topics?.length ||
                      plan.parsed_brief.brand_constraints?.length ||
                      plan.parsed_brief.target_audience) && (
                      <p className="text-[11px] text-[#5A6573]">
                        {plan.parsed_brief.target_audience && (
                          <span>Audience: {plan.parsed_brief.target_audience}. </span>
                        )}
                        {plan.parsed_brief.excluded_topics?.length ? (
                          <span>Avoided: {plan.parsed_brief.excluded_topics.join(", ")}. </span>
                        ) : null}
                        {plan.parsed_brief.brand_constraints?.length ? (
                          <span>Constraints: {plan.parsed_brief.brand_constraints.join(", ")}.</span>
                        ) : null}
                      </p>
                    )}
                  </div>
                )}
                {agent.evidence.length > 0 && (
                  <ul className="mt-3 space-y-1.5 border-t border-[#E7EBF0] pt-3 text-xs text-[#5A6573]">
                    {agent.evidence.slice(0, 4).map((ev, idx) => (
                      <li key={idx}>• {ev}</li>
                    ))}
                  </ul>
                )}
              </div>
              {agent.limitations.length > 0 && (
                <p className="mt-3 border-t border-[#E7EBF0] pt-2.5 text-[11px] text-[#788391]">
                  Limitation: {agent.limitations[0]}
                </p>
              )}
            </div>
          );
        })}
      </section>

      {/* Three-Agent Decision Precedence Policy */}
      {plan.coordination_policy_notes && plan.coordination_policy_notes.length > 0 && (
        <section className="surface-card p-5">
          <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
            Three-Agent Arbitration Hierarchy (Production Policy)
          </p>
          <div className="mt-2.5 grid gap-2 md:grid-cols-2">
            {plan.coordination_policy_notes.map((note, idx) => (
              <p
                key={idx}
                className="rounded-lg border border-[#E7EBF0] bg-[#FAFBFD] px-3 py-2 text-[11px] leading-relaxed text-[#5A6573]"
              >
                {note}
              </p>
            ))}
          </div>
        </section>
      )}

      {/* Decision Copilot */}
      <DecisionCopilot
        loading={loading}
        error={error}
        canRetry={canRetry}
        onRetryConnection={onRetryConnection}
        revisionHistory={revisionHistory}
        sampleCreatorIds={plan.selected_creators.map((c) => c.creator_id)}
        rejectedCreatorIds={plan.rejected_creators.map((r) => r.creator_id)}
        onRevise={onRevisePlan}
      />

      {/* Creator Detail Dossier */}
      <CreatorDetailPanel
        creator={selectedCreator}
        agentReports={plan.agent_reports}
        onClose={() => setSelectedCreator(null)}
      />
    </div>
  );
};
