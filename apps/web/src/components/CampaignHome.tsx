import React, { useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Database,
  Layers,
  Loader2,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { formatInr, formatPct, formatViewsCompact } from "../formatters";
import type {
  BackendConnectionState,
  CampaignPlanResponse,
  CreatorsResponse,
  HealthResponse,
  ModelReportResponse,
} from "../types";

interface CampaignHomeProps {
  health: HealthResponse | null;
  report: ModelReportResponse | null;
  creators: CreatorsResponse | null;
  activePlan: CampaignPlanResponse | null;
  connectionState: BackendConnectionState;
  loading: boolean;
  error: string | null;
  canRetry?: boolean;
  onRetryConnection?: () => void;
  onSubmitBrief: (payload: {
    brief: string;
    budget_inr?: number;
    package_type?: "integrated" | "dedicated" | "short_mention";
  }) => Promise<void>;
  onNavigateEvidence: () => void;
  onNavigateWorkspace: () => void;
}

const CAMPAIGN_PRESETS: {
  id: string;
  label: string;
  categoryHint: string;
  tag: string;
  budget_inr: number;
  brief: string;
}[] = [
  {
    id: "skincare",
    label: "Skincare launch",
    categoryHint: "Education · Consumer",
    tag: "₹10,00,000 · Demo preset",
    budget_inr: 1_000_000,
    brief:
      "We're launching an affordable sunscreen for college students in India. Our budget is ₹10 lakh. We want awareness and strong engagement. Prioritize educational creators.",
  },
  {
    id: "tech",
    label: "Technology product launch",
    categoryHint: "Science & Tech",
    tag: "₹10,00,000",
    budget_inr: 1_000_000,
    brief:
      "Launching an AI-assisted developer workspace tool in India. Budget is ₹10,00,000 across Science & Technology and Education creators with balanced risk.",
  },
  {
    id: "education",
    label: "Education campaign",
    categoryHint: "Conservative risk",
    tag: "₹6,00,000",
    budget_inr: 600_000,
    brief:
      "Promoting an online career upskilling and coding cohort for university graduates across India. Budget ₹6 lakh. Prefer reliable Education creators with conservative downside risk.",
  },
  {
    id: "fashion",
    label: "Fashion brand awareness",
    categoryHint: "Style & Entertainment",
    tag: "₹8,00,000",
    budget_inr: 800_000,
    brief:
      "Building awareness for a sustainable everyday apparel line in India. Budget ₹8 lakh across Howto & Style and Entertainment creators.",
  },
];

export const CampaignHome: React.FC<CampaignHomeProps> = ({
  health,
  report,
  creators,
  activePlan,
  connectionState,
  loading,
  error,
  canRetry = false,
  onRetryConnection,
  onSubmitBrief,
  onNavigateEvidence,
  onNavigateWorkspace,
}) => {
  const [brief, setBrief] = useState("");
  const [budgetInr, setBudgetInr] = useState("1000000");
  const [packageType, setPackageType] = useState<"integrated" | "dedicated" | "short_mention">(
    "integrated"
  );
  const [validationError, setValidationError] = useState<string | null>(null);

  const numericBudget = Number(budgetInr);
  const validBudget = budgetInr.trim() !== "" && Number.isFinite(numericBudget) && numericBudget > 0;

  const cal = report?.calibration;
  const testPrimary = report?.model_comparisons.find((m) => m.split === "chronological_test");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (loading) return;

    const trimmed = brief.trim();
    if (trimmed.length < 10) {
      setValidationError("Please enter a campaign brief of at least 10 characters.");
      return;
    }
    if (!validBudget) {
      setValidationError("Please provide a positive campaign budget in INR.");
      return;
    }
    setValidationError(null);
    await onSubmitBrief({
      brief: trimmed,
      budget_inr: numericBudget,
      package_type: packageType,
    });
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6 py-6 lg:py-8">
      {/* Top Editorial Lead + Live Readiness Strip */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-[#5A6573]">
            CREATOR CAMPAIGN INTELLIGENCE
          </p>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-[#19212B] sm:text-3xl">
            Make every campaign decision count.
          </h1>
          <p className="mt-2 max-w-xl text-sm leading-relaxed text-[#5A6573]">
            Tell us your campaign goal, constraints, and INR budget. SPEND IT RIGHT pairs
            chronological CatBoost quantile intervals with three specialist agents and an exact
            integer knapsack allocator.
          </p>
        </div>

        {/* Live System / Model Readiness Surface (pastel semantic tint) */}
        <div className="lg:col-span-5">
          {health && connectionState === "ONLINE" ? (
            <div
              className={`flex h-full flex-col justify-between rounded-2xl border p-4 ${
                health.dataset_ready && health.model_ready
                  ? "border-[#CBE3D4] bg-[#DFEFE4]/65"
                  : "border-[#E8DCBA] bg-[#F5EFD9]/70"
              }`}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-start gap-2.5">
                  {health.dataset_ready && health.model_ready ? (
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#25866B]" />
                  ) : (
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#C38B38]" />
                  )}
                  <div>
                    <p className="text-sm font-semibold text-[#19212B]">
                      {health.dataset_ready && health.model_ready
                        ? "CatBoost Quantile Models & Historical Cohort Ready"
                        : "Backend Connected — Models or Dataset Not Ready"}
                    </p>
                    <p className="mt-0.5 text-xs text-[#5A6573]">{health.message}</p>
                  </div>
                </div>
              </div>
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-black/5 pt-2.5 text-xs">
                <span className="break-all font-mono text-[11px] text-[#5A6573]">
                  {report?.model_version ?? "strict_prepub_v2"}
                </span>
                <button
                  type="button"
                  onClick={onNavigateEvidence}
                  className="shrink-0 font-medium text-[#19212B] underline-offset-2 hover:underline"
                >
                  Inspect Model Evidence →
                </button>
              </div>
            </div>
          ) : (
            <div className="flex h-full flex-col justify-between rounded-2xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
              <div className="flex items-center gap-2 text-xs font-medium text-[#5A6573]">
                <Database className="h-4 w-4 text-[#6CA9DB]" />
                <span>Awaiting live backend telemetry...</span>
              </div>
              <p className="mt-2 text-xs text-[#788391]">
                You can draft your campaign brief below; brief state is preserved during startup.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Main Split Workspace: Brief Form (7 cols) + Intelligence Summary & Presets (5 cols) */}
      <div className="grid gap-6 lg:grid-cols-12 lg:items-start">
        {/* Left: Primary Brief Entry Card */}
        <form
          noValidate
          onSubmit={handleSubmit}
          className="surface-card p-6 lg:col-span-7"
        >
          <div className="flex items-center justify-between border-b border-[#E7EBF0] pb-4">
            <div>
              <label htmlFor="campaign-brief" className="text-sm font-semibold text-[#19212B]">
                Campaign Brief
              </label>
              <p className="mt-0.5 text-xs text-[#788391]">
                Describe product, audience, preferred categories, and risk posture
              </p>
            </div>
            <span className="rounded-lg bg-[#E3F0FC] px-2.5 py-1 text-[11px] font-medium text-[#1C588C]">
              Natural language · INR
            </span>
          </div>

          <textarea
            id="campaign-brief"
            rows={5}
            value={brief}
            onChange={(e) => {
              setBrief(e.target.value);
              if (validationError) setValidationError(null);
            }}
            placeholder="We're launching an affordable sunscreen for college students in India. Our budget is ₹10 lakh. We want awareness and strong engagement. Prioritize educational creators."
            className="mt-4 w-full rounded-xl border border-[#D8E0EA] bg-[#F7F9FC] p-4 text-sm leading-relaxed text-[#19212B] placeholder:text-[#8894A4] focus:border-[#6CA9DB] focus:bg-white focus:outline-none"
          />

          <div className="mt-5 grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="budget-inr" className="block text-xs font-medium text-[#5A6573]">
                Campaign Budget (INR)
              </label>
              <input
                id="budget-inr"
                type="number"
                min={1000}
                step={1000}
                value={budgetInr}
                onChange={(e) => {
                  setBudgetInr(e.target.value);
                  if (validationError) setValidationError(null);
                }}
                className="mt-1.5 w-full rounded-xl border border-[#D8E0EA] bg-[#F7F9FC] px-3.5 py-2.5 text-sm font-semibold text-[#19212B] tabular-nums focus:border-[#6CA9DB] focus:bg-white focus:outline-none"
              />
              <p className="mt-1 text-[11px] text-[#788391] tabular-nums">
                {validBudget ? formatInr(numericBudget) : "Enter valid INR amount"}
              </p>
            </div>

            <div>
              <label htmlFor="package-type" className="block text-xs font-medium text-[#5A6573]">
                Simulated Package Format
              </label>
              <select
                id="package-type"
                value={packageType}
                onChange={(e) =>
                  setPackageType(e.target.value as "integrated" | "dedicated" | "short_mention")
                }
                className="mt-1.5 w-full rounded-xl border border-[#D8E0EA] bg-[#F7F9FC] px-3.5 py-2.5 text-sm text-[#19212B] focus:border-[#6CA9DB] focus:bg-white focus:outline-none"
              >
                <option value="integrated">Integrated Mention (1.00x)</option>
                <option value="dedicated">Dedicated Video (1.35x)</option>
                <option value="short_mention">Short Shoutout (0.75x)</option>
              </select>
              <p className="mt-1 text-[11px] text-[#788391]">
                Fees are simulated demo assumptions in INR
              </p>
            </div>
          </div>

          {(validationError || error) && (
            <div
              role="alert"
              className="mt-4 flex flex-col justify-between gap-2 rounded-xl border border-[#F0CDCD] bg-[#FBF0F0] px-4 py-3 text-xs text-[#943B3B] sm:flex-row sm:items-center"
            >
              <span>{validationError ?? error}</span>
              {!validationError && canRetry && onRetryConnection && (
                <button
                  type="button"
                  onClick={onRetryConnection}
                  className="shrink-0 self-start rounded-lg border border-[#E2B5B5] bg-white px-2.5 py-1 text-[11px] font-medium text-[#943B3B] hover:bg-[#FDF7F7] sm:self-auto"
                >
                  Retry Connection
                </button>
              )}
            </div>
          )}

          <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-[#E7EBF0] pt-5">
            <span className="inline-flex items-center gap-1.5 text-xs text-[#788391]">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Deterministic 0/1 Knapsack · Hard Budget Cap
            </span>
            <button
              type="submit"
              disabled={loading}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#202321] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#2F3532] disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Optimizing Plan...
                </>
              ) : (
                <>
                  Generate Campaign Plan
                  <ArrowRight className="h-4 w-4" />
                </>
              )}
            </button>
          </div>
        </form>

        {/* Right: Quick Presets + Real Platform Evidence / Active Session */}
        <div className="space-y-4 lg:col-span-5">
          {/* Example Briefs */}
          <div className="surface-card p-5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[#5A6573]">
                Example Campaign Briefs
              </h3>
              <span className="text-[11px] text-[#788391]">Click to populate</span>
            </div>
            <div className="mt-3 divide-y divide-[#E7EBF0]">
              {CAMPAIGN_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => {
                    setBrief(preset.brief);
                    setBudgetInr(String(preset.budget_inr));
                    setValidationError(null);
                  }}
                  className="flex w-full items-center justify-between gap-3 py-3 text-left transition-colors first:pt-1 last:pb-1 hover:bg-[#F7F9FC]"
                >
                  <div>
                    <span className="block text-[13px] font-medium text-[#19212B]">
                      {preset.label}
                    </span>
                    <span className="block text-[11px] text-[#788391]">
                      {preset.categoryHint}
                    </span>
                  </div>
                  <span className="shrink-0 rounded-lg bg-[#F7F9FC] px-2.5 py-1 text-[11px] font-medium text-[#5A6573] tabular-nums">
                    {preset.tag}
                  </span>
                </button>
              ))}
            </div>
          </div>

          {/* Live Session Campaign OR Real Dataset Overview Card */}
          {activePlan ? (
            <div className="rounded-2xl border border-[#CBE0F7] bg-[#E3F0FC]/75 p-5">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#1C588C]">
                  <Layers className="h-3.5 w-3.5" />
                  Recent Session Allocation
                </span>
                <span className="font-mono text-[11px] text-[#1C588C]">
                  {activePlan.campaign_id}
                </span>
              </div>
              <div className="mt-3 grid grid-cols-2 gap-3 tabular-nums">
                <div>
                  <p className="text-[11px] text-[#5A6573]">Allocated / Budget</p>
                  <p className="text-base font-semibold text-[#19212B]">
                    {formatInr(activePlan.total_allocated_inr)}
                  </p>
                  <p className="text-[11px] text-[#5A6573]">
                    of {formatInr(activePlan.budget_inr)}
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#5A6573]">Median Views (Organic)</p>
                  <p className="text-base font-semibold text-[#19212B]">
                    {formatViewsCompact(activePlan.predicted_gross_median_views)}
                  </p>
                  <p className="text-[11px] text-[#5A6573]">
                    {activePlan.total_creators_selected} creators selected
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={onNavigateWorkspace}
                className="mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#202321] px-4 py-2 text-xs font-medium text-white hover:bg-[#2F3532]"
              >
                Resume in Campaign Workspace
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          ) : (
            <div className="rounded-2xl border border-[#DDD4EC] bg-[#EAE4F3]/55 p-5">
              <div className="flex items-center gap-2 text-xs font-semibold text-[#19212B]">
                <Sparkles className="h-4 w-4 text-[#5D4B8A]" />
                <span>Verified Historical Scope</span>
              </div>
              <div className="mt-3 grid grid-cols-3 gap-3 text-xs tabular-nums">
                <div>
                  <p className="text-[11px] text-[#5A6573]">Catalog Pool</p>
                  <p className="mt-0.5 font-semibold text-[#19212B]">
                    {creators?.available ? creators.total_count : "—"}
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#5A6573]">CQR Coverage</p>
                  <p className="mt-0.5 font-semibold text-[#19212B]">
                    {cal?.empirical_coverage !== null && cal?.empirical_coverage !== undefined
                      ? formatPct(cal.empirical_coverage, 1)
                      : "—"}
                  </p>
                </div>
                <div>
                  <p className="text-[11px] text-[#5A6573]">Test Rank ρ</p>
                  <p className="mt-0.5 font-semibold text-[#19212B]">
                    {testPrimary?.spearman_rho !== null && testPrimary?.spearman_rho !== undefined
                      ? testPrimary.spearman_rho.toFixed(3)
                      : "—"}
                  </p>
                </div>
              </div>
              <p className="mt-3 text-[11px] leading-relaxed text-[#5A6573]">
                Outputs represent near-7-day organic YouTube India Trending views (5–9d cohort) and
                simulated INR rate-card assumptions—never guaranteed sponsored reach.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
