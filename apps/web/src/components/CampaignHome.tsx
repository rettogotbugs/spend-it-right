import React, { useState } from "react";
import { AlertCircle, ArrowRight, CheckCircle2, Loader2 } from "lucide-react";
import { formatInr } from "../formatters";
import type { BackendConnectionState, HealthResponse } from "../types";

interface CampaignHomeProps {
  health: HealthResponse | null;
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
}

const CAMPAIGN_PRESETS: {
  id: string;
  label: string;
  tag: string;
  budget_inr: number;
  brief: string;
}[] = [
  {
    id: "skincare",
    label: "Skincare launch",
    tag: "₹10,00,000 · Demo preset",
    budget_inr: 1_000_000,
    brief:
      "We're launching an affordable sunscreen for college students in India. Our budget is ₹10 lakh. We want awareness and strong engagement. Prioritize educational creators.",
  },
  {
    id: "tech",
    label: "Technology product launch",
    tag: "₹10,00,000",
    budget_inr: 1_000_000,
    brief:
      "Launching an AI-assisted developer workspace tool in India. Budget is ₹10,00,000 across Science & Technology and Education creators with balanced risk.",
  },
  {
    id: "education",
    label: "Education campaign",
    tag: "₹6,00,000",
    budget_inr: 600_000,
    brief:
      "Promoting an online career upskilling and coding cohort for university graduates across India. Budget ₹6 lakh. Prefer reliable Education creators with conservative downside risk.",
  },
  {
    id: "fashion",
    label: "Fashion brand awareness",
    tag: "₹8,00,000",
    budget_inr: 800_000,
    brief:
      "Building awareness for a sustainable everyday apparel line in India. Budget ₹8 lakh across Howto & Style and Entertainment creators.",
  },
];

export const CampaignHome: React.FC<CampaignHomeProps> = ({
  health,
  connectionState,
  loading,
  error,
  canRetry = false,
  onRetryConnection,
  onSubmitBrief,
  onNavigateEvidence,
}) => {
  const [brief, setBrief] = useState("");
  const [budgetInr, setBudgetInr] = useState("1000000");
  const [packageType, setPackageType] = useState<"integrated" | "dedicated" | "short_mention">(
    "integrated"
  );
  const [validationError, setValidationError] = useState<string | null>(null);

  const numericBudget = Number(budgetInr);
  const validBudget = budgetInr.trim() !== "" && Number.isFinite(numericBudget) && numericBudget > 0;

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
    <div className="mx-auto max-w-4xl py-8 lg:py-12">
      <div className="mb-8 border-b border-[#DFD9CC] pb-6">
        <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-[#1A6B68]">
          CREATOR CAMPAIGN INTELLIGENCE
        </p>
        <h1 className="font-editorial mt-2 text-3xl tracking-tight text-[#1C1F23] sm:text-4xl">
          Make every campaign decision count.
        </h1>
        <p className="mt-2.5 max-w-2xl text-base leading-relaxed text-[#586069]">
          Tell us what you want to achieve. We&apos;ll build an evidence-backed creator spending plan.
        </p>
      </div>

      {health && connectionState === "ONLINE" && (
        <div
          className={`mb-6 flex flex-col justify-between gap-3 rounded-lg border px-4 py-3 text-sm sm:flex-row sm:items-center ${
            health.dataset_ready && health.model_ready
              ? "border-[#1A6B68]/25 bg-[#E8F1F0]/70 text-[#1C1F23]"
              : "border-[#EAB308]/40 bg-[#FEF9C3]/60 text-[#854D0E]"
          }`}
        >
          <div className="flex items-start gap-2.5">
            {health.dataset_ready && health.model_ready ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#1A6B68]" />
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#A16207]" />
            )}
            <div>
              <p className="font-medium">
                {health.dataset_ready && health.model_ready
                  ? "CatBoost Quantile Models & Historical Cohort Ready"
                  : "Backend Connected — Models or Dataset Not Ready"}
              </p>
              <p className="mt-0.5 text-xs text-[#586069]">{health.message}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onNavigateEvidence}
            className="shrink-0 text-left text-xs font-medium text-[#1A6B68] underline-offset-2 hover:underline"
          >
            Inspect Model Evidence
          </button>
        </div>
      )}

      <form
        noValidate
        onSubmit={handleSubmit}
        className="rounded-lg border border-[#DFD9CC] bg-white p-6 shadow-xs"
      >
        <div className="flex items-center justify-between">
          <label htmlFor="campaign-brief" className="text-sm font-semibold text-[#1C1F23]">
            Campaign Brief
          </label>
          <span className="text-xs text-[#788089]">Natural language · INR</span>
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
          className="mt-2.5 w-full rounded-md border border-[#C9C1B0] bg-[#FAF9F5] p-3.5 text-sm leading-relaxed text-[#1C1F23] placeholder:text-[#8A9199] focus:border-[#1A6B68] focus:bg-white focus:outline-none"
        />

        <div className="mt-5 grid gap-4 border-t border-[#EDE9DF] pt-5 sm:grid-cols-3 sm:items-end">
          <div>
            <label htmlFor="budget-inr" className="block text-xs font-medium text-[#586069]">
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
              className="mt-1.5 w-full rounded-md border border-[#C9C1B0] bg-[#FAF9F5] px-3 py-2 text-sm font-medium text-[#1C1F23] tabular-nums focus:border-[#1A6B68] focus:bg-white focus:outline-none"
            />
            <p className="mt-1 text-[11px] text-[#788089] tabular-nums">
              {validBudget ? formatInr(numericBudget) : "Enter valid INR amount"}
            </p>
          </div>

          <div>
            <label htmlFor="package-type" className="block text-xs font-medium text-[#586069]">
              Simulated Package Format
            </label>
            <select
              id="package-type"
              value={packageType}
              onChange={(e) =>
                setPackageType(e.target.value as "integrated" | "dedicated" | "short_mention")
              }
              className="mt-1.5 w-full rounded-md border border-[#C9C1B0] bg-[#FAF9F5] px-3 py-2 text-sm text-[#1C1F23] focus:border-[#1A6B68] focus:bg-white focus:outline-none"
            >
              <option value="integrated">Integrated Mention (1.00x)</option>
              <option value="dedicated">Dedicated Video (1.35x)</option>
              <option value="short_mention">Short Shoutout (0.75x)</option>
            </select>
            <p className="mt-1 text-[11px] text-[#788089]">All fees explicitly simulated</p>
          </div>

          <div className="sm:text-right">
            <button
              type="submit"
              disabled={loading}
              className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-[#1A6B68] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#145452] disabled:cursor-not-allowed disabled:opacity-60 sm:w-auto"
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
        </div>

        {(validationError || error) && (
          <div
            role="alert"
            className="mt-4 flex flex-col justify-between gap-2 rounded-md border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800 sm:flex-row sm:items-center"
          >
            <span>{validationError ?? error}</span>
            {!validationError && canRetry && onRetryConnection && (
              <button
                type="button"
                onClick={onRetryConnection}
                className="shrink-0 self-start rounded border border-red-300 bg-white px-2.5 py-1 text-[11px] font-medium text-red-900 hover:bg-red-100/60 sm:self-auto"
              >
                Retry Connection
              </button>
            )}
          </div>
        )}
      </form>

      <div className="mt-6">
        <p className="mb-2.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-[#586069]">
          Example Campaign Briefs
        </p>
        <div className="grid gap-2.5 sm:grid-cols-2">
          {CAMPAIGN_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => {
                setBrief(preset.brief);
                setBudgetInr(String(preset.budget_inr));
                setValidationError(null);
              }}
              className="flex items-center justify-between rounded-md border border-[#DFD9CC] bg-white px-4 py-2.5 text-left transition-colors hover:border-[#1A6B68]/60 hover:bg-[#FAF9F5]"
            >
              <span className="text-xs font-medium text-[#1C1F23]">{preset.label}</span>
              <span className="text-[11px] text-[#586069] tabular-nums">{preset.tag}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
