import React, { useState } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import { formatInr, formatViews } from "../formatters";
import type { SessionRevisionEntry } from "../types";

interface DecisionCopilotProps {
  loading: boolean;
  error: string | null;
  canRetry?: boolean;
  onRetryConnection?: () => void;
  revisionHistory: SessionRevisionEntry[];
  sampleCreatorIds: string[];
  onRevise: (instruction: string) => Promise<boolean>;
}

export const DecisionCopilot: React.FC<DecisionCopilotProps> = ({
  loading,
  error,
  canRetry = false,
  onRetryConnection,
  revisionHistory,
  sampleCreatorIds,
  onRevise,
}) => {
  const [instruction, setInstruction] = useState("");

  const firstId = sampleCreatorIds[0] ?? "CR-014";
  const secondId = sampleCreatorIds[1] ?? "CR-021";

  const quickSuggestions = [
    "Reduce the budget to ₹6 lakh.",
    `Exclude ${firstId}.`,
    "Prefer educational content.",
    "Be more conservative about uncertainty.",
    `Why did you select ${secondId}?`,
  ];

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (loading || instruction.trim().length < 3) return;
    const text = instruction.trim();
    const ok = await onRevise(text);
    if (ok) {
      setInstruction("");
    }
  };

  return (
    <section className="rounded-lg border border-[#DFD9CC] bg-white p-5">
      <div className="border-b border-[#EDE9DF] pb-3">
        <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
          Decision Copilot
        </p>
        <h2 className="mt-1 text-base font-semibold text-[#1C1F23]">
          Challenge, Revise, or Question This Allocation
        </h2>
        <p className="mt-0.5 text-xs text-[#586069]">
          Every revision triggers a fresh deterministic knapsack optimization on the backend.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="mt-4">
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <input
            type="text"
            aria-label="Revision instruction"
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
            placeholder="e.g. Reduce the budget to ₹6 lakh, exclude CR-014, or ask why a creator was selected"
            className="flex-1 rounded-md border border-[#C9C1B0] bg-[#FAF9F5] px-3.5 py-2 text-sm text-[#1C1F23] placeholder:text-[#8A9199] focus:border-[#1A6B68] focus:bg-white focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading || instruction.trim().length < 3}
            className="inline-flex items-center justify-center gap-2 rounded-md bg-[#1A6B68] px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-[#145452] disabled:cursor-not-allowed disabled:opacity-55"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Recalculating...
              </>
            ) : (
              <>
                <RefreshCw className="h-4 w-4" />
                Apply Revision
              </>
            )}
          </button>
        </div>

        <div className="mt-3 flex flex-wrap gap-1.5">
          {quickSuggestions.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setInstruction(s)}
              className="rounded border border-[#DFD9CC] bg-[#FAF9F5] px-2.5 py-1 text-[11px] text-[#586069] hover:border-[#1A6B68]/50 hover:text-[#1C1F23]"
            >
              {s}
            </button>
          ))}
        </div>

        {error && (
          <div
            role="alert"
            className="mt-3 flex flex-col justify-between gap-2 rounded-md border border-red-200 bg-red-50 px-3.5 py-2 text-xs text-red-800 sm:flex-row sm:items-center"
          >
            <span>{error}</span>
            {canRetry && onRetryConnection && (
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

      {revisionHistory.length > 0 && (
        <div className="mt-5 space-y-3 border-t border-[#EDE9DF] pt-4">
          <p className="text-xs font-semibold uppercase tracking-wider text-[#586069]">
            Session Revision History ({revisionHistory.length})
          </p>
          {revisionHistory.map((entry) => (
            <div
              key={entry.id}
              className="rounded-md border border-[#EDE9DF] bg-[#FAF9F5] p-3.5 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-[#1C1F23]">
                  &ldquo;{entry.instruction}&rdquo;
                </span>
                <span className="text-[11px] text-[#788089]">{entry.timestamp}</span>
              </div>

              <p className="mt-1.5 text-[#586069]">{entry.diff.diff_explanation}</p>

              <div className="mt-2 grid gap-2 sm:grid-cols-4 tabular-nums">
                <div>
                  <span className="text-[#788089]">Budget:</span>{" "}
                  <strong>
                    {formatInr(entry.diff.previous_budget_inr)} →{" "}
                    {formatInr(entry.diff.new_budget_inr)}
                  </strong>
                </div>
                <div>
                  <span className="text-[#788089]">Allocated:</span>{" "}
                  <strong>
                    {formatInr(entry.diff.previous_allocated_inr)} →{" "}
                    {formatInr(entry.diff.new_allocated_inr)}
                  </strong>
                </div>
                <div>
                  <span className="text-[#788089]">Added:</span>{" "}
                  <strong>
                    {entry.diff.added_creators.length > 0
                      ? entry.diff.added_creators.join(", ")
                      : "None"}
                  </strong>
                </div>
                <div>
                  <span className="text-[#788089]">Removed:</span>{" "}
                  <strong>
                    {entry.diff.removed_creators.length > 0
                      ? entry.diff.removed_creators.join(", ")
                      : "None"}
                  </strong>
                </div>
              </div>

              <p className="mt-1.5 text-[#586069] tabular-nums">
                Gross predicted median views change:{" "}
                <strong>
                  {entry.diff.predicted_median_views_delta >= 0 ? "+" : ""}
                  {formatViews(entry.diff.predicted_median_views_delta)}
                </strong>
              </p>

              {entry.diff.question_answer && (
                <div className="mt-2 rounded border border-[#1A6B68]/25 bg-white p-2.5 text-[#1C1F23]">
                  <strong>Explanation:</strong> {entry.diff.question_answer}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
};
