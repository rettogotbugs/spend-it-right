import React, { useState } from "react";
import { Loader2, MessageSquareText, RefreshCw } from "lucide-react";
import { formatInr, formatViews } from "../formatters";
import type { SessionRevisionEntry } from "../types";

interface DecisionCopilotProps {
  loading: boolean;
  error: string | null;
  canRetry?: boolean;
  onRetryConnection?: () => void;
  revisionHistory: SessionRevisionEntry[];
  sampleCreatorIds: string[];
  rejectedCreatorIds?: string[];
  onRevise: (instruction: string) => Promise<boolean>;
}

export const DecisionCopilot: React.FC<DecisionCopilotProps> = ({
  loading,
  error,
  canRetry = false,
  onRetryConnection,
  revisionHistory,
  sampleCreatorIds,
  rejectedCreatorIds = [],
  onRevise,
}) => {
  const [instruction, setInstruction] = useState("");

  const firstId = sampleCreatorIds[0] ?? "CR-014";
  const secondId = sampleCreatorIds[1] ?? "CR-021";
  const firstRejected = rejectedCreatorIds[0] ?? "CR-009";

  const quickSuggestions = [
    "Reduce the budget to ₹6 lakh.",
    `Exclude ${firstId}.`,
    "Prefer educational content.",
    "Be more conservative about uncertainty.",
    `Why did you select ${secondId}?`,
    `Why did you reject ${firstRejected}?`,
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
    <section className="surface-card overflow-hidden">
      <div className="flex flex-col justify-between gap-2 bg-[#202321] px-6 py-4 text-white sm:flex-row sm:items-center">
        <div className="flex items-center gap-3">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#2F3532] text-[#E3F0FC]">
            <MessageSquareText className="h-4 w-4" />
          </span>
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#6CA9DB]">
              Decision Copilot
            </p>
            <h2 className="text-sm font-semibold">
              Challenge, Revise, or Question This Allocation
            </h2>
          </div>
        </div>
        <span className="text-[11px] text-[#98A29E]">
          Triggers deterministic knapsack re-optimization
        </span>
      </div>

      <div className="p-6">
        <form onSubmit={handleSubmit}>
          <div className="flex flex-col gap-2.5 sm:flex-row">
            <input
              type="text"
              aria-label="Revision instruction"
              value={instruction}
              onChange={(e) => setInstruction(e.target.value)}
              placeholder="e.g. Reduce the budget to ₹6 lakh, exclude CR-014, or ask why a creator was selected"
              className="flex-1 rounded-xl border border-[#D8E0EA] bg-[#F7F9FC] px-4 py-2.5 text-sm text-[#19212B] placeholder:text-[#8894A4] focus:border-[#6CA9DB] focus:bg-white focus:outline-none"
            />
            <button
              type="submit"
              disabled={loading || instruction.trim().length < 3}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#202321] px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#2F3532] disabled:cursor-not-allowed disabled:opacity-55"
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
                className="rounded-lg border border-[#E7EBF0] bg-[#F7F9FC] px-2.5 py-1 text-[11px] font-medium text-[#5A6573] transition-colors hover:border-[#6CA9DB] hover:bg-[#E3F0FC]/50 hover:text-[#19212B]"
              >
                {s}
              </button>
            ))}
          </div>

          {error && (
            <div
              role="alert"
              className="mt-3 flex flex-col justify-between gap-2 rounded-xl border border-[#F0CDCD] bg-[#FBF0F0] px-4 py-2.5 text-xs text-[#943B3B] sm:flex-row sm:items-center"
            >
              <span>{error}</span>
              {canRetry && onRetryConnection && (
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
        </form>

        {revisionHistory.length > 0 && (
          <div className="mt-6 space-y-4 border-t border-[#E7EBF0] pt-5">
            <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
              Session Revision Log ({revisionHistory.length})
            </p>
            {revisionHistory.map((entry) => (
              <div key={entry.id} className="space-y-2.5">
                {/* User Instruction Bubble */}
                <div className="flex items-center justify-end gap-2">
                  <span className="text-[10px] text-[#788391]">{entry.timestamp}</span>
                  <div className="rounded-xl rounded-tr-sm bg-[#202321] px-3.5 py-2 text-xs font-medium text-white">
                    &ldquo;{entry.instruction}&rdquo;
                  </div>
                </div>

                {/* Assistant Deterministic Diff Card */}
                <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4 text-xs">
                  <p className="font-medium text-[#19212B]">{entry.diff.diff_explanation}</p>

                  <div className="mt-3 grid gap-2 sm:grid-cols-4 tabular-nums">
                    <div className="rounded-lg bg-white p-2.5 border border-[#E7EBF0]">
                      <span className="block text-[10px] text-[#788391]">Budget Cap</span>
                      <strong className="mt-0.5 block text-[#19212B]">
                        {formatInr(entry.diff.previous_budget_inr)} →{" "}
                        {formatInr(entry.diff.new_budget_inr)}
                      </strong>
                    </div>
                    <div className="rounded-lg bg-white p-2.5 border border-[#E7EBF0]">
                      <span className="block text-[10px] text-[#788391]">Allocated Spend</span>
                      <strong className="mt-0.5 block text-[#19212B]">
                        {formatInr(entry.diff.previous_allocated_inr)} →{" "}
                        {formatInr(entry.diff.new_allocated_inr)}
                      </strong>
                    </div>
                    <div className="rounded-lg bg-white p-2.5 border border-[#E7EBF0]">
                      <span className="block text-[10px] text-[#788391]">Added</span>
                      <strong className="mt-0.5 block text-[#25866B]">
                        {entry.diff.added_creators.length > 0
                          ? entry.diff.added_creators.join(", ")
                          : "None"}
                      </strong>
                    </div>
                    <div className="rounded-lg bg-white p-2.5 border border-[#E7EBF0]">
                      <span className="block text-[10px] text-[#788391]">Removed</span>
                      <strong className="mt-0.5 block text-[#C45C5C]">
                        {entry.diff.removed_creators.length > 0
                          ? entry.diff.removed_creators.join(", ")
                          : "None"}
                      </strong>
                    </div>
                  </div>

                  <p className="mt-2.5 text-[#5A6573] tabular-nums">
                    Gross predicted median views change:{" "}
                    <strong className="text-[#19212B]">
                      {entry.diff.predicted_median_views_delta >= 0 ? "+" : ""}
                      {formatViews(entry.diff.predicted_median_views_delta)}
                    </strong>
                  </p>

                  {entry.diff.question_answer && (
                    <div className="mt-2.5 rounded-xl border border-[#CBE0F7] bg-[#E3F0FC]/65 p-3 text-[#19212B]">
                      <strong>Explanation:</strong> {entry.diff.question_answer}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
};
