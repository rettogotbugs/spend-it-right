import React from "react";
import { X } from "lucide-react";
import { formatInr, formatViews } from "../formatters";
import type { AgentReport, AllocatedCreator } from "../types";

interface CreatorDetailPanelProps {
  creator: AllocatedCreator | null;
  agentReports: AgentReport[];
  onClose: () => void;
}

export const CreatorDetailPanel: React.FC<CreatorDetailPanelProps> = ({
  creator,
  agentReports,
  onClose,
}) => {
  if (!creator) return null;

  const trendReport = agentReports.find((r) => r.agent_name === "Trend Scout");
  const intelReport = agentReports.find((r) => r.agent_name === "Influencer Intel");
  const auditorReport = agentReports.find((r) => r.agent_name === "Campaign Auditor");

  const trendFinding = trendReport?.findings.find(
    (f) => f.topic === creator.primary_category
  );
  const intelFinding = intelReport?.findings.find(
    (f) => f.creator_id === creator.creator_id
  );
  const auditFinding = auditorReport?.findings.find(
    (f) => f.creator_id === creator.creator_id
  );

  const intelEvidence = Array.isArray(intelFinding?.prediction_evidence)
    ? (intelFinding.prediction_evidence as string[])
    : [];
  const auditNotes = Array.isArray(auditFinding?.audit_notes)
    ? (auditFinding.audit_notes as string[])
    : [];
  const auditFlags = Array.isArray(auditFinding?.flags)
    ? (auditFinding.flags as string[])
    : [];

  return (
    <aside
      aria-label={`Creator details for ${creator.creator_id}`}
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-[#DFD9CC] bg-white shadow-xl"
    >
      <div className="flex items-start justify-between border-b border-[#DFD9CC] bg-[#FAF9F5] px-5 py-4">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#1A6B68]">
            Creator Evidence Dossier
          </p>
          <h3 className="mt-1 text-lg font-semibold text-[#1C1F23]">
            {creator.anonymized_handle} ({creator.creator_id})
          </h3>
          <p className="text-xs text-[#586069]">{creator.primary_category}</p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close creator details"
          className="rounded-md p-1.5 text-[#586069] hover:bg-[#EDE9DF] hover:text-[#1C1F23]"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-5 text-sm">
        <div className="grid grid-cols-2 gap-3 rounded-md border border-[#EDE9DF] bg-[#FAF9F5] p-3.5">
          <div>
            <p className="text-[11px] text-[#586069]">Simulated Fee (INR)</p>
            <p className="mt-0.5 font-semibold text-[#1C1F23] tabular-nums">
              {formatInr(creator.estimated_fee_inr)}
            </p>
            <p className="text-[10px] text-[#788089]">SIMULATED ASSUMPTION</p>
          </div>
          <div>
            <p className="text-[11px] text-[#586069]">Prior Observed Posts</p>
            <p className="mt-0.5 font-semibold text-[#1C1F23] tabular-nums">
              {creator.evidence_count}
            </p>
            <p className="text-[10px] text-[#788089]">Status: {creator.eligibility_status}</p>
          </div>
        </div>

        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-[#586069]">
            Individual Prediction Range (Near-7d Organic Views)
          </h4>
          <div className="mt-2 grid grid-cols-3 gap-2 text-center">
            <div className="rounded border border-[#EDE9DF] p-2">
              <p className="text-[10px] text-[#788089]">Lower (CQR P10)</p>
              <p className="mt-0.5 text-xs font-semibold tabular-nums">
                {formatViews(creator.predicted_views_low)}
              </p>
            </div>
            <div className="rounded border border-[#1A6B68]/40 bg-[#E8F1F0]/50 p-2">
              <p className="text-[10px] text-[#1A6B68]">Median (P50)</p>
              <p className="mt-0.5 text-xs font-semibold text-[#1A6B68] tabular-nums">
                {formatViews(creator.predicted_views_median)}
              </p>
            </div>
            <div className="rounded border border-[#EDE9DF] p-2">
              <p className="text-[10px] text-[#788089]">Upper (CQR P90)</p>
              <p className="mt-0.5 text-xs font-semibold tabular-nums">
                {formatViews(creator.predicted_views_high)}
              </p>
            </div>
          </div>
          <p className="mt-2 text-xs text-[#586069] tabular-nums">
            Historical baseline:{" "}
            {creator.historical_baseline_views !== null
              ? `${formatViews(creator.historical_baseline_views)} views`
              : "Unavailable"}
          </p>
        </div>

        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-[#586069]">
            Reason for Selection &amp; Suitability
          </h4>
          <p className="mt-1.5 text-xs leading-relaxed text-[#1C1F23]">{creator.selection_reason}</p>
          <div className="mt-2.5 grid grid-cols-3 gap-2 text-xs tabular-nums">
            <div className="rounded bg-[#FAF9F5] px-2.5 py-1.5">
              <span className="text-[#788089]">Fit:</span>{" "}
              <strong>{(creator.campaign_fit_score * 100).toFixed(0)}%</strong>
            </div>
            <div className="rounded bg-[#FAF9F5] px-2.5 py-1.5">
              <span className="text-[#788089]">Trend:</span>{" "}
              <strong>{(creator.trend_score * 100).toFixed(0)}%</strong>
            </div>
            <div className="rounded bg-[#FAF9F5] px-2.5 py-1.5">
              <span className="text-[#788089]">Reliability:</span>{" "}
              <strong>{(creator.reliability_score * 100).toFixed(0)}%</strong>
            </div>
          </div>
        </div>

        {trendFinding && (
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-[#586069]">
              Trend Scout Findings ({creator.primary_category})
            </h4>
            <p className="mt-1 text-xs text-[#586069]">
              Momentum: <strong>{String(trendFinding.momentum_direction)}</strong> (
              {Number(trendFinding.historical_growth_pct) >= 0 ? "+" : ""}
              {String(trendFinding.historical_growth_pct)}% recent 4w vs. prior 8w across{" "}
              {String(trendFinding.evidence_count)} observed weeks).
            </p>
          </div>
        )}

        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-[#586069]">
            Influencer Intel &amp; Pricing Calculation
          </h4>
          {intelEvidence.length > 0 && (
            <ul className="mt-1.5 space-y-1 text-xs text-[#1C1F23]">
              {intelEvidence.map((line, i) => (
                <li key={i}>• {line}</li>
              ))}
            </ul>
          )}
          <p className="mt-2 text-xs leading-relaxed text-[#586069]">
            {creator.price_calculation_explanation}
          </p>
        </div>

        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-[#586069]">
            Campaign Auditor Findings
          </h4>
          {auditFlags.length > 0 && (
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {auditFlags.map((flag) => (
                <span
                  key={flag}
                  className="rounded border border-[#DFD9CC] bg-[#FAF9F5] px-2 py-0.5 text-[11px] text-[#586069]"
                >
                  {flag}
                </span>
              ))}
            </div>
          )}
          {auditNotes.length > 0 ? (
            <ul className="mt-1.5 space-y-1 text-xs text-[#586069]">
              {auditNotes.map((note, i) => (
                <li key={i}>• {note}</li>
              ))}
            </ul>
          ) : (
            <p className="mt-1 text-xs text-[#586069]">
              Cleared standard historical audit with ordinary variance.
            </p>
          )}
        </div>

        {creator.limitations.length > 0 && (
          <div className="rounded-md border border-[#EAB308]/40 bg-[#FEF9C3]/50 p-3 text-xs text-[#854D0E]">
            <p className="font-semibold">Evidence Limitations</p>
            <ul className="mt-1 space-y-1">
              {creator.limitations.map((lim, i) => (
                <li key={i}>• {lim}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </aside>
  );
};
