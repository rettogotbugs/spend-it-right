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
  const trustClass = typeof auditFinding?.trust_classification === "string"
    ? auditFinding.trust_classification
    : "no_significant_anomaly";
  const suitabilityClass = typeof auditFinding?.suitability_classification === "string"
    ? auditFinding.suitability_classification
    : "potential_fit";
  const anomalySignals = Array.isArray(auditFinding?.anomaly_signals)
    ? (auditFinding.anomaly_signals as Record<string, unknown>[])
    : [];
  const suitabilityEvidence = Array.isArray(auditFinding?.suitability_evidence)
    ? (auditFinding.suitability_evidence as string[])
    : [];
  const missingMetadata = Array.isArray(auditFinding?.missing_metadata)
    ? (auditFinding.missing_metadata as string[])
    : [];

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-[#19212B]/30">
      <aside
        aria-label={`Creator details for ${creator.creator_id}`}
        className="flex h-full w-full max-w-md flex-col border-l border-[#E7EBF0] bg-white shadow-2xl"
      >
        {/* Dark Dossier Header */}
        <div className="flex items-start justify-between bg-[#202321] px-6 py-5 text-white">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-[#6CA9DB]">
              Creator Evidence Dossier
            </p>
            <h3 className="mt-1 text-lg font-semibold">
              {creator.anonymized_handle}{" "}
              <span className="font-mono text-sm text-[#98A29E]">({creator.creator_id})</span>
            </h3>
            <p className="mt-0.5 text-xs text-[#98A29E]">{creator.primary_category}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close creator details"
            className="rounded-lg p-1.5 text-[#98A29E] hover:bg-[#2F3532] hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-6 text-sm">
          {/* Simulated Pricing & Evidence Depth */}
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl border border-[#E8DCBA] bg-[#F5EFD9]/65 p-3.5">
              <p className="text-[11px] text-[#6E4D16]">Simulated Fee (INR)</p>
              <p className="mt-0.5 text-base font-semibold text-[#19212B] tabular-nums">
                {formatInr(creator.estimated_fee_inr)}
              </p>
              <p className="text-[10px] font-medium text-[#8C611A]">SIMULATED ASSUMPTION</p>
            </div>
            <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-3.5">
              <p className="text-[11px] text-[#5A6573]">Prior Observed Posts</p>
              <p className="mt-0.5 text-base font-semibold text-[#19212B] tabular-nums">
                {creator.evidence_count}
              </p>
              <p className="text-[10px] font-medium capitalize text-[#25866B]">
                Status: {creator.eligibility_status}
              </p>
            </div>
          </div>

          {/* Prediction Range */}
          <div>
            <h4 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
              Prediction Interval (Near-7d Organic Views)
            </h4>
            <div className="mt-2.5 grid grid-cols-3 gap-2 text-center">
              <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-2.5">
                <p className="text-[10px] text-[#788391]">Lower (CQR P10)</p>
                <p className="mt-0.5 text-xs font-semibold text-[#19212B] tabular-nums">
                  {formatViews(creator.predicted_views_low)}
                </p>
              </div>
              <div className="rounded-xl border border-[#CBE0F7] bg-[#E3F0FC]/75 p-2.5">
                <p className="text-[10px] font-medium text-[#1C588C]">Median (P50)</p>
                <p className="mt-0.5 text-xs font-semibold text-[#19212B] tabular-nums">
                  {formatViews(creator.predicted_views_median)}
                </p>
              </div>
              <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-2.5">
                <p className="text-[10px] text-[#788391]">Upper (CQR P90)</p>
                <p className="mt-0.5 text-xs font-semibold text-[#19212B] tabular-nums">
                  {formatViews(creator.predicted_views_high)}
                </p>
              </div>
            </div>
            <p className="mt-2 text-xs text-[#5A6573] tabular-nums">
              Historical baseline:{" "}
              <strong className="text-[#19212B]">
                {creator.historical_baseline_views !== null
                  ? `${formatViews(creator.historical_baseline_views)} views`
                  : "Unavailable"}
              </strong>
            </p>
          </div>

          {/* Selection Rationale & Multipliers */}
          <div className="rounded-xl border border-[#E7EBF0] bg-[#F7F9FC] p-4">
            <h4 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
              Selection Rationale &amp; Scores
            </h4>
            <p className="mt-1.5 text-xs leading-relaxed text-[#19212B]">
              {creator.selection_reason}
            </p>
            <div className="mt-3 grid grid-cols-3 gap-2 text-xs tabular-nums">
              <div className="rounded-lg bg-white px-2.5 py-1.5 border border-[#E7EBF0]">
                <span className="text-[#788391]">Fit</span>{" "}
                <strong className="block text-[#19212B]">
                  {(creator.campaign_fit_score * 100).toFixed(0)}%
                </strong>
              </div>
              <div className="rounded-lg bg-white px-2.5 py-1.5 border border-[#E7EBF0]">
                <span className="text-[#788391]">Trend</span>{" "}
                <strong className="block text-[#19212B]">
                  {(creator.trend_score * 100).toFixed(0)}%
                </strong>
              </div>
              <div className="rounded-lg bg-white px-2.5 py-1.5 border border-[#E7EBF0]">
                <span className="text-[#788391]">Reliability</span>{" "}
                <strong className="block text-[#19212B]">
                  {(creator.reliability_score * 100).toFixed(0)}%
                </strong>
              </div>
            </div>
          </div>

          {creator.coordination && (
            <div className="rounded-xl border border-[#DCE6F2] bg-[#FAFBFD] p-4 space-y-2 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
                  Three-Agent Coordination &amp; Arbitration
                </h4>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[10px] font-semibold ${
                    creator.coordination.final_decision_status === "recommended_with_review"
                      ? "bg-[#F5EFD9] text-[#94661F]"
                      : creator.coordination.final_decision_status === "not_eligible"
                        ? "bg-[#FBEAEA] text-[#C45C5C]"
                        : "bg-[#DFEFE4] text-[#25866B]"
                  }`}
                >
                  {creator.coordination.final_decision_status.replace(/_/g, " ")}
                </span>
              </div>
              <p className="text-[11px] text-[#5A6573]">
                <strong className="text-[#19212B]">Trend Scout:</strong>{" "}
                {creator.coordination.trend_assessment}
              </p>
              <p className="text-[11px] text-[#5A6573]">
                <strong className="text-[#19212B]">Influencer Intel:</strong>{" "}
                {creator.coordination.intel_assessment}
              </p>
              <p className="text-[11px] text-[#5A6573]">
                <strong className="text-[#19212B]">Campaign Auditor:</strong>{" "}
                {creator.coordination.auditor_assessment}
              </p>
              {creator.coordination.disagreement_detected &&
                creator.coordination.disagreement_summary && (
                  <div className="rounded-lg border border-[#E8DCBA] bg-[#F5EFD9]/70 p-2.5 text-[11px] text-[#6E4D16]">
                    <strong className="text-[#19212B]">Disagreement Resolved:</strong>{" "}
                    {creator.coordination.disagreement_summary}
                  </div>
                )}
              <p className="text-[11px] text-[#19212B]">
                <strong>Decision rationale:</strong> {creator.coordination.decision_rationale}
              </p>
              <p className="text-[11px] text-[#788391]">
                <strong>What could change it:</strong>{" "}
                {creator.coordination.what_could_change_decision}
              </p>
            </div>
          )}

          {trendFinding && (
            <div>
              <h4 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
                Trend Scout ({creator.primary_category} · YouTube India Trending Category)
              </h4>
              <div className="mt-1.5 space-y-1 text-xs text-[#5A6573]">
                <p>
                  Forecast state:{" "}
                  <strong className="text-[#19212B]">
                    {String(
                      trendFinding.trend_classification ?? trendFinding.momentum_direction ?? "stable"
                    )}
                  </strong>{" "}
                  (
                  {Number(
                    trendFinding.estimated_growth_pct ?? trendFinding.historical_growth_pct ?? 0
                  ) >= 0
                    ? "+"
                    : ""}
                  {String(
                    trendFinding.estimated_growth_pct ?? trendFinding.historical_growth_pct ?? 0
                  )}
                  % trajectory across{" "}
                  {String(
                    trendFinding.historical_observations_used ?? trendFinding.evidence_count ?? 0
                  )}{" "}
                  completed weeks; multiplier{" "}
                  <strong className="text-[#19212B] tabular-nums">
                    {(0.85 + 0.3 * creator.trend_score).toFixed(2)}x
                  </strong>
                  ).
                </p>
                {Number(trendFinding.forecast_median_views ?? 0) > 0 && (
                  <p>
                    Next-{String(trendFinding.forecast_horizon_weeks ?? 4)}w weekly category median
                    forecast:{" "}
                    <strong className="text-[#19212B] tabular-nums">
                      {formatViews(Number(trendFinding.forecast_median_views))}
                    </strong>
                    {Number(trendFinding.forecast_high_views ?? 0) > 0 && (
                      <span>
                        {" "}
                        (uncalibrated residual band {formatViews(Number(trendFinding.forecast_low_views ?? 0))} –{" "}
                        {formatViews(Number(trendFinding.forecast_high_views))})
                      </span>
                    )}
                    .
                  </p>
                )}
                {typeof trendFinding.data_provenance === "string" && (
                  <p className="text-[11px] text-[#788391]">{trendFinding.data_provenance}</p>
                )}
              </div>
            </div>
          )}

          <div>
            <h4 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
              Influencer Intel &amp; Simulated Pricing Basis
            </h4>
            {intelEvidence.length > 0 && (
              <ul className="mt-1.5 space-y-1 text-xs text-[#19212B]">
                {intelEvidence.map((line, i) => (
                  <li key={i}>• {line}</li>
                ))}
              </ul>
            )}
            <p className="mt-2 rounded-lg bg-[#F7F9FC] p-2.5 text-xs leading-relaxed text-[#5A6573]">
              {creator.price_calculation_explanation}
            </p>
          </div>

          <div>
            <h4 className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#788391]">
              Campaign Auditor — Trust &amp; Content Suitability
            </h4>
            <div className="mt-1.5 flex flex-wrap gap-1.5 text-[11px]">
              <span
                className={`rounded-full px-2.5 py-0.5 font-medium ${
                  trustClass === "review_recommended"
                    ? "bg-[#F5EFD9] text-[#94661F]"
                    : trustClass === "explicit_conflict"
                      ? "bg-[#FBEAEA] text-[#C45C5C]"
                      : trustClass === "insufficient_evidence"
                        ? "bg-[#E3F0FC] text-[#2D6296]"
                        : "bg-[#DFEFE4] text-[#25866B]"
                }`}
              >
                Trust: {trustClass.replace(/_/g, " ")}
              </span>
              <span className="rounded-full bg-[#EDF2F7] px-2.5 py-0.5 font-medium text-[#19212B]">
                Suitability: {suitabilityClass.replace(/_/g, " ")}
              </span>
            </div>
            {auditFlags.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {auditFlags.map((flag) => (
                  <span
                    key={flag}
                    className="rounded-md border border-[#E7EBF0] bg-[#F7F9FC] px-2 py-0.5 font-mono text-[10px] text-[#5A6573]"
                  >
                    {flag}
                  </span>
                ))}
              </div>
            )}
            {anomalySignals.length > 0 && (
              <div className="mt-2 space-y-1.5">
                {anomalySignals.map((sig, idx) => (
                  <div
                    key={`${String(sig.signal_name)}-${idx}`}
                    className="rounded-lg border border-[#E8DCBA] bg-[#FAF6EA] p-2 text-[11px] text-[#5A471D]"
                  >
                    <p className="font-semibold text-[#19212B]">
                      {String(sig.signal_name)} · {String(sig.severity)} ({String(sig.impact)})
                    </p>
                    <p>
                      Observed: <span className="tabular-nums">{String(sig.observed_value)}</span> ·
                      Ref: {String(sig.reference_value)} ({String(sig.reference_scope)})
                    </p>
                    <p className="mt-0.5 text-[#5A6573]">{String(sig.explanation)}</p>
                  </div>
                ))}
              </div>
            )}
            {suitabilityEvidence.length > 0 && (
              <ul className="mt-2 space-y-1 text-xs text-[#5A6573]">
                {suitabilityEvidence.map((ev, i) => (
                  <li key={i}>• {ev}</li>
                ))}
              </ul>
            )}
            {auditNotes.length > 0 ? (
              <ul className="mt-2 space-y-1 text-xs text-[#5A6573]">
                {auditNotes.map((note, i) => (
                  <li key={i}>• {note}</li>
                ))}
              </ul>
            ) : (
              <p className="mt-1.5 text-xs text-[#5A6573]">
                No peer-relative or creator-relative statistical anomalies flagged.
              </p>
            )}
            {missingMetadata.length > 0 && (
              <p className="mt-2 text-[11px] text-[#788391]">
                Missing metadata: {missingMetadata.join(" ")}
              </p>
            )}
          </div>

          {creator.limitations.length > 0 && (
            <div className="rounded-xl border border-[#E8DCBA] bg-[#F5EFD9]/65 p-3.5 text-xs text-[#6E4D16]">
              <p className="font-semibold text-[#19212B]">Evidence Limitations</p>
              <ul className="mt-1 space-y-1">
                {creator.limitations.map((lim, i) => (
                  <li key={i}>• {lim}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
};
