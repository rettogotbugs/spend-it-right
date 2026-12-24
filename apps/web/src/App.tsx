import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  Compass,
  History,
  Layers,
  Loader2,
  Menu,
  RefreshCw,
  ShieldCheck,
  X,
} from "lucide-react";
import {
  createCampaignPlan,
  fetchCreators,
  fetchModelReport,
  isTransientConnectionError,
  reviseCampaignPlan,
  wakeBackendHealth,
} from "./api";
import { CampaignHome } from "./components/CampaignHome";
import { CampaignWorkspace } from "./components/CampaignWorkspace";
import { ModelEvidence } from "./components/ModelEvidence";
import { PortfolioBacktest } from "./components/PortfolioBacktest";
import { formatInr } from "./formatters";
import type {
  BackendConnectionState,
  CampaignPlanRequest,
  CampaignPlanResponse,
  CreatorsResponse,
  HealthResponse,
  ModelReportResponse,
  SessionRevisionEntry,
} from "./types";

type Screen = "home" | "workspace" | "evidence" | "backtest";

export interface AppProps {
  wakeMaxTotalMs?: number;
  wakeProbeTimeoutMs?: number;
  wakeBaseDelayMs?: number;
  wakeMaxAttempts?: number;
  slowNoticeDelayMs?: number;
}

const SCREEN_META: Record<Screen, { label: string; subtitle: string; group: "PLANNING" | "VALIDATION" }> = {
  home: {
    label: "Campaign Planner",
    subtitle: "Translate a natural-language objective into a deterministic INR creator portfolio",
    group: "PLANNING",
  },
  workspace: {
    label: "Campaign Workspace",
    subtitle: "Inspect simulated fee allocations, quantile intervals, agent outputs, and revisions",
    group: "PLANNING",
  },
  evidence: {
    label: "Model Evidence",
    subtitle: "Chronological CatBoost evaluation, CQR calibration, baselines, and causal feature scope",
    group: "VALIDATION",
  },
  backtest: {
    label: "Portfolio Backtest",
    subtitle: "Disjoint historical cutoffs, observation coverage, pricing sensitivity, and strategy comparisons",
    group: "VALIDATION",
  },
};

export function App({
  wakeMaxTotalMs = 90_000,
  wakeProbeTimeoutMs = 35_000,
  wakeBaseDelayMs = 1_500,
  wakeMaxAttempts = 4,
  slowNoticeDelayMs = 1_200,
}: AppProps = {}) {
  const [screen, setScreen] = useState<Screen>("home");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [connectionState, setConnectionState] = useState<BackendConnectionState>("WAKING_UP");
  const [showWakeNotice, setShowWakeNotice] = useState(false);
  const [wakeAttempt, setWakeAttempt] = useState(1);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [plan, setPlan] = useState<CampaignPlanResponse | null>(null);
  const [packageType, setPackageType] = useState<"integrated" | "dedicated" | "short_mention">(
    "integrated"
  );
  const [revisionHistory, setRevisionHistory] = useState<SessionRevisionEntry[]>([]);
  const [report, setReport] = useState<ModelReportResponse | null>(null);
  const [creators, setCreators] = useState<CreatorsResponse | null>(null);

  const [submitting, setSubmitting] = useState(false);
  const [loadingDiagnostics, setLoadingDiagnostics] = useState(false);
  const [planError, setPlanError] = useState<string | null>(null);
  const [planErrorIsRetryable, setPlanErrorIsRetryable] = useState(false);
  const [diagError, setDiagError] = useState<string | null>(null);

  const diagAbortRef = useRef<AbortController | null>(null);

  const loadDiagnostics = useCallback(
    async (opts: { showNoticeImmediately?: boolean } = {}) => {
      diagAbortRef.current?.abort();
      const controller = new AbortController();
      diagAbortRef.current = controller;

      setLoadingDiagnostics(true);
      setConnectionState("WAKING_UP");
      setDiagError(null);
      if (opts.showNoticeImmediately) {
        setShowWakeNotice(true);
      }

      const slowTimer = globalThis.setTimeout(() => {
        if (!controller.signal.aborted) {
          setShowWakeNotice(true);
        }
      }, slowNoticeDelayMs);

      try {
        const h = await wakeBackendHealth({
          maxTotalMs: wakeMaxTotalMs,
          probeTimeoutMs: wakeProbeTimeoutMs,
          baseDelayMs: wakeBaseDelayMs,
          maxAttempts: wakeMaxAttempts,
          signal: controller.signal,
          onAttempt: (attempt) => {
            if (!controller.signal.aborted) {
              setWakeAttempt(attempt);
              if (attempt > 1) {
                setShowWakeNotice(true);
              }
            }
          },
        });

        if (controller.signal.aborted) return;
        globalThis.clearTimeout(slowTimer);
        setHealth(h);
        setConnectionState("ONLINE");
        setShowWakeNotice(false);
        setPlanErrorIsRetryable(false);

        const [r, c] = await Promise.all([
          fetchModelReport({ coldStart: true, signal: controller.signal }),
          fetchCreators(100, { coldStart: true, signal: controller.signal }),
        ]);
        if (controller.signal.aborted) return;
        setReport(r);
        setCreators(c);
      } catch (err) {
        globalThis.clearTimeout(slowTimer);
        if (controller.signal.aborted) return;
        setConnectionState("OFFLINE");
        setShowWakeNotice(false);
        setDiagError(
          err instanceof Error
            ? err.message
            : "Backend did not respond after recovery attempts."
        );
      } finally {
        globalThis.clearTimeout(slowTimer);
        if (!controller.signal.aborted) {
          setLoadingDiagnostics(false);
        }
      }
    },
    [slowNoticeDelayMs, wakeBaseDelayMs, wakeMaxAttempts, wakeMaxTotalMs, wakeProbeTimeoutMs]
  );

  useEffect(() => {
    void loadDiagnostics();
    return () => {
      diagAbortRef.current?.abort();
    };
  }, [loadDiagnostics]);

  const handleSubmitBrief = async (payload: CampaignPlanRequest) => {
    setSubmitting(true);
    setPlanError(null);
    setPlanErrorIsRetryable(false);
    const shouldUseColdStartTimeout = connectionState !== "ONLINE";
    try {
      const result = await createCampaignPlan(payload, {
        coldStart: shouldUseColdStartTimeout,
      });
      setPackageType(payload.package_type ?? "integrated");
      setPlan(result);
      setRevisionHistory([]);
      setConnectionState("ONLINE");
      setShowWakeNotice(false);
      setScreen("workspace");
    } catch (err) {
      if (isTransientConnectionError(err)) {
        setPlanErrorIsRetryable(true);
        setPlanError(
          "The backend took too long or is currently starting up on Render. Your brief and budget are preserved—retry once the service finishes waking."
        );
        void loadDiagnostics({ showNoticeImmediately: true });
      } else {
        setPlanError(err instanceof Error ? err.message : "Failed to generate campaign plan.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleRevisePlan = async (instruction: string): Promise<boolean> => {
    if (!plan) return false;
    setSubmitting(true);
    setPlanError(null);
    setPlanErrorIsRetryable(false);
    const shouldUseColdStartTimeout = connectionState !== "ONLINE";
    try {
      const result = await reviseCampaignPlan(
        {
          original_brief: plan.parsed_brief.raw_brief,
          revision_instruction: instruction,
          current_budget_inr: plan.budget_inr,
          current_excluded_creator_ids: plan.parsed_brief.excluded_creator_ids,
          current_required_creator_ids: plan.parsed_brief.required_creator_ids,
          current_target_categories: plan.parsed_brief.target_categories,
          current_risk_tolerance: plan.parsed_brief.risk_tolerance,
          current_max_creators: plan.parsed_brief.max_creators,
          package_type: packageType,
        },
        { coldStart: shouldUseColdStartTimeout }
      );
      setPlan(result.revised_plan);
      setConnectionState("ONLINE");
      setShowWakeNotice(false);
      setRevisionHistory((prev) => [
        {
          id: `${Date.now()}`,
          timestamp: new Date().toLocaleTimeString(),
          instruction,
          diff: result.diff,
        },
        ...prev,
      ]);
      return true;
    } catch (err) {
      if (isTransientConnectionError(err)) {
        setPlanErrorIsRetryable(true);
        setPlanError(
          "The backend is waking up or temporarily unreachable. Your revision instruction is preserved—retry once connected."
        );
        void loadDiagnostics({ showNoticeImmediately: true });
      } else {
        setPlanError(err instanceof Error ? err.message : "Failed to revise campaign plan.");
      }
      return false;
    } finally {
      setSubmitting(false);
    }
  };

  const navItems: { id: Screen; label: string; icon: typeof Compass; group: "PLANNING" | "VALIDATION" }[] = [
    { id: "home", label: "Campaign Planner", icon: Compass, group: "PLANNING" },
    { id: "workspace", label: "Campaign Workspace", icon: Layers, group: "PLANNING" },
    { id: "evidence", label: "Model Evidence", icon: BarChart3, group: "VALIDATION" },
    { id: "backtest", label: "Portfolio Backtest", icon: History, group: "VALIDATION" },
  ];

  const selectScreen = (next: Screen) => {
    setScreen(next);
    setMobileNavOpen(false);
  };

  const statusDotClass =
    connectionState === "ONLINE"
      ? health?.dataset_ready && health?.model_ready
        ? "bg-[#25866B]"
        : "bg-[#C38B38]"
      : connectionState === "WAKING_UP"
        ? "bg-[#C38B38] animate-pulse"
        : "bg-[#C45C5C]";

  const statusLabel =
    connectionState === "ONLINE"
      ? health?.dataset_ready && health?.model_ready
        ? "Online"
        : "Online · Pending"
      : connectionState === "WAKING_UP"
        ? "Waking up"
        : "Connection unavailable";

  const activeMeta = SCREEN_META[screen];

  const renderNavGroup = (group: "PLANNING" | "VALIDATION") => {
    const items = navItems.filter((item) => item.group === group);
    return (
      <div className="space-y-1">
        <p className="px-3 pb-1 text-[10px] font-semibold tracking-[0.14em] text-[#7A8480]">
          {group}
        </p>
        {items.map((item) => {
          const Icon = item.icon;
          const active = screen === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => selectScreen(item.id)}
              className={`group flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-[13px] font-medium transition-colors ${
                active
                  ? "bg-[#2F3532] text-white"
                  : "text-[#A7B0AC] hover:bg-[#292E2B] hover:text-white"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <Icon
                  className={`h-4 w-4 shrink-0 ${
                    active ? "text-[#E3F0FC]" : "text-[#8A9490] group-hover:text-white"
                  }`}
                />
                <span>{item.label}</span>
              </span>
              {active && <span className="h-1.5 w-1.5 rounded-full bg-[#6CA9DB]" />}
            </button>
          );
        })}
      </div>
    );
  };

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between px-4 py-5 text-white">
      <div>
        {/* Product Monogram & Brand Identity */}
        <button
          type="button"
          onClick={() => selectScreen("home")}
          className="mb-7 flex w-full items-center gap-3 rounded-xl px-1.5 py-1 pr-10 text-left transition-opacity hover:opacity-90"
        >
          <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#F5EFD9] text-[#202321]">
            <svg
              aria-hidden="true"
              viewBox="0 0 24 24"
              className="h-5 w-5"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.1"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M4 17l5-5 4 3 7-8" />
              <path d="M16 7h4v4" />
            </svg>
          </span>
          <span>
            <span className="block text-[13px] font-bold tracking-[0.09em] text-white">
              SPEND IT RIGHT
            </span>
            <span className="mt-0.5 block text-[11px] text-[#98A29E]">
              Decision Intelligence
            </span>
          </span>
        </button>

        <nav aria-label="Primary navigation" className="space-y-5">
          {renderNavGroup("PLANNING")}
          {renderNavGroup("VALIDATION")}
        </nav>

        {plan && (
          <div className="mt-6 rounded-xl border border-white/10 bg-[#282C2A] p-3.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#6CA9DB]">
                Active Plan
              </span>
              <span className="font-mono text-[10px] text-[#9EA7A3]">{plan.campaign_id}</span>
            </div>
            <p className="mt-1.5 text-sm font-semibold text-white tabular-nums">
              {formatInr(plan.total_allocated_inr)}
            </p>
            <p className="text-[11px] text-[#9EA7A3] tabular-nums">
              of {formatInr(plan.budget_inr)} · {plan.total_creators_selected} creators
            </p>
          </div>
        )}
      </div>

      {/* Anchored Status & Profile Footer */}
      <div className="space-y-3 border-t border-white/10 pt-4">
        <div className="rounded-xl bg-[#272B28] px-3 py-2.5 text-xs">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {connectionState === "WAKING_UP" ? (
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#C38B38]" />
              ) : (
                <span className={`h-2 w-2 shrink-0 rounded-full ${statusDotClass}`} />
              )}
              <span className="font-medium text-white" data-testid="backend-status-label">
                {statusLabel}
              </span>
            </div>
            {connectionState === "OFFLINE" && (
              <button
                type="button"
                onClick={() => void loadDiagnostics({ showNoticeImmediately: true })}
                className="text-[11px] font-medium text-[#6CA9DB] hover:underline"
              >
                Retry
              </button>
            )}
          </div>
          <p className="mt-1 text-[10px] text-[#8E9894]">
            INR Simulated Pricing · Causal v2
          </p>
        </div>

        <div className="flex items-center gap-2.5 px-1">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#E3F0FC] text-xs font-semibold text-[#19212B]">
            BM
          </div>
          <div className="min-w-0">
            <p className="truncate text-xs font-medium text-white">Brand Strategist</p>
            <p className="truncate text-[10px] text-[#8E9894]">India Campaign Desk</p>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#F2F6FA] text-[#19212B] lg:p-4">
      <div className="mx-auto flex min-h-screen max-w-[1440px] overflow-hidden bg-[#202321] lg:min-h-[calc(100vh-2rem)] lg:rounded-[22px] lg:shadow-[0_22px_55px_-24px_rgba(25,33,43,0.22)]">
        {/* Desktop Charcoal Sidebar */}
        <aside className="hidden w-64 shrink-0 bg-[#202321] lg:block">
          <div className="sticky top-0 h-[calc(100vh-2rem)]">{sidebarContent}</div>
        </aside>

        {/* Mobile Drawer */}
        {mobileNavOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden">
            <div
              className="fixed inset-0 bg-[#19212B]/40"
              onClick={() => setMobileNavOpen(false)}
            />
            <aside className="relative z-10 w-68 bg-[#202321]">
              <button
                type="button"
                aria-label="Close navigation"
                onClick={() => setMobileNavOpen(false)}
                className="absolute top-4 right-4 z-20 rounded-lg p-1.5 text-[#9EA7A3] hover:bg-[#2F3532] hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
              {sidebarContent}
            </aside>
          </div>
        )}

        {/* Main White Content Canvas */}
        <div className="flex min-w-0 flex-1 flex-col bg-white lg:rounded-[20px]">
          <header className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E7EBF0] px-5 py-4 lg:px-9">
            <div className="flex items-center gap-3">
              <button
                type="button"
                aria-label="Toggle navigation"
                onClick={() => setMobileNavOpen((prev) => !prev)}
                className="rounded-lg border border-[#E7EBF0] bg-white p-2 text-[#19212B] hover:bg-[#F7F9FC] lg:hidden"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div>
                <h2 className="text-lg font-semibold tracking-tight text-[#19212B]">
                  {activeMeta.label}
                </h2>
                <p className="hidden text-xs text-[#788391] sm:block">{activeMeta.subtitle}</p>
              </div>
            </div>

            <div className="flex items-center gap-2.5 text-xs">
              {connectionState === "WAKING_UP" && showWakeNotice && (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F5EFD9] px-3 py-1 font-medium text-[#8C611A]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Waking up backend...
                </span>
              )}
              {connectionState === "OFFLINE" && (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#FBF0F0] px-3 py-1 font-medium text-[#C45C5C]">
                  Connection unavailable
                </span>
              )}
              {health && connectionState === "ONLINE" && (
                <div className="hidden items-center gap-2 rounded-full border border-[#E7EBF0] bg-[#F7F9FC] px-3 py-1.5 text-[#5A6573] md:inline-flex">
                  <ShieldCheck className="h-3.5 w-3.5 text-[#25866B]" />
                  <span>
                    v{health.version} · CatBoost P10/P50/P90 CQR
                  </span>
                </div>
              )}
              {plan && screen !== "workspace" && (
                <button
                  type="button"
                  onClick={() => selectScreen("workspace")}
                  className="rounded-lg bg-[#202321] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#2F3532]"
                >
                  Open {plan.campaign_id}
                </button>
              )}
            </div>
          </header>

          <main className="flex-1 bg-white px-5 pb-14 lg:px-9">
            {connectionState === "WAKING_UP" && showWakeNotice && (
              <div
                role="status"
                aria-live="polite"
                className="mx-auto mt-6 flex max-w-6xl items-start gap-3 rounded-xl border border-[#E8DCBA] bg-[#F5EFD9]/75 px-4 py-3 text-sm text-[#6E4D16]"
              >
                <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin text-[#C38B38]" />
                <div>
                  <p className="font-medium text-[#19212B]">Waking up Spend It Right...</p>
                  <p className="mt-0.5 text-xs text-[#5A6573]">
                    The Render free-tier backend spins down after 15 minutes of inactivity. The
                    first request may take up to a minute or longer (attempt {wakeAttempt}). Your
                    campaign brief and inputs are preserved.
                  </p>
                </div>
              </div>
            )}

            {connectionState === "OFFLINE" && (
              <div
                role="alert"
                className="mx-auto mt-6 flex max-w-6xl flex-col justify-between gap-3 rounded-xl border border-[#F0CDCD] bg-[#FBF0F0] px-4 py-3 text-sm text-[#943B3B] sm:flex-row sm:items-center"
              >
                <div className="flex items-start gap-2.5">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#C45C5C]" />
                  <div>
                    <p className="font-medium text-[#19212B]">Connection unavailable</p>
                    <p className="mt-0.5 text-xs text-[#7D3636]">
                      {diagError ??
                        "The backend remained unreachable after automatic recovery attempts."}{" "}
                      Your brief and inputs remain intact.
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => void loadDiagnostics({ showNoticeImmediately: true })}
                  disabled={loadingDiagnostics}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-[#E2B5B5] bg-white px-3 py-1.5 text-xs font-medium text-[#943B3B] hover:bg-[#FDF7F7] disabled:opacity-55"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${loadingDiagnostics ? "animate-spin" : ""}`} />
                  Retry Connection
                </button>
              </div>
            )}

            {screen === "home" && (
              <CampaignHome
                health={health}
                report={report}
                creators={creators}
                activePlan={plan}
                connectionState={connectionState}
                loading={submitting}
                error={planError}
                canRetry={planErrorIsRetryable}
                onRetryConnection={() => void loadDiagnostics({ showNoticeImmediately: true })}
                onSubmitBrief={handleSubmitBrief}
                onNavigateEvidence={() => setScreen("evidence")}
                onNavigateWorkspace={() => setScreen("workspace")}
              />
            )}
            {screen === "workspace" && (
              <CampaignWorkspace
                plan={plan}
                loading={submitting}
                error={planError}
                canRetry={planErrorIsRetryable}
                onRetryConnection={() => void loadDiagnostics({ showNoticeImmediately: true })}
                revisionHistory={revisionHistory}
                onRevisePlan={handleRevisePlan}
                onNavigateHome={() => setScreen("home")}
              />
            )}
            {screen === "evidence" && (
              <ModelEvidence
                report={report}
                creators={creators}
                loading={loadingDiagnostics}
                error={diagError}
                onRefresh={() => void loadDiagnostics({ showNoticeImmediately: true })}
              />
            )}
            {screen === "backtest" && (
              <PortfolioBacktest
                backtests={report?.portfolio_backtest ?? []}
                loading={loadingDiagnostics}
                onRefresh={() => void loadDiagnostics({ showNoticeImmediately: true })}
              />
            )}
          </main>
        </div>
      </div>
    </div>
  );
}

export default App;
