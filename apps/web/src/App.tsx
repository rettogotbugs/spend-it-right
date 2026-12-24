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

  const navItems: { id: Screen; label: string; icon: typeof Compass }[] = [
    { id: "home", label: "Campaign Planner", icon: Compass },
    { id: "workspace", label: "Campaign Workspace", icon: Layers },
    { id: "evidence", label: "Model Evidence", icon: BarChart3 },
    { id: "backtest", label: "Portfolio Backtest", icon: History },
  ];

  const selectScreen = (next: Screen) => {
    setScreen(next);
    setMobileNavOpen(false);
  };

  const statusDotClass =
    connectionState === "ONLINE"
      ? health?.dataset_ready && health?.model_ready
        ? "bg-[#1A6B68]"
        : "bg-[#D97706]"
      : connectionState === "WAKING_UP"
        ? "bg-[#D97706] animate-pulse"
        : "bg-red-500";

  const statusLabel =
    connectionState === "ONLINE"
      ? health?.dataset_ready && health?.model_ready
        ? "Online"
        : "Online · Pending"
      : connectionState === "WAKING_UP"
        ? "Waking up"
        : "Connection unavailable";

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div>
        <button
          type="button"
          onClick={() => selectScreen("home")}
          className="mb-6 block w-full border-b border-[#DFD9CC] pb-4 text-left"
        >
          <span className="block text-sm font-bold tracking-[0.16em] text-[#1C1F23]">
            SPEND IT RIGHT
          </span>
          <span className="mt-1 block text-[11px] text-[#586069]">
            Campaign Decision Intelligence
          </span>
        </button>

        <nav aria-label="Primary navigation" className="space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = screen === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => selectScreen(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-xs font-medium transition-colors ${
                  active
                    ? "bg-[#1A6B68] text-white"
                    : "text-[#586069] hover:bg-[#E5E0D4] hover:text-[#1C1F23]"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {plan && (
          <div className="mt-6 rounded-md border border-[#DFD9CC] bg-white p-3 text-xs">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[#1A6B68]">
              Active Campaign
            </p>
            <p className="mt-1 font-medium text-[#1C1F23]">{plan.campaign_id}</p>
            <p className="mt-0.5 text-[#586069] tabular-nums">
              {formatInr(plan.total_allocated_inr)} / {formatInr(plan.budget_inr)}
            </p>
            <p className="text-[11px] text-[#788089]">
              {plan.total_creators_selected} creators selected
            </p>
          </div>
        )}
      </div>

      <div className="border-t border-[#DFD9CC] pt-3 text-[11px] text-[#586069]">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {connectionState === "WAKING_UP" ? (
              <Loader2 className="h-3 w-3 shrink-0 animate-spin text-[#D97706]" />
            ) : (
              <span className={`h-2 w-2 shrink-0 rounded-full ${statusDotClass}`} />
            )}
            <span className="font-medium text-[#1C1F23]" data-testid="backend-status-label">
              {statusLabel}
            </span>
          </div>
          {connectionState === "OFFLINE" && (
            <button
              type="button"
              onClick={() => void loadDiagnostics({ showNoticeImmediately: true })}
              className="text-[11px] font-medium text-[#1A6B68] hover:underline"
            >
              Retry
            </button>
          )}
        </div>
        <p className="mt-1 text-[10px] text-[#788089]">
          Prices simulated in INR · Organic trending cohort
        </p>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#F6F4EE] text-[#1C1F23]">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-[#DFD9CC] bg-[#F1EEE6] lg:block">
        <div className="sticky top-0 h-screen">{sidebarContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/25"
            onClick={() => setMobileNavOpen(false)}
          />
          <aside className="relative z-10 w-64 border-r border-[#DFD9CC] bg-[#F1EEE6]">
            <button
              type="button"
              aria-label="Close navigation"
              onClick={() => setMobileNavOpen(false)}
              className="absolute top-3 right-3 rounded p-1 text-[#586069] hover:bg-[#E5E0D4]"
            >
              <X className="h-4 w-4" />
            </button>
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-[#DFD9CC] bg-[#FAF9F5] px-4 py-3 lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Toggle navigation"
              onClick={() => setMobileNavOpen((prev) => !prev)}
              className="rounded-md border border-[#DFD9CC] bg-white p-1.5 text-[#1C1F23] lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <span className="text-xs font-medium text-[#586069]">
              {navItems.find((i) => i.id === screen)?.label}
            </span>
          </div>

          <div className="flex items-center gap-3 text-xs text-[#586069]">
            {connectionState === "WAKING_UP" && showWakeNotice && (
              <span className="inline-flex items-center gap-1.5 text-[#92400E]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Waking up backend...
              </span>
            )}
            {connectionState === "OFFLINE" && (
              <span className="inline-flex items-center gap-2 text-red-700">
                Connection unavailable
              </span>
            )}
            {health && connectionState === "ONLINE" && (
              <span className="hidden sm:inline">
                v{health.version} · CatBoost P10/P50/P90 CQR
              </span>
            )}
          </div>
        </header>

        <main className="flex-1 px-4 pb-16 lg:px-8">
          {connectionState === "WAKING_UP" && showWakeNotice && (
            <div
              role="status"
              aria-live="polite"
              className="mx-auto mt-6 flex max-w-6xl items-start gap-3 rounded-lg border border-[#D97706]/35 bg-[#FEF9C3]/65 px-4 py-3 text-sm text-[#854D0E]"
            >
              <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin text-[#A16207]" />
              <div>
                <p className="font-medium text-[#1C1F23]">Waking up Spend It Right...</p>
                <p className="mt-0.5 text-xs text-[#586069]">
                  The Render free-tier backend spins down after 15 minutes of inactivity. The first
                  request may take up to a minute or longer (attempt {wakeAttempt}). Your campaign
                  brief and inputs are preserved.
                </p>
              </div>
            </div>
          )}

          {connectionState === "OFFLINE" && (
            <div
              role="alert"
              className="mx-auto mt-6 flex max-w-6xl flex-col justify-between gap-3 rounded-lg border border-red-200 bg-red-50/90 px-4 py-3 text-sm text-red-900 sm:flex-row sm:items-center"
            >
              <div className="flex items-start gap-2.5">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-700" />
                <div>
                  <p className="font-medium">Connection unavailable</p>
                  <p className="mt-0.5 text-xs text-red-800">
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
                className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-red-300 bg-white px-3 py-1.5 text-xs font-medium text-red-900 hover:bg-red-100/60 disabled:opacity-55"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loadingDiagnostics ? "animate-spin" : ""}`} />
                Retry Connection
              </button>
            </div>
          )}

          {screen === "home" && (
            <CampaignHome
              health={health}
              connectionState={connectionState}
              loading={submitting}
              error={planError}
              canRetry={planErrorIsRetryable}
              onRetryConnection={() => void loadDiagnostics({ showNoticeImmediately: true })}
              onSubmitBrief={handleSubmitBrief}
              onNavigateEvidence={() => setScreen("evidence")}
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
  );
}

export default App;
