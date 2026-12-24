import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  Compass,
  History,
  Layers,
  Menu,
  X,
} from "lucide-react";
import {
  createCampaignPlan,
  fetchCreators,
  fetchHealth,
  fetchModelReport,
  reviseCampaignPlan,
} from "./api";
import { CampaignHome } from "./components/CampaignHome";
import { CampaignWorkspace } from "./components/CampaignWorkspace";
import { ModelEvidence } from "./components/ModelEvidence";
import { PortfolioBacktest } from "./components/PortfolioBacktest";
import { formatInr } from "./formatters";
import type {
  CampaignPlanRequest,
  CampaignPlanResponse,
  CreatorsResponse,
  HealthResponse,
  ModelReportResponse,
  SessionRevisionEntry,
} from "./types";

type Screen = "home" | "workspace" | "evidence" | "backtest";

export function App() {
  const [screen, setScreen] = useState<Screen>("home");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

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
  const [diagError, setDiagError] = useState<string | null>(null);

  const loadDiagnostics = useCallback(async () => {
    setLoadingDiagnostics(true);
    setDiagError(null);
    try {
      const [h, r, c] = await Promise.all([
        fetchHealth(),
        fetchModelReport(),
        fetchCreators(100),
      ]);
      setHealth(h);
      setReport(r);
      setCreators(c);
    } catch (err) {
      setDiagError(err instanceof Error ? err.message : "Unable to connect to backend API.");
    } finally {
      setLoadingDiagnostics(false);
    }
  }, []);

  useEffect(() => {
    void loadDiagnostics();
  }, [loadDiagnostics]);

  const handleSubmitBrief = async (payload: CampaignPlanRequest) => {
    setSubmitting(true);
    setPlanError(null);
    try {
      const result = await createCampaignPlan(payload);
      setPackageType(payload.package_type ?? "integrated");
      setPlan(result);
      setRevisionHistory([]);
      setScreen("workspace");
    } catch (err) {
      setPlanError(err instanceof Error ? err.message : "Failed to generate campaign plan.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleRevisePlan = async (instruction: string) => {
    if (!plan) return;
    setSubmitting(true);
    setPlanError(null);
    try {
      const result = await reviseCampaignPlan({
        original_brief: plan.parsed_brief.raw_brief,
        revision_instruction: instruction,
        current_budget_inr: plan.budget_inr,
        current_excluded_creator_ids: plan.parsed_brief.excluded_creator_ids,
        current_required_creator_ids: plan.parsed_brief.required_creator_ids,
        current_target_categories: plan.parsed_brief.target_categories,
        current_risk_tolerance: plan.parsed_brief.risk_tolerance,
        current_max_creators: plan.parsed_brief.max_creators,
        package_type: packageType,
      });
      setPlan(result.revised_plan);
      setRevisionHistory((prev) => [
        {
          id: `${Date.now()}`,
          timestamp: new Date().toLocaleTimeString(),
          instruction,
          diff: result.diff,
        },
        ...prev,
      ]);
    } catch (err) {
      setPlanError(err instanceof Error ? err.message : "Failed to revise campaign plan.");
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
        <div className="flex items-center gap-2">
          <span
            className={`h-2 w-2 rounded-full ${
              health?.dataset_ready && health?.model_ready
                ? "bg-[#1A6B68]"
                : health
                  ? "bg-[#D97706]"
                  : "bg-red-500"
            }`}
          />
          <span className="font-medium text-[#1C1F23]">
            {health?.dataset_ready && health?.model_ready
              ? "API & Models Ready"
              : health
                ? "API Partial / Pending"
                : "Backend Offline"}
          </span>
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
            {diagError && <span className="text-red-700">{diagError}</span>}
            {health && (
              <span className="hidden sm:inline">
                v{health.version} · CatBoost P10/P50/P90 CQR
              </span>
            )}
          </div>
        </header>

        <main className="flex-1 px-4 pb-16 lg:px-8">
          {screen === "home" && (
            <CampaignHome
              health={health}
              loading={submitting}
              error={planError}
              onSubmitBrief={handleSubmitBrief}
              onNavigateEvidence={() => setScreen("evidence")}
            />
          )}
          {screen === "workspace" && (
            <CampaignWorkspace
              plan={plan}
              loading={submitting}
              error={planError}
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
              onRefresh={() => void loadDiagnostics()}
            />
          )}
          {screen === "backtest" && (
            <PortfolioBacktest
              backtests={report?.portfolio_backtest ?? []}
              loading={loadingDiagnostics}
              onRefresh={() => void loadDiagnostics()}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
