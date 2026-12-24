# SPEND IT RIGHT

**Evidence-Backed Creator Campaign Planning & Deterministic Budget Optimization Platform (INR)**

SPEND IT RIGHT turns a natural-language brand campaign brief into an auditable, budget-constrained creator spending plan in Indian Rupees (`INR`). It separates **qualitative reasoning** (parsing campaign intent, budget revisions, and manager challenges) from **quantitative truth** (strictly pre-publication CatBoost quantile forecasting, conformalized intervals, deterministic CPM simulations, and exact `0/1` knapsack allocation).

- **Live Web App (Vercel)**: [https://spend-it-right-six.vercel.app](https://spend-it-right-six.vercel.app)
- **Live API Health (Render)**: [https://spend-it-right-api.onrender.com/api/health](https://spend-it-right-api.onrender.com/api/health)
- **Technical Report (5 Pages)**: [SPEND_IT_RIGHT_Technical_Report.pdf](docs/SPEND_IT_RIGHT_Technical_Report.pdf) · [FINAL_TECHNICAL_REPORT.md](docs/FINAL_TECHNICAL_REPORT.md)

---

## 1. Problem & Solution Overview

Brand managers planning `₹5–₹25 lakh` creator campaigns routinely rely on raw subscriber counts, spreadsheets, or unverified LLM estimates. That breaks down because creator organic views fluctuate by orders of magnitude across posts, picking only top-reach anchors under-diversifies spend, and mid-stream manager revisions ("cut budget to ₹6 lakh", "exclude CR-2669") force manual re-planning.

**SPEND IT RIGHT** resolves this via four guarantees:
1. **LLMs Never Invent Numbers**: All view estimates, engagement baselines, simulated INR fees, prediction intervals, and allocations come strictly from historical observations, trained CatBoost `.cbm` weights, or deterministic math.
2. **Strict Pre-Publication Causality (`catboost_strict_prepublication_v2`)**: Uses `25` causal historical/cadence features available strictly prior to upload—blocking legacy `v1` target-metadata models in production.
3. **Exact Train–Serving Parity**: Both offline training and live API inference run the same strict feature contract over [creator_history_snapshots.csv.gz](backend/data/processed/creator_history_snapshots.csv.gz) (`5.3 MB`, `248,111` anonymized snapshots), achieving `0.0` numerical drift across all `1,207` chronological test rows.
4. **Transparent Evidence & Limitations**: Exposes full CQR intervals (`P10 / P50 / P90`), simulated fee formulas, rejected-creator reasons, pending baseline status, and incomplete trending-cohort caveats directly in the UI.

---

## 2. Production Screenshots

*Captured directly from the live hosted release (`commit 37e541d`) at `https://spend-it-right-six.vercel.app` paired with `https://spend-it-right-api.onrender.com`.*

| Campaign Planner (Desktop) | Campaign Workspace (`₹10L` Plan · Predicted Views) |
|---|---|
| ![Campaign Planner](docs/screenshots/campaign-planner.png) | ![Campaign Workspace](docs/screenshots/campaign-workspace.png) |

| Creator Evidence Dossier (`CR-2669`) | Decision Copilot (`₹6L` & Exclusion Diffs) |
|---|---|
| ![Creator Detail Dossier](docs/screenshots/creator-detail-dossier.png) | ![Decision Copilot](docs/screenshots/decision-copilot.png) |

| Model Evidence (`v2` & CQR) | Exploratory Portfolio Backtest (6 Disjoint Windows) | Mobile Dashboard (`390x844`) |
|---|---|---|
| ![Model Evidence](docs/screenshots/model-evidence.png) | ![Portfolio Backtest](docs/screenshots/portfolio-backtest.png) | ![Mobile Dashboard](docs/screenshots/mobile-dashboard.png) |

---

## 3. System Architecture

![SPEND IT RIGHT System Architecture](docs/architecture_diagram.svg)

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for the interactive Mermaid diagram, API boundaries, and privacy controls.

### Technology Stack
- **Frontend (`apps/web/`)**: React 18, TypeScript, Vite 6, Tailwind CSS 4, Recharts 2, Lucide Icons, Vitest + Testing Library.
- **Backend (`backend/`)**: Python 3.12 (`uv`), FastAPI, Pydantic v2, CatBoost `1.2.10`, pandas, NumPy, scikit-learn, Ruff, pytest.
- **Cloud Hosting**: Vercel static CDN (`VITE_API_BASE_URL`) + Render Docker Free web service (`backend/Dockerfile` + `backend/.dockerignore`, measured `315.89 MB` Peak RSS `< 512 MB` RAM limit).

---

## 4. Data, ML Pipeline & Optimization Methodology

### Data Sources & Cohort Processing
- **Source**: Public Kaggle *YouTube Trending Video Dataset — India* (`IN_youtube_trending_data.csv` & `IN_category_id.json`, Kaggle marker `CC0: Public Domain`; underlying metadata subject to YouTube Data API Terms and creator rights). Zero YouTube scraping is performed.
- **Cohort Boundary & Anonymization**: Uses records `<= 2024-04-15 UTC` (`248,111` clean snapshots, `78,847` unique videos, `4,521` channels anonymized to `CR-001`..`CR-4521`). Excludes `3,967` rows from December 2026 onward due to Kaggle's documented collection gap and chart/Shorts definition changes. Raw CSVs (`409 MB`) and identity mappings (`backend/data/internal/`) remain git- and Docker-ignored.
- **Target (`near-seven-day observed views`)**: Real observed trending snapshot closest to day 7 within `[5.0, 9.0]` days post-publication (`8,043` eligible videos across `1,931` creators; median age `5.77` days). Missing 7-day snapshots are never interpolated.

### Chronological Evaluation (`catboost_strict_prepublication_v2`)
- **Splits**: Train `5,630` (`2020-08-03`–`2022-10-24`) · Validation `1,206` (`2022-10-24`–`2023-06-24`, CQR calibration only) · Held-out Test `1,207` (`2023-06-24`–`2024-04-09`).
- **Strictly Causal 25 Features**: Prior trending view medians/means/std/CV, historical like/comment-to-view ratios, historical category modal shares, upload cadence (`30d` / `90d` posts, mean interval, mean/std UTC posting hour), and days since prior post—with `NaN` preserved for cold-start (`0` posts) and single-post (`1` post) history, plus `23:59:59 UTC` midnight clamping on `trending_date`.
- **Test Metrics (`N=1,207`)**: `MAE = 4,796,962` · `Median AE = 1,523,895` · `RMSLE = 0.7690` · `R² (log1p) = 0.5590` · `Spearman ρ = 0.7713` (`0.7875` vs `0.6465` Recent-5 baseline on `N=1,156` history subset).
- **Conformalized Quantile Calibration**: Validation `q_hat_log = 0.2303` improves central 80% test coverage from `65.29%` (raw) to **`81.44%`** with `0.00%` quantile crossing.

### Three Specialist Agents & Deterministic Optimization
1. **Trend Scout** (`backend/agents/trend_scout.py`): Evaluates category view/volume momentum strictly `<= as_of_ts` from `weekly_topic_data.csv` -> bounded `trend_multiplier` `[0.85, 1.15]`.
2. **Influencer Intel** (`backend/agents/influencer_intel.py`): Rejects `<1` prior post cold starts, runs frozen CatBoost `P10 / P50 / P90` CQR models, and explains prediction drivers/spread.
3. **Campaign Auditor** (`backend/agents/campaign_auditor.py`): Separates hard category/manager exclusions, statistical engagement outliers (`review_required`, never claiming fraud), `<2` post thin history (`insufficient_evidence`), and ordinary variance -> bounded fit & reliability multipliers.
4. **Simulated Pricing & `0/1` Ceiling Knapsack** (`optimizer/pricing.py`, `optimizer/scoring.py`, `optimizer/allocator.py`): Computes deterministic demo INR fees (`₹25,000` base + `₹35` CPM on blended views, `[₹30,000, ₹4,50,000]`, `is_simulated=true`), scores risk-adjusted value per rupee, and solves discrete ceiling knapsack optimization (`₹1,000` units + post-allocation integrity guard) so spend never exceeds `budget_inr`.

---

## 5. Repository Structure

```text
apps/web/                     React + TypeScript + Tailwind + Recharts UI
  src/App.tsx                 Shell navigation, 90s Render cold-start recovery
  src/api.ts                  Typed API client (no blind POST retries)
  src/components/             CampaignHome, CampaignWorkspace, BudgetAllocationChart,
                              CreatorDetailPanel, DecisionCopilot, ModelEvidence, PortfolioBacktest
backend/
  main.py                     FastAPI endpoints, lifespan check, sanitized error handler
  agents/                     TrendScout, InfluencerIntel, CampaignAuditor
  ml/                         data_pipeline, feature_engineering, predictor, calibration,
                              llm_baseline, portfolio_backtest
  optimizer/                  pricing (INR CPM), scoring, allocator (ceiling knapsack)
  services/                   brief_parser, orchestrator (caching + full rejected lookup), narrative
  artifacts/                  Frozen CatBoost v2 .cbm models, evaluation.json, backtest JSONs
  data/processed/             creator_history_snapshots.csv.gz (5.3 MB), catalog, splits, weekly topics
  scripts/                    train_model.py, evaluate_model.py, run_backtest.py
docs/                         Technical dossier, Q&A, architecture SVG, 5-page PDF, screenshots
```

---

## 6. Local Setup, Testing & API Overview

### Setup
```bash
# 1. Environment variables (optional; LLM_PROVIDER=none works offline/deterministically)
cp .env.example .env
cp apps/web/.env.example apps/web/.env

# 2. Backend (Python 3.12 via uv)
cd backend
uv sync --python 3.12 --extra dev
uv run uvicorn main:app --reload --host 127.0.0.1 --port 8000

# 3. Frontend (React + Vite via bun)
cd apps/web
bun install
bun run dev
```

*Note on environment variables*: Never put secret keys in `apps/web/.env` (`VITE_*` variables are compiled into client JavaScript). Only `VITE_API_BASE_URL` (and optional `VITE_API_COLD_START_TIMEOUT_MS`) belong in frontend config.

### API Surface
- `GET /api/health` — Dataset and strict `v2` model readiness.
- `GET /api/model/report` — Chronological metrics, baselines, CQR calibration, segments, and primary backtests.
- `GET /api/creators?limit=100` — Anonymized creator catalog with simulated INR fees and `P10/P50/P90` intervals (`X-Cache: MISS/HIT`).
- `POST /api/campaign/plan` — Natural-language INR brief -> multi-agent scoring + deterministic knapsack plan.
- `POST /api/campaign/revise` — Budget cuts, creator exclusions, risk/category shifts, and why-selected/rejected Q&A.
- `POST /api/campaign/backtest` — Rolling chronological portfolio comparison.

### Verification Commands
```bash
# Backend lint & 48 unit/integration/parity/packaging tests
cd backend && uv run ruff check . && uv run pytest -v

# Frontend TypeScript/Vite build & 9 Vitest suites
cd apps/web && bun run build && bun run test

# Reproducible ML training, evaluation & backtests (uses frozen artifacts if skipped)
cd backend
uv run python -m ml.data_pipeline
uv run python -m scripts.train_model
uv run python -m scripts.evaluate_model
uv run python -m scripts.run_backtest
```

---

## 7. Explicit Limitations
- **Organic Trending Views != Sponsored Conversions**: Forecasts estimate near-7-day organic trending-cohort views (`5–9d`), not deduplicated unique audience reach or paid conversion lift.
- **Trending-Cohort Selection Bias & Exploratory Backtest**: Non-trending uploads are omitted from `IN_youtube_trending_data.csv`, leaving `9.2%–13.1%` 45-day observation coverage on the production portfolio (`-48.74%` at `₹10L` and `-49.85%` at `₹6L` vs. `Top Historical Reach (Proxy)`, reversing from earlier inflated slices once ephemeral-trending creators were restored cleanly). Pricing sensitivity spans `-43.86%` to `+189.76%`; backtests are strictly exploratory.
- **Simulated INR Pricing**: Fees are deterministic demo assumptions (`sim_cpm_inr_v1.0.0`), not real Indian creator quotations.
- **Pending Baselines**: `llm_baseline_v2.0.0_strict_prepub` remains `pending_credentials` without an external API key/runtime; historical subscriber counts are unavailable (`0/12` via Wayback `tubecensus`), retaining `Top Historical Reach (Proxy)`.

---

## 8. Technical Documentation Index
- **Architecture & Evaluation**: [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [TECHNICAL_EVALUATION_DOSSIER.md](docs/TECHNICAL_EVALUATION_DOSSIER.md) · [FINAL_TECHNICAL_REPORT.md](docs/FINAL_TECHNICAL_REPORT.md) · [SPEND_IT_RIGHT_Technical_Report.pdf](docs/SPEND_IT_RIGHT_Technical_Report.pdf)
- **Competition Readiness**: [DEMO_TWO_MINUTE_SCRIPT.md](docs/DEMO_TWO_MINUTE_SCRIPT.md) · [COMPETITION_QA.md](docs/COMPETITION_QA.md)
- **Data, Audits & Model Governance**: [DATA_SOURCES.md](docs/DATA_SOURCES.md) · [DATA_AUDIT.md](docs/DATA_AUDIT.md) · [FEATURE_AVAILABILITY_AUDIT.md](docs/FEATURE_AVAILABILITY_AUDIT.md) · [MODEL_CARD.md](docs/MODEL_CARD.md) · [EVALUATION.md](docs/EVALUATION.md) · [STRICT_MODEL_EVALUATION.md](docs/STRICT_MODEL_EVALUATION.md)
- **Optimization, Backtest & Deployment**: [BACKTEST_AUDIT_AND_REVERSAL.md](docs/BACKTEST_AUDIT_AND_REVERSAL.md) · [BACKTEST_ROBUSTNESS.md](docs/BACKTEST_ROBUSTNESS.md) · [PORTFOLIO_BACKTEST.md](docs/PORTFOLIO_BACKTEST.md) · [pricing_config.json](backend/optimizer/pricing_config.json) · [allocator.py](backend/optimizer/allocator.py) · [AGENT_LOGIC.md](docs/AGENT_LOGIC.md) · [DEPLOYMENT.md](docs/DEPLOYMENT.md) · [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) · [TUBECENSUS_RESEARCH.md](docs/TUBECENSUS_RESEARCH.md) · [LLM_BASELINE.md](docs/LLM_BASELINE.md) · [api.ts](apps/web/src/api.ts)
