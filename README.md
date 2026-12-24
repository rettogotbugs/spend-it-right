# SPEND IT RIGHT

**SPEND IT RIGHT** is an AI-native creator campaign planning and budget optimization platform. It converts a natural-language campaign brief into an evidence-backed, budget-constrained creator spending plan using three specialist agents, CatBoost quantile performance models, and deterministic optimization.

## Architecture Overview

```text
apps/web/                  React + Vite + TypeScript + Tailwind CSS + Recharts
backend/
  main.py                  FastAPI application & API endpoints
  config.py                Pydantic settings
  schemas.py               Validated API and agent schemas
  agents/
    trend_scout.py         Topic/category momentum agent
    influencer_intel.py    ML-backed creator performance & reliability agent
    campaign_auditor.py    Portfolio risk, spread, and constraint auditor
  ml/
    feature_engineering.py Strictly causal pre-publication features & chronological splits
    predictor.py           CatBoost quantile predictor (lower, median, upper)
    calibration.py         Empirical coverage & pinball loss evaluation
  optimizer/
    pricing.py             Simulated creator pricing (explicitly labelled SIMULATED)
    scoring.py             Risk-adjusted efficiency scoring
    allocator.py           Deterministic budget-constrained portfolio allocator
  services/
    brief_parser.py        Brief & manager revision parser (never invents numbers)
    orchestrator.py        End-to-end planning and artifact status coordinator
    narrative.py           Evidence-grounded narrative builder
docs/
  SYSTEM_DESIGN.md         Architecture, policies, and data/ML guarantees
  MODEL_CARD.md            Model specification, baselines, and limitations
```

## Setup & Running Locally

### 1. Environment Variables
Copy `.env.example` to `.env` (optional for Milestone 1; required only if enabling an external LLM provider or YouTube Data API key):
```bash
cp .env.example .env
```

### 2. Backend (Python 3.12 via `uv`)
```bash
cd backend
uv sync --python 3.12 --extra dev
uv run uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Run backend tests:
```bash
cd backend
uv run pytest
```

### 3. Frontend (React + Vite via `bun`)
```bash
cd apps/web
bun install
bun run dev
```

Build and test frontend:
```bash
cd apps/web
bun run build
bun run test
```

## Current Status (Milestone 7 Complete — Competition Submission Hardened)
- **Strict Pre-Publication ML (`catboost_strict_prepublication_v2`)**: Audited all 37 `v1.0.0` features, excluded 19 target-post metadata/timestamp features, enforced runtime blocking of legacy `v1` artifacts in `QuantilePredictor`, and trained P10/P50/P90 CatBoost models on 25 strictly pre-publication causal features (`81.44%` CQR test coverage, `0.00%` test crossing, Spearman `ρ = 0.7713` overall / `0.7875` history subset vs `0.6465` recent-5 baseline).
- **Baselines & Historical Subscriber Research**: Reproducible strict 200-sample LLM baseline (`llm_baseline_v2.0.0_strict_prepub`) preserves honest `pending_credentials` status when no LLM runtime/API key is present; empirical audit of `blast-cu/tubecensus` (`v1.0.2`, `16.44 GiB` dataset) confirmed inadequate Wayback subscriber coverage (`0/12` parsed), retaining the clearly labelled `Top Historical Reach (Proxy)` baseline.
- **Robust Backtesting & API Reliability**: Primary non-overlapping 6-window chronological backtest (`repeated_observed_videos == 0`), monthly overlapping & pricing sensitivity analyses, version-keyed caching on `/api/creators`, global error handler, Dockerfile, and Render/Vercel deployment docs.
- **Competition Submission Deliverables**: [FINAL_TECHNICAL_REPORT.md](docs/FINAL_TECHNICAL_REPORT.md) (5-page technical report), [DEMO_TWO_MINUTE_SCRIPT.md](docs/DEMO_TWO_MINUTE_SCRIPT.md) (120-second demo storyboard), [TUBECENSUS_RESEARCH.md](docs/TUBECENSUS_RESEARCH.md), [FEATURE_AVAILABILITY_AUDIT.md](docs/FEATURE_AVAILABILITY_AUDIT.md), [STRICT_MODEL_EVALUATION.md](docs/STRICT_MODEL_EVALUATION.md), [LLM_BASELINE.md](docs/LLM_BASELINE.md), [BACKTEST_ROBUSTNESS.md](docs/BACKTEST_ROBUSTNESS.md), [DEPLOYMENT.md](docs/DEPLOYMENT.md), [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md), [DATA_SOURCES.md](docs/DATA_SOURCES.md), [DATA_AUDIT.md](docs/DATA_AUDIT.md), [MODEL_CARD.md](docs/MODEL_CARD.md), [EVALUATION.md](docs/EVALUATION.md), [PRICING_ASSUMPTIONS.md](docs/PRICING_ASSUMPTIONS.md), [OPTIMIZATION.md](docs/OPTIMIZATION.md), [PORTFOLIO_BACKTEST.md](docs/PORTFOLIO_BACKTEST.md), [AGENT_LOGIC.md](docs/AGENT_LOGIC.md), [FRONTEND_INTEGRATION.md](docs/FRONTEND_INTEGRATION.md).

## Deployment Readiness
### Backend (FastAPI + CatBoost)
1. Ensure `backend/data/processed/` (`post_training_data.csv`, `creator_catalog.csv`, `weekly_topic_data.csv`) and `backend/artifacts/` (`model_p10.cbm`, `model_p50.cbm`, `model_p90.cbm`, `evaluation.json`, `portfolio_backtest.json`, etc.) are packaged or mounted (`backend/data/raw/` 409MB CSV is only needed for data regeneration, not runtime inference).
2. Configure `CORS_ORIGINS` in `.env` to include your frontend origin(s), and leave `LLM_PROVIDER=none` or set provider keys securely via runtime secrets (never commit `.env`).
3. Start production ASGI server:
   ```bash
   cd backend
   uv run uvicorn main:app --host 0.0.0.0 --port 8000
   ```
4. Verify `GET /api/health` returns `dataset_ready: true` and `model_ready: true`.

### Frontend (Vite + React)
1. Configure `apps/web/.env` from `apps/web/.env.example` (`VITE_API_BASE_URL` pointing to the FastAPI origin, or reverse-proxy `/api` on the same origin).
2. Build static bundle (`apps/web/dist/`):
   ```bash
   cd apps/web
   bun run build
   ```
