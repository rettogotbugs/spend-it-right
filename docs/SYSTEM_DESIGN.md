# System Design — SPEND IT RIGHT

## 1. Core Design Principles
1. **Separation of Qualitative Reasoning and Quantitative Truth**:
   - LLMs are restricted to brief understanding, structured extraction, manager revision parsing, and explaining model-generated decisions.
   - All views, engagement metrics, creator prices, prediction intervals, and budget allocations come exclusively from observed data, trained CatBoost quantile models, deterministic optimization, or explicitly labelled simulated assumptions.
2. **No Leakage / Chronological Integrity**:
   - Features for a post published at timestamp $t$ may only reference creator and category observations strictly before $t$.
   - Training, validation, and testing use strict chronological splits without random shuffling across time.
3. **Graceful Degradation & Honesty**:
   - Missing model artifacts or datasets never fall back to fabricated predictions or placeholder metrics.
   - Gross predicted 7-day post views are never represented as deduplicated unique reach.
   - Simulated creator pricing is always labelled `SIMULATED`.

## 2. Specialist Agents
- **Trend Scout** (`backend/agents/trend_scout.py`): Evaluates topic and category momentum strictly from pre-cutoff historical posts.
- **Influencer Intel** (`backend/agents/influencer_intel.py`): Runs the trained CatBoost quantile models (`q15`, `q50`, `q85`) and historical consistency diagnostics.
- **Campaign Auditor** (`backend/agents/campaign_auditor.py`): Audits portfolio concentration, prediction interval spread, suspicious engagement ratios (explicitly without claiming manipulation), and budget constraints.

Each agent outputs structured JSON (`AgentReport`) containing `summary`, `findings`, `evidence`, `confidence`, and `limitations`.

## 3. API Surface
- `GET /api/health` — Readiness check for API, dataset, and CatBoost model artifacts.
- `POST /api/campaign/plan` — Parses natural-language INR brief, runs all three specialist agents and deterministic knapsack allocator.
- `POST /api/campaign/revise` — Parses manager disagreement/revisions (INR budgets, exclusions, category/risk shifts, why-selected/rejected queries), runs fresh optimization, and returns before-and-after diff.
- `GET /api/model/report` — Returns chronological evaluation metrics, CQR calibration coverage, baseline comparisons, and rolling portfolio backtest results.
- `GET /api/creators` — Returns anonymized creator catalog with simulated INR fees and calibrated CatBoost prediction intervals.
- `POST /api/campaign/backtest` — Executes leakage-free rolling chronological portfolio backtest under specified INR budget and evaluation window.

## 4. Milestone Status
- **Milestones 1–6 Complete**: Strict pre-publication feature pipeline (`catboost_strict_prepublication_v2`), CQR calibration, INR pricing/knapsack optimizer, non-overlapping & sensitivity portfolio backtests, version-keyed API caching, 4-screen editorial React UI, and Docker/Render/Vercel deployment guides.
