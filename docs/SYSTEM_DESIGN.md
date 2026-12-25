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
- **Trend Scout** (`backend/agents/trend_scout.py`, `backend/ml/trend_forecasting.py`): Evaluates `+1w..+4w` category forecasts strictly from completed pre-cutoff weekly observations (`Log1p EWMA alpha=0.25`; neutral `1.00x` when sparse).
- **Influencer Intel** (`backend/agents/influencer_intel.py`): Runs trained CatBoost quantile models (`P10`, `P50`, `P90` + validation CQR) and historical consistency diagnostics; predictions remain visible even when other agents disagree.
- **Campaign Auditor** (`backend/agents/campaign_auditor.py`, `backend/ml/creator_audit.py`): Evaluates peer-group MAD/view-shift numerical trust warnings (never accusing fraud) and metadata-based brand suitability (`excluded_topics`, `brand_constraints`).
- **Deterministic Three-Agent Coordination** (`backend/services/coordination.py` & `backend/services/orchestrator.py`): Applies strict precedence (`A: Hard Constraints` → `B: Evidence Quality & Audit Risk` → `C: Performance Prediction` → `D: Trend Relevance`), detects cross-agent disagreements explicitly, and attaches `CreatorCoordinationSummary` (`recommended`, `recommended_with_review`, `lower_priority`, `not_eligible`, `insufficient_evidence`, rationale, and reversal conditions) directly to selected and rejected candidates in live plans, Decision Copilot Q&A, and UI dossiers.
- **Train/Serving Parity Contract** (`backend/ml/feature_engineering.py` & `creator_history_snapshots.csv.gz`): Both offline training (`build_historical_features`) and live serving/backtesting (`build_as_of_creator_features`) call `compute_creator_features_from_prior_snapshots` over the anonymized `5.3 MB` (`248,111`-row) snapshot cohort with strict `effective_observed_at <= as_of_ts` filtering, achieving zero train-serving skew without shipping the `409 MB` raw Kaggle CSV.
- **Deterministic Knapsack Allocator** (`backend/optimizer/allocator.py`) & **Orchestrator** (`backend/services/orchestrator.py`): Enforces conservative ceiling-based INR fee discretization plus a post-allocation budget integrity guard, while maintaining an internal complete rejected-candidate index so Decision Copilot explanations cover all rejected creators beyond the top-30 API list.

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
