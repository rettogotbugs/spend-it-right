# System Architecture — SPEND IT RIGHT

![SPEND IT RIGHT System Architecture Diagram](architecture_diagram.svg)

## End-to-End Data, ML, Optimization & Deployment Flow

```mermaid
flowchart LR
    A["Public YouTube India Trending CSV (&lt;= 2024-04-15 UTC · 248,111 rows)"] --> B["Ingestion &amp; Deduplication (ml/data_pipeline.py)"]
    B --> C["Anonymized History Artifact (creator_history_snapshots.csv.gz · 5.3 MB)"]
    B --> D["Chronological Splits (5,630 / 1,206 / 1,207 post_training_data.csv)"]
    C --> E["Shared Pre-Publication Kernel (25 causal features · 0.0 drift)"]
    D --> E
    E --> F["CatBoost Strict v2 (P10 / P50 / P90 + Validation CQR)"]
    F --> G["3 Specialist Agents (Trend Scout · Influencer Intel · Campaign Auditor)"]
    G --> H["Simulated INR CPM Pricing &amp; Bounded Risk Scoring"]
    H --> I["0/1 Ceiling Knapsack + Budget Integrity Guard (optimizer/allocator.py)"]
    I --> J["FastAPI Backend on Render (Docker · 315.9 MB Peak RSS)"]
    J -- "CORS HTTPS · JSON" --> K["React + Vite + Recharts UI on Vercel"]
```

## Architectural Boundaries

1. **Public Data & Privacy Boundary**:
   - Raw Kaggle CSV (`IN_youtube_trending_data.csv`, `409 MB`) and source identity lookup (`backend/data/internal/creator_id_mapping.json`) are excluded by `.gitignore` and `backend/.dockerignore`.
   - Deployed containers ship only anonymized `creator_id` (`CR-001`..`CR-4521`) snapshots in `backend/data/processed/creator_history_snapshots.csv.gz` (`5.3 MB`) and `category_names.json` (`692 B`), keeping container peak RSS at `315.89 MB` (`< 512 MB` Render Free limit).
2. **Train–Serving Parity Boundary**:
   - Both offline feature construction (`build_historical_features`) and live serving/backtesting (`build_as_of_creator_features`) compute the identical 25 strict pre-publication causal features (`compute_creator_features_from_prior_snapshots` logic, vectorized with `0.0` numerical diff across `1,922` active creators and `1,207` test rows).
   - `QuantilePredictor` (`backend/ml/predictor.py`) enforces `enforce_strict_prepublication=True`, explicitly blocking legacy `v1_legacy` artifacts that used target-post metadata.
3. **LLM / Semantic Guardrail Boundary**:
   - `services/brief_parser.py` and `services/narrative.py` never generate view forecasts, engagement rates, simulated INR fees, or allocations. All numbers originate from historical snapshots, trained CatBoost `.cbm` weights, or deterministic optimizer formulas.
4. **Cloud Deployment Topology**:
   - **Frontend**: `https://spend-it-right-six.vercel.app` (Vercel static CDN from `apps/web/dist/`, build-time `VITE_API_BASE_URL=https://spend-it-right-api.onrender.com`, `90s` cold-start health recovery without blind POST retries).
   - **Backend**: `https://spend-it-right-api.onrender.com` (Render Free Docker service from `backend/Dockerfile`, strict CORS allowlist, mtime-keyed `_creators_cache`, `_history_cache`, and `_active_features_cache`).
