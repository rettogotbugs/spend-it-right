# GitHub & Cloud Deployment Guide — SPEND IT RIGHT

## 1. Repository & Artifact Policy
Inspecting `.gitignore` confirms strict data/credential hygiene:
- **Git-ignored (never committed)**: `.env`, `.env.local`, `.env.*.local`, `apps/web/.env`, `backend/data/raw/` (409 MB raw Kaggle CSV), `backend/data/internal/` (containing `creator_id_mapping.json` with source channel IDs/titles), `.venv/`, `node_modules/`, `apps/web/dist/`, and `*.tsbuildinfo`.
- **Tracked Runtime Artifacts for Out-of-the-Box Production Deployment (~5.7 MB total)**:
  - `backend/artifacts/`: `model_p10.cbm`, `model_p50.cbm`, `model_p90.cbm`, `model_config.json` (`catboost_strict_prepublication_v2`), `calibration_config.json`, `feature_names.json`, `feature_manifest.json`, `feature_importance.json`, `evaluation.json`, `portfolio_backtest.json`, `backtest_robustness.json`, `training_metadata.json`, `training_date_ranges.json`, `llm_baseline_sample_ids.json`.
  - `backend/data/processed/`: anonymized `post_training_data.csv` (2.6 MB), `creator_catalog.csv` (825 KB), `weekly_topic_data.csv` (340 KB), `data_audit.json`, `processing_config.json` (zero source channel names or `UC...` IDs; `CR-xxx` identifiers only).
- **Important**: `backend/data/raw/` is only required when re-running `python -m ml.data_pipeline` (see [DATA_SOURCES.md](DATA_SOURCES.md)).

## 2. Publishing to GitHub (Safe First-Push Workflow)
1. Confirm no raw data or `.env` files are staged:
   ```bash
   git status --ignored -s
   ```
2. Create an empty GitHub repository (`spend-it-right`) in your account/org, then push without force-pushing:
   ```bash
   git remote add origin https://github.com/<your-org-or-user>/spend-it-right.git
   git branch -M main
   git push -u origin main
   ```

## 3. Security & Environment Variables
- **Server-side secrets only**: `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, and `YOUTUBE_API_KEY` must ONLY be configured in Render backend environment variables. Never put API keys in `apps/web/.env` or `VITE_*` variables.
- **CORS Allowlist**: Set `CORS_ORIGINS` on Render to your exact deployed Vercel frontend origin(s), e.g. `https://spend-it-right.vercel.app`.
- **Fail-Clearly Behavior**: If model artifacts or processed datasets are unavailable on startup, FastAPI logs a startup warning, reports `model_ready: false` / `missing_artifacts` on `GET /api/health`, and returns HTTP `503 MODEL_NOT_READY` on planning routes (never fabricating predictions).

## 4. Backend Deployment (Render via `render.yaml`)
1. Connect your GitHub repository in **Render -> Blueprints** (uses [render.yaml](file:///Users/anshunavbora/Documents/Anshunav%20-%20Code/Spend%20It%20Right/render.yaml) and [backend/Dockerfile](file:///Users/anshunavbora/Documents/Anshunav%20-%20Code/Spend%20It%20Right/backend/Dockerfile)).
2. Set `CORS_ORIGINS` to your Vercel URL (e.g., `https://your-app.vercel.app`).
3. Leave `LLM_PROVIDER=none` unless supplying a server-side provider key.
4. Confirm Render health check passes at `GET /api/health` (`dataset_ready: true`, `model_ready: true`).

## 5. Frontend Deployment (Vercel via `apps/web/vercel.json`)
1. Import the same GitHub repository in **Vercel -> Add New Project**.
2. Set **Root Directory** to `apps/web` (auto-reads `apps/web/vercel.json`: `bun install`, `bun run build`, output `dist`, SPA rewrite).
3. Add Environment Variable:
   - `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`
4. Update `CORS_ORIGINS` on Render to match your exact live Vercel URL, then redeploy if needed.

## 6. Post-Deployment Verification Checklist (Required Before Claiming Live)
Verify all 6 live browser checks against your actual production URLs:
1. `GET https://<render-url>/api/health` -> `dataset_ready: true`, `model_ready: true`.
2. Open `https://<vercel-url>/` -> status `"CatBoost Quantile Models & Historical Cohort Ready"`.
3. Select **Skincare launch** -> generate `₹10,00,000` campaign (`CMP-*`), open `CR-012` Evidence Dossier.
4. Decision Copilot `"Reduce the budget to ₹6 lakh."` -> verify `₹6,00,000` re-optimization diff.
5. **Model Evidence** -> `catboost_strict_prepublication_v2`, `81.44%` test coverage, `Pending Credentials` LLM status.
6. **Portfolio Backtest** -> `6` non-overlapping windows, `Top Historical Reach (Proxy)` label, incomplete-coverage caveats.
