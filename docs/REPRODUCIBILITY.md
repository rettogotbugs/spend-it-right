# Reproducibility Guide — SPEND IT RIGHT

## 1. Verified Software Versions
- **Python**: `3.12.16` (managed via `uv` `0.13.8` in `backend/.venv`)
- **Backend Core**: `fastapi==0.168.4`, `pydantic==2.14.4`, `catboost==1.2.10`, `pandas==3.1.2`, `numpy==2.2.6`, `scikit-learn==1.10.0`, `scipy==1.18.1`, `httpx==0.29.0`, `pytest==9.2.0`, `ruff==0.17.8`
- **Frontend**: `bun 1.4.4`, `react 18.3.1`, `vite 6.4.6`, `typescript 5.9.3`, `tailwindcss 4.3.5`, `recharts 2.15.4`, `vitest 2.1.9`
- **Active Strict Model Version**: `catboost_strict_prepublication_v2` (random seed `42`)

## 2. Step-by-Step Reproduction Commands

### Step 1: Install Backend & Frontend Dependencies
```bash
cd backend && uv sync --python 3.12 --extra dev
cd ../apps/web && bun install
```

### Step 2: Obtain the Permitted Public Dataset (No Credentials Required)
```bash
mkdir -p backend/data/raw
curl -fSL "https://www.kaggle.com/api/v1/datasets/download/rsrishav/youtube-trending-video-dataset?fileName=IN_category_id.json" \
  -o backend/data/raw/IN_category_id.json
curl -fSL "https://www.kaggle.com/api/v1/datasets/download/rsrishav/youtube-trending-video-dataset?fileName=IN_youtube_trending_data.csv" \
  -o backend/data/raw/IN_youtube_trending_data.csv
```

### Step 3: Build Processed Data & Strict Point-in-Time Features
```bash
cd backend
uv run python -m ml.data_pipeline
```
Outputs `backend/data/processed/{post_training_data.csv, creator_catalog.csv, weekly_topic_data.csv, data_audit.json, processing_config.json}` and `docs/DATA_AUDIT.md`.

### Step 4: Train Strict Pre-Publication Models & Fit CQR Calibration
```bash
cd backend
uv run python -m scripts.train_model
```
Trains `model_p10.cbm`, `model_p50.cbm`, `model_p90.cbm` (`catboost_strict_prepublication_v2`) strictly on the `5,630` training rows (`<= 2022-10-24`) and calibrates log1p CQR bounds exclusively on the `1,206` validation rows.

### Step 5: Evaluate on Chronological Test Set & Baselines
```bash
cd backend
uv run python -m scripts.evaluate_model
```
Exports `backend/artifacts/evaluation.json`, `docs/EVALUATION.md`, `docs/STRICT_MODEL_EVALUATION.md`, and `docs/LLM_BASELINE.md`.

### Step 6: Run Portfolio Backtests & Robustness Sensitivity
```bash
cd backend
uv run python -m scripts.run_backtest
```
Exports `backend/artifacts/portfolio_backtest.json`, `backend/artifacts/backtest_robustness.json`, and `docs/BACKTEST_ROBUSTNESS.md`.

### Step 7: Run Verification Suites
```bash
cd backend && uv run ruff check . && uv run pytest -v
cd ../apps/web && bun run build && bun run test
```

### Step 8: Start Backend & Frontend Locally
```bash
# Terminal 1
cd backend && uv run uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2
cd apps/web && bun run dev -- --host 127.0.0.1 --port 5173
```
