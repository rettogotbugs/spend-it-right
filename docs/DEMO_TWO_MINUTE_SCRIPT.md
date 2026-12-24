# SPEND IT RIGHT — Two-Minute Live Product Demo Script (120 Seconds)

**Format**: Single continuous screen recording of the live web app (`http://127.0.0.1:5173`) backed by the FastAPI + CatBoost strict `v2` server (`http://127.0.0.1:8000`). No slides; no mockups.

---

## Storyboard & Exact Dialogue

### 0:00 – 0:15 | The Business Problem (Campaign Planner Landing)
- **Visual**: Start on the **Campaign Planner** screen showing the `"CatBoost Quantile Models & Historical Cohort Ready"` health indicator. Hover briefly over the budget field (`₹10,00,000`).
- **Narration (~35 words)**:
  > "Indian brand managers routinely allocate ₹10 lakh across creators using follower counts and gut feel—even though creator views vary wildly post to post. **SPEND IT RIGHT** replaces guesswork with causal ML forecasting and deterministic optimization."

### 0:15 – 0:30 | Enter an Unclear Natural-Language Goal
- **Visual**: Click the **Skincare launch** preset (or type an ambiguous brief: *"We're launching an affordable sunscreen for college students in India. Budget is around ₹10 lakh. Want strong awareness and engagement, maybe educational creators."*).
- **Narration (~35 words)**:
  > "A manager can start with an ordinary, imprecise brief—an affordable college sunscreen launch around ₹10 lakh, prioritizing awareness and educational creators—without needing creator IDs, spreadsheets, or hand-built formulas."

### 0:30 – 0:50 | Generate the Campaign Spending Recommendation
- **Visual**: Click **Generate Campaign Plan**. Transition smoothly to **Campaign Workspace**, highlighting the top KPI strip (`₹10,00,000` budget, `₹9,72,000` allocated across `7` creators, `₹28,000` unallocated, `3.38 Cr` predicted gross median organic views) and the **Simulated Fee** labels.
- **Narration (~45 words)**:
  > "Our brief parser extracts constraints—never numbers—and triggers three agents plus a knapsack optimizer. With a ₹10 lakh cap, it allocates ₹9,72,000 across seven creators, explicitly leaves ₹28,000 unallocated, and clearly labels fees as simulated CPM assumptions and view estimates as organic—never guaranteed."

### 0:50 – 1:10 | Inspect Creator Prediction & Agent Evidence
- **Visual**: Click row **`CR-012`** to open the **Creator Evidence Dossier** side panel (`Education`, Simulated Fee `₹2,83,000`, `8` causal prior posts, `P10 / P50 / P90` calibrated interval `28.6L / 71.7L / 1.54 Cr` vs. `69.4L` baseline, plus top pre-publication drivers `prev_5_mean_views`, `prev_5_std_views`). Briefly close dossier and point to the three Specialist Agent cards (`Trend Scout`, `Influencer Intel`, `Campaign Auditor`).
- **Narration (~45 words)**:
  > "Clicking creator CR-012 opens their evidence dossier: eight prior observed posts, a ₹2,83,000 simulated fee, and a calibrated 80% range from 28.6 lakh to 1.54 crore views driven strictly by pre-publication history—alongside Trend Scout momentum and Campaign Auditor reliability checks."

### 1:10 – 1:30 | Interrogate Decisions in the Decision Copilot
- **Visual**: In **Decision Copilot**, type `"Why did you select CR-012?"` (or `"Exclude CR-012"`), show the instant evidence-backed response citing risk-adjusted ROI and eligibility, then run an interactive query/exclusion so the audience sees constraint enforcement.
- **Narration (~40 words)**:
  > "When the manager challenges a pick—asking why CR-012 was selected, or excluding a creator—the Copilot translates intent into constraints while the deterministic backend explains the decision using calibrated risk-adjusted views per rupee, never fabricated prose."

### 1:30 – 1:45 | Revise Budget from ₹10 Lakh to ₹6 Lakh
- **Visual**: Enter `"Reduce the budget to ₹6 lakh."` in **Decision Copilot** and click **Apply Revision**. Highlight the updated KPI strip (`₹6,00,000` budget, `₹5,97,000` allocated across `6` creators, `₹3,000` unallocated) and the **Session Revision History** diff (`Removed: CR-012, CR-2347, CR-1054`; `Added: CR-3253, CR-2485`).
- **Narration (~35 words)**:
  > "Cutting the budget to ₹6 lakh triggers a full re-optimization—never simple scaling. The system swaps expensive anchors for lower-fee educational fits, allocating ₹5,97,000 across six creators and logging every added and removed ID."

### 1:45 – 2:00 | Show Strict ML Evaluation & Honest Uncertainty
- **Visual**: Click **Model Evidence** (`catboost_strict_prepublication_v2`, `81.44%` CQR test coverage vs `80%` target, `0.00%` crossing rate, `LLM Baseline: Pending Credentials`) and briefly flash **Portfolio Backtest** (`6` non-overlapping windows, exploratory incomplete-coverage caveat, `Top Historical Reach (Proxy)`).
- **Narration (~40 words)**:
  > "Finally, Model Evidence proves integrity: strict pre-publication CatBoost v2 removes all target-post metadata, hits 81.4% calibrated test coverage versus 80% nominal, leaves uncredentialed LLM runs transparently pending, and discloses trending-data limits upfront. That is SPEND IT RIGHT."

---

## Pre-Recording Checklist (Do Before Capturing)
- [ ] Start backend (`cd backend && uv run uvicorn main:app --host 127.0.0.1 --port 8000`) and verify `GET /api/health` shows `model_ready: true` and `dataset_ready: true`.
- [ ] Start frontend (`cd apps/web && bun run dev -- --host 127.0.0.1 --port 5173`) at `1440x900` viewport, `100%` zoom, notifications muted.
- [ ] Pre-warm browser once so `/api/creators` cache is warm (`X-Cache: HIT`, ~1.3 ms), then refresh Campaign Planner clean for `0:00`.
- [ ] Confirm **Skincare launch** preset runs cleanly (`₹10L` -> `₹6L`) and `Model Evidence` renders `catboost_strict_prepublication_v2`.
- [ ] Time a dry run with a stopwatch (`<= 120s`). Note: **Recording is performed manually by the team; do not treat this script as a finished video.**
