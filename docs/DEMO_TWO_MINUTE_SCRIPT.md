# SPEND IT RIGHT — Two-Minute Live Product Demo Script (120 Seconds)

**Target Production URLs**: [https://spend-it-right-six.vercel.app](https://spend-it-right-six.vercel.app) backed by [https://spend-it-right-api.onrender.com](https://spend-it-right-api.onrender.com) *(Redeploy latest `main` before recording so Steps 1–6 evaluations & arbitration UI appear live)*.
**Format**: One continuous live browser walkthrough with no slide deck and no mock data.

---

## Shot List & Timeline

| Shot | Window | Duration | Screen / Action | Visual Focus |
|---|---|---:|---|---|
| **1** | `0:00 – 0:15` | 15s | Campaign Planner (warmed) | Dark sidebar, `Online` readiness card, `catboost_strict_prepublication_v2` |
| **2** | `0:15 – 0:30` | 15s | Campaign Brief Entry | Click `"Skincare launch"` preset (`₹10,00,000` budget) -> `"Generate Campaign Plan"` |
| **3** | `0:30 – 0:50` | 20s | Campaign Workspace Top | KPI strip (`₹10,00,000` across `30` creators, `7.27 Cr` median views), Allocation chart, Arbitrator Precedence notes |
| **4** | `0:50 – 1:10` | 20s | Creator Dossier & Agents | Open `CR-2669` (`₹48,000` simulated, `9.78L–2.27 Cr` CQR range, `recommended with review` disagreement card) -> close -> expand Rejected (`CR-012` visible P50) |
| **5** | `1:10 – 1:25` | 15s | Decision Copilot (`₹6L`) | Submit `"Reduce the budget to ₹6 lakh."` -> show diff (`18` creators, `4.98 Cr` views) |
| **6** | `1:25 – 1:40` | 15s | Decision Copilot (Exclude & Why) | Submit `"Exclude CR-2669."` -> show 3-for-3 deterministic replacement (`CR-2658`, `CR-2768`, `CR-1839`) |
| **7** | `1:40 – 1:52` | 12s | Model Evidence | Show Creator Recent Avg vs CatBoost (`1,043/1,207`), `81.44%` CQR, Pending LLM (`1,207`), Trend Scout EWMA (`-24.04%` Naive, `73.6%` uncalibrated band), Auditor (`8.22%` review, no fraud labels) |
| **8** | `1:52 – 2:00` | 8s | Portfolio Backtest & Close | Show 6 disjoint cutoffs (`-58.4%` / `-45.7%`, `Top Historical Reach (Proxy)`), incomplete-coverage caveat, close |

---

## Spoken Narration Script

### `0:00 – 0:15` | Opening & Business Problem *(Shot 1 — Campaign Planner)*
> "Indian brand managers routinely split ₹10 lakh creator budgets using follower counts or spreadsheets—even though creator view counts swing dramatically post to post. **SPEND IT RIGHT** turns an ordinary campaign goal into a calibrated, budget-constrained creator plan."

### `0:15 – 0:30` | Brief Generation *(Shot 2 — Brief Input)*
> "Let's run a live brief: launching an affordable college sunscreen in India with a ₹10 lakh budget prioritizing educational creators. Notice our parser only extracts structured constraints and exclusions—it never invents views, fees, or confidence scores."

### `0:30 – 0:50` | ₹10 Lakh Campaign Allocation *(Shot 3 — Campaign Workspace)*
> "In one deterministic pass, three specialist agents score eligible creators under strict A-to-D precedence and solve an exact 0/1 ceiling knapsack. For ₹10 lakh, the plan selects 30 creators for 7.27 crore estimated near-7-day organic views—labeling every fee as a simulated INR assumption."

### `0:50 – 1:10` | Creator Detail Inspection *(Shot 4 — Dossier + Rejected Candidates)*
> "Opening `CR-2669` shows the full Three-Agent Arbitration dossier: CatBoost predicts 85.8 lakh median views with an 80% calibrated CQR interval (`9.78L–2.27 Cr`), Trend Scout tracks Education's `+4w` EWMA forecast, and Campaign Auditor surfaces a statistical review flag—without accusing fraud—moderating its weight (`Recommended with Review`). Expanding rejected creators like `CR-012` keeps their CatBoost predictions and disagreement rationale transparent."

### `1:10 – 1:25` | Decision Copilot — Budget Cut to ₹6 Lakh *(Shot 5)*
> "When a manager pushes back in Decision Copilot—*'Reduce the budget to ₹6 lakh'*—we re-run the entire knapsack under the ₹6 lakh cap, trimming 12 slots cleanly down to 18 creators (`4.98 Cr` views) while tracking every INR."

### `1:25 – 1:40` | Decision Copilot — Creator Exclusion *(Shot 6)*
> "If the manager excludes `CR-2669`, that hard constraint overrides all model scores, deterministically swapping in `CR-2658`, `CR-2768`, and `CR-1839` while holding spend right at ₹6 lakh."

### `1:40 – 1:52` | Model Evidence *(Shot 7)*
> "Model Evidence shows every honest comparison: `catboost_strict_prepublication_v2` vs. the Creator Recent 5-Post Average (`1,043/1,207` shared posts), `81.44%` CQR calibration, Trend Scout rolling-origin EWMA (`-24.04%` MAE vs. Naive, `73.6%` uncalibrated band), Campaign Auditor's `8.22%` review rate with zero fabricated fraud labels, and the LLM baseline marked Pending Credentials."

### `1:52 – 2:00` | Portfolio Backtest & Honest Close *(Shot 8)*
> "Finally, Portfolio Backtest compares 6 non-overlapping historical windows against `Top Historical Reach (Proxy)` (`-58.4%` at ₹10L), disclosing sparse trending-chart coverage (`10.3%–13.2%`) upfront. Honest evidence over hype—that is SPEND IT RIGHT."

---

## Pre-Recording & Deployment Checklist
- [ ] Push Steps 1–6 changes to GitHub (`main`) and redeploy Render backend + Vercel frontend.
- [ ] Pre-warm `https://spend-it-right-api.onrender.com/api/health` (`Online` badge green in sidebar).
- [ ] Confirm `/api/model/report` serves `trend_evaluation`, `auditor_evaluation`, and `recent_average_comparison`.
- [ ] Set browser viewport to `1280x850` or `1440x900` (`100%` zoom) before recording.
- [ ] Keep all caveats visible in Shots 4, 7, and 8; team records final audio/video directly in browser.
- *(Status: Actual video recording has NOT yet been made; ready once deployment is pushed.)*
