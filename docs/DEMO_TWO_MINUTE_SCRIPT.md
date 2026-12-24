# SPEND IT RIGHT — Two-Minute Live Product Demo Script (120 Seconds)

**Live Production Target**: [https://spend-it-right-six.vercel.app](https://spend-it-right-six.vercel.app) backed by [https://spend-it-right-api.onrender.com](https://spend-it-right-api.onrender.com) (`commit 37e541d`).  
**Format**: One continuous live browser walkthrough with no slide deck and no mock data.

---

## Shot List & Timeline

| Shot | Window | Duration | Screen / Action | Visual Focus |
|---|---|---:|---|---|
| **1** | `0:00 – 0:15` | 15s | Campaign Planner (warmed) | Dark sidebar, `Online` readiness card, `catboost_strict_prepublication_v2` |
| **2** | `0:15 – 0:30` | 15s | Campaign Brief Entry | Click `"Skincare launch"` preset (`₹10,00,000` budget) -> `"Generate Campaign Plan"` |
| **3** | `0:30 – 0:50` | 20s | Campaign Workspace Top | KPI strip (`₹10,00,000` across `30` creators, `7.29 Cr` median views) + Allocation chart |
| **4** | `0:50 – 1:10` | 20s | Creator Dossier & Agents | Open `CR-2669` (`₹48,000` simulated, `9.78L–2.27 Cr` CQR range) -> close -> scroll Agents |
| **5** | `1:10 – 1:25` | 15s | Decision Copilot (`₹6L`) | Submit `"Reduce the budget to ₹6 lakh."` -> show diff (`18` creators, `4.97 Cr` views) |
| **6** | `1:25 – 1:40` | 15s | Decision Copilot (Exclude) | Submit `"Exclude CR-2669."` -> show 3-for-3 deterministic replacement |
| **7** | `1:40 – 1:52` | 12s | Model Evidence | Point to `81.44%` CQR coverage, 12 causal feature bars, `Pending Credentials` LLM card |
| **8** | `1:52 – 2:00` | 8s | Portfolio Backtest & Close | Show 6 disjoint cutoffs (`-48.74%` / `-49.85%`), incomplete-coverage caveat, close |

---

## Spoken Narration Script

### `0:00 – 0:15` | Opening & Business Problem *(Shot 1 — Campaign Planner)*
> "Indian brand managers routinely split ₹10 lakh creator budgets using surface follower counts or spreadsheets—even though creator view counts swing dramatically post to post. **SPEND IT RIGHT** turns an ordinary campaign goal into a calibrated, budget-constrained creator plan."

### `0:15 – 0:30` | Brief Generation *(Shot 2 — Brief Input)*
> "Let's test a real live brief on production: launching an affordable college sunscreen in India with a ₹10 lakh budget and a preference for educational creators. Notice there are no magic multipliers in the UI—when I click Generate, our parser extracts constraints only, never numbers."

### `0:30 – 0:50` | ₹10 Lakh Campaign Allocation *(Shot 3 — Campaign Workspace)*
> "In one pass, three specialist agents score eligible creators using strict pre-publication CatBoost models and a deterministic 0/1 knapsack. For ₹10 lakh, the system allocates across 30 creators for an estimated 7.29 crore near-7-day organic views—explicitly labelling fees as simulated INR assumptions, never guaranteed paid outcomes."

### `0:50 – 1:10` | Creator Detail Inspection *(Shot 4 — Dossier + Rejected Candidates)*
> "Clicking any creator, like CR-2669, opens their analyst dossier: six causal prior posts, an 80% calibrated interval from 9.8 lakh to 2.27 crore views, Trend Scout momentum, Campaign Auditor variance notes, and the exact ₹48,000 simulated pricing formula. We can also expand rejected candidates right below."

### `1:10 – 1:25` | Decision Copilot — Budget Cut to ₹6 Lakh *(Shot 5)*
> "What if the manager disagrees? In Decision Copilot, I'll type: *'Reduce the budget to ₹6 lakh.'* Instead of crudely scaling fees down, the backend re-runs the entire knapsack under the new ₹6 lakh cap, trimming 12 slots down to 18 creators and logging the exact diff."

### `1:25 – 1:40` | Decision Copilot — Creator Exclusion *(Shot 6)*
> "If the manager wants CR-2669 removed, typing *'Exclude CR-2669'* deterministically swaps out three creators and slots in three eligible replacements (`CR-4381`, `CR-2768`, `CR-3209`) while keeping spend right at ₹6 lakh."

### `1:40 – 1:52` | Model Evidence *(Shot 7)*
> "On Model Evidence, judges can audit every assumption: `catboost_strict_prepublication_v2` excludes all target-post metadata, runs 25 strictly causal features with exact train–serving parity, hits 81.44% validation-calibrated CQR coverage, and marks the uncredentialed LLM baseline transparently as Pending."

### `1:52 – 2:00` | Portfolio Backtest & Honest Close *(Shot 8)*
> "And Portfolio Backtest shows 6 non-overlapping historical cutoffs upfront—including where sparse trending-chart observations cause conservative proxy comparisons to lag (`-48.7%`). Evidence over hype—that is SPEND IT RIGHT."

---

## Pre-Recording Verification Checklist
- [ ] Pre-warm `https://spend-it-right-api.onrender.com/api/health` (`Online` badge green in sidebar).
- [ ] Verify desktop viewport `1280x850` or `1440x900` (`100%` zoom) before hitting Record.
- [ ] Do not edit backtest caveats out of Frame 8; disclose exploratory status clearly.
- *(Note: The live app workflow has been browser-verified on commit `37e541d`; actual screen recording/voiceover is performed by the presenting team.)*
