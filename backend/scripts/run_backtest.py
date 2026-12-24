"""Run non-overlapping primary, overlapping monthly sensitivity, and pricing sensitivity backtests.

Run:
    cd backend && uv run python -m scripts.run_backtest
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import settings
from ml.portfolio_backtest import (
    DEFAULT_ROLLING_CUTOFFS_UTC,
    NON_OVERLAPPING_CUTOFFS_UTC,
    run_controlled_backtest_experiments,
    run_reversal_decomposition,
    run_rolling_portfolio_backtest,
)
from optimizer.pricing import load_pricing_config


def run_all_backtests() -> dict[str, Any]:
    base_cfg = load_pricing_config()

    # Primary non-overlapping 6-window chronological comparison
    primary_results = [
        run_rolling_portfolio_backtest(
            budget_inr=1_000_000.0,
            eval_window_days=45,
            cutoff_dates_utc=NON_OVERLAPPING_CUTOFFS_UTC,
            regime_label="non_overlapping_primary",
        ),
        run_rolling_portfolio_backtest(
            budget_inr=600_000.0,
            eval_window_days=45,
            cutoff_dates_utc=NON_OVERLAPPING_CUTOFFS_UTC,
            regime_label="non_overlapping_primary",
        ),
    ]

    # Sensitivity A: Overlapping monthly rolling cutoffs (8 cutoffs)
    monthly_sensitivity = [
        run_rolling_portfolio_backtest(
            budget_inr=1_000_000.0,
            eval_window_days=45,
            cutoff_dates_utc=DEFAULT_ROLLING_CUTOFFS_UTC,
            regime_label="monthly_overlapping_sensitivity",
        ),
        run_rolling_portfolio_backtest(
            budget_inr=600_000.0,
            eval_window_days=45,
            cutoff_dates_utc=DEFAULT_ROLLING_CUTOFFS_UTC,
            regime_label="monthly_overlapping_sensitivity",
        ),
    ]

    # Sensitivity B: Alternative simulated pricing regimes on non-overlapping primary windows
    pricing_regimes = {
        "higher_cpm_uncapped_750k": {
            **base_cfg,
            "pricing_model_version": "sim_cpm_inr_high_cap750k",
            "assumed_cpm_inr": 60.0,
            "max_fee_inr": 750_000.0,
        },
        "midtier_cpm25_cap350k": {
            **base_cfg,
            "pricing_model_version": "sim_cpm_inr_mid_cap350k",
            "base_fee_inr": 15_000.0,
            "assumed_cpm_inr": 25.0,
            "max_fee_inr": 350_000.0,
        },
    }
    pricing_sensitivity: list[dict[str, Any]] = []
    for name, pcfg in pricing_regimes.items():
        for budget in (1_000_000.0, 600_000.0):
            res = run_rolling_portfolio_backtest(
                budget_inr=budget,
                eval_window_days=45,
                cutoff_dates_utc=NON_OVERLAPPING_CUTOFFS_UTC,
                pricing_config_override=pcfg,
                regime_label=f"pricing_sensitivity_{name}",
            )
            pricing_sensitivity.append(
                {
                    "regime": name,
                    "budget_inr": budget,
                    "aggregate_summary": res["aggregate_summary"],
                }
            )

    reversal_decomposition = run_reversal_decomposition(
        budgets_inr=(1_000_000.0, 600_000.0),
        eval_window_days=45,
        cutoff_dates_utc=NON_OVERLAPPING_CUTOFFS_UTC,
    )
    controlled_experiments = run_controlled_backtest_experiments(
        budgets_inr=(1_000_000.0, 600_000.0),
        eval_window_days=45,
        cutoff_dates_utc=NON_OVERLAPPING_CUTOFFS_UTC,
    )

    robustness_report = {
        "primary_non_overlapping": primary_results,
        "monthly_overlapping_sensitivity": monthly_sensitivity,
        "pricing_sensitivity": pricing_sensitivity,
        "reversal_decomposition": reversal_decomposition,
        "controlled_experiments": controlled_experiments,
    }

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    # Primary artifact served by /api/model/report (non-overlapping robust primary results)
    (settings.reports_dir / "portfolio_backtest.json").write_text(
        json.dumps(primary_results, indent=2), encoding="utf-8"
    )
    (settings.reports_dir / "backtest_robustness.json").write_text(
        json.dumps(robustness_report, indent=2), encoding="utf-8"
    )

    docs_dir = Path(__file__).resolve().parent.parent.parent / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "BACKTEST_ROBUSTNESS.md").write_text(
        render_robustness_markdown(robustness_report), encoding="utf-8"
    )
    return robustness_report


def render_robustness_markdown(rep: dict[str, Any]) -> str:
    def _row(label: str, bt: dict[str, Any]) -> str:
        o = bt["aggregate_summary"]["optimized"]
        b = bt["aggregate_summary"]["baseline_proxy"]
        d = bt["aggregate_summary"]["views_per_1000_inr_delta_pct"]
        return (
            f"| {label} | ₹{bt['budget_inr']:,.0f} | {bt['num_cutoffs']} | "
            f"{o['total_observed_posts']}/{o['total_selected_slots']} ({o['portfolio_observation_coverage']*100:.1f}%, uniq_vid={o['unique_observed_videos']}, uniq_cr={o['unique_selected_creators']}) | "
            f"{o['realized_views_per_1000_inr']:,.1f} | "
            f"{b['total_observed_posts']}/{b['total_selected_slots']} ({b['portfolio_observation_coverage']*100:.1f}%, uniq_vid={b['unique_observed_videos']}, uniq_cr={b['unique_selected_creators']}) | "
            f"{b['realized_views_per_1000_inr']:,.1f} | {d:+.2f}% |"
        )

    rows = [
        _row("Non-Overlapping (Primary)", rep["primary_non_overlapping"][0]),
        _row("Non-Overlapping (Primary)", rep["primary_non_overlapping"][1]),
        _row("Monthly Overlapping (Sensitivity)", rep["monthly_overlapping_sensitivity"][0]),
        _row("Monthly Overlapping (Sensitivity)", rep["monthly_overlapping_sensitivity"][1]),
    ]

    ps_rows = []
    for item in rep["pricing_sensitivity"]:
        o = item["aggregate_summary"]["optimized"]
        b = item["aggregate_summary"]["baseline_proxy"]
        d = item["aggregate_summary"]["views_per_1000_inr_delta_pct"]
        ps_rows.append(
            f"| `{item['regime']}` | ₹{item['budget_inr']:,.0f} | "
            f"{o['total_observed_posts']}/{o['total_selected_slots']} ({o['portfolio_observation_coverage']*100:.1f}%) | "
            f"{o['realized_views_per_1000_inr']:,.1f} | {b['realized_views_per_1000_inr']:,.1f} | {d:+.2f}% |"
        )

    decomp_rows = []
    for block in rep.get("reversal_decomposition", []):
        for sname, vals in block["stages"].items():
            decomp_rows.append(
                f"| ₹{block['budget_inr']:,.0f} | `{sname}` | {vals['avg_candidate_pool_size']:.1f} | "
                f"{vals['total_selected_slots']} (₹{vals['avg_fee_inr']:,.0f}) | "
                f"{vals['total_observed_posts']}/{vals['total_selected_slots']} ({vals['observation_coverage']*100:.1f}%) | "
                f"{vals['realized_views_per_1000_inr']:,.1f} |"
            )

    exp_rows = []
    for block in rep.get("controlled_experiments", []):
        for v in block["variants"]:
            exp_rows.append(
                f"| ₹{block['budget_inr']:,.0f} | {v['label']} | "
                f"{v['total_observed_posts']}/{v['total_selected_slots']} ({v['observation_coverage']*100:.1f}%) | "
                f"₹{v['total_simulated_spend_inr']/1e5:.2f}L | {v['predicted_gross_views_per_1000_inr']:,.1f} | "
                f"{v['realized_views_per_1000_inr']:,.1f} | {v['conditional_views_per_1000_inr_observed_only']:,.1f} | "
                f"{v['mean_cutoff_hhi']:.3f} |"
            )

    return f"""# Portfolio Backtest Robustness — SPEND IT RIGHT

## 1. Investigation of Overlap & Independence
1. **Window Overlap in Monthly Cutoffs**: In the 8 monthly cutoffs with 45-day evaluation windows (`DEFAULT_ROLLING_CUTOFFS_UTC`), adjacent windows overlap by 14–17 days. Consequently, the same observed video and creator can appear across consecutive windows (see `repeated_observed_videos` in `backtest_robustness.json`).
2. **Primary Non-Overlapping Design**: The primary comparison (`NON_OVERLAPPING_CUTOFFS_UTC`) partitions the chronological test period into **6 strictly disjoint 45-day windows** (`2023-06-25` → `2024-03-21`), guaranteeing **`repeated_observed_videos == 0`** across windows.
3. **Methodological Parity**: Both strategies use identical pre-cutoff candidate pools (`lookback=180d`, `>= 3` prior posts), identical simulated INR fees, identical `50%` single-creator spend caps, and identical future evaluation windows. Historical subscriber data is unavailable, so the baseline is strictly **`Top Historical Reach (Proxy)`** — never called Most Followed Creators.

## 2. Primary Non-Overlapping vs. Monthly Overlapping Sensitivity
| Regime | Budget | Cutoffs | Optimized Observed (Cov / Unique) | Opt Views/₹1K | Proxy Observed (Cov / Unique) | Proxy Views/₹1K | Delta |
|---|---:|---:|---|---:|---|---:|---:|
{chr(10).join(rows)}

## 3. Sensitivity to Simulated Pricing Parameters (Non-Overlapping)
| Pricing Regime | Budget | Opt Observed (Cov) | Opt Views/₹1K | Proxy Views/₹1K | Delta |
|---|---:|---|---:|---:|---:|
{chr(10).join(ps_rows)}

## 4. Quantitative Train–Serving Reversal Decomposition (6 Disjoint Cutoffs)
| Budget | Stage | Avg Pool | Slots (Avg Fee) | Observed / Sel (Cov) | Realized Views/₹1K |
|---:|---|---:|---:|---:|---:|
{chr(10).join(decomp_rows)}

## 5. Controlled Experimental Variants (Identical Pools, Budgets & Windows)
| Budget | Experimental Variant | Observed / Sel (Cov) | Spend | Pred V/₹1K | Uncond Real V/₹1K | Cond Obs V/₹1K | Mean HHI |
|---:|---|---|---:|---:|---:|---:|---:|
{chr(10).join(exp_rows)}

## 6. Key Caveats
- Unobserved creator slots are explicitly tracked and never dropped or imputed as zero views; however, aggregate `Uncond Real V/₹1K` divides realized views from observed trending posts by total simulated spend across both observed and unobserved slots.
- Trending-list sampling limits 45-day observation coverage (`2.8%` among ephemeral prior-trending creators vs `26.3%` among mega-tier leaders); results are exploratory and do not claim causal campaign lift.
"""


if __name__ == "__main__":
    rep = run_all_backtests()
    for bt in rep["primary_non_overlapping"]:
        print(f"Primary Non-Overlapping INR {bt['budget_inr']:,.0f}:", json.dumps(bt["aggregate_summary"], indent=2))
