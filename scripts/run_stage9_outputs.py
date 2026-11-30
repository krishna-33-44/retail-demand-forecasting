"""Run Stage 9: frontend-facing outputs and scope check.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage9_outputs.py

Writes JSON the frontend will read. Only monthly totals and metadata are written.
Pair-level quantities and prices are NOT written here, because their accuracy is
below the agreed publication criterion (see Stage 8c and 8d).

Reads:  data\\outputs\\stage8c\\production_totals.csv
        data\\outputs\\stage8c\\backtest_pooled.csv
        data\\processed\\monthly_panel_demand.csv
Writes: data\\outputs\\stage9\\frontend\\forecast_totals.json
        data\\outputs\\stage9\\frontend\\forecast_metadata.json
        data\\outputs\\stage9\\stage9_report.txt
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.forecasting import direct as dr  # noqa: E402

TOTALS_PATH = PROJECT_ROOT / "data" / "outputs" / "stage8c" / "production_totals.csv"
POOLED_PATH = PROJECT_ROOT / "data" / "outputs" / "stage8c" / "backtest_pooled.csv"
PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_panel_demand.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage9"
FRONTEND_DIR = OUTPUT_DIR / "frontend"
PLANNING_MODEL = "lightgbm_tweedie_uncapped"
TEXT_COLUMNS = {"stock_code": str, "country": str, "invoice_month": str, "observation_status": str}


def historical_bias_range(pooled: pd.DataFrame) -> tuple[float, float]:
    """Smallest and largest pooled bias of the planning model across horizons, as fractions."""
    biases = pooled.loc[pooled["model"] == PLANNING_MODEL, "pooled_bias_percent"] / 100.0
    return float(biases.min()), float(biases.max())


def forecast_entries(totals: pd.DataFrame, low_bias: float, high_bias: float) -> list[dict]:
    """Planning totals with the range of actual outcomes consistent with the historical bias.

    The bias is defined as (forecast - actual) / actual, so actual = forecast / (1 + bias).
    The range is therefore [forecast / (1 + high_bias), forecast / (1 + low_bias)].
    """
    entries = []
    for row in totals.itertuples(index=False):
        forecast = float(row.uncapped_tweedie_total)
        entries.append({
            "month": row.forecast_month,
            "planning_units": round(forecast),
            "plausible_actual_range_units": [
                round(forecast / (1 + high_bias)),
                round(forecast / (1 + low_bias)),
            ],
        })
    return entries


def history_entries(panel: pd.DataFrame) -> list[dict]:
    """Total demand per complete month across all pairs, for context."""
    monthly = panel.groupby("invoice_month", as_index=False)["quantity_sold"].sum()
    return [
        {"month": row.invoice_month, "units_all_pairs": int(row.quantity_sold)}
        for row in monthly.itertuples(index=False)
    ]


def active_scope_coverage(panel: pd.DataFrame, month_index: list[str]) -> dict:
    """Share of the last complete month's demand from pairs active before it.

    Active before the month means a sale in one of the three months before it.
    This is the same rule the forecast uses, applied one month earlier, so it
    shows how much of demand the planning total covers.
    """
    position = {month: index for index, month in enumerate(month_index)}
    last_month = month_index[-1]
    previous_idx = len(month_index) - 2

    sold = panel.loc[(panel["observation_status"] == "sold") & (panel["invoice_month"].map(position) <= previous_idx)]
    last_sale = sold.assign(idx=sold["invoice_month"].map(position)).groupby(["stock_code", "country"])["idx"].max()
    active_before = last_sale.loc[(previous_idx - last_sale) < dr.ACTIVE_LOOKBACK_MONTHS].index

    final = panel.loc[panel["invoice_month"] == last_month]
    keys = pd.MultiIndex.from_frame(final[["stock_code", "country"]])
    in_active = keys.isin(active_before)
    total_units = int(final["quantity_sold"].sum())
    active_units = int(final.loc[in_active, "quantity_sold"].sum())
    return {
        "reference_month": last_month,
        "total_units_all_pairs": total_units,
        "units_from_pairs_active_before": active_units,
        "active_share_percent": round(100 * active_units / total_units, 2) if total_units else None,
    }


def run_stage9() -> int:
    """Write frontend JSON and the Stage 9 report."""
    for path in (TOTALS_PATH, POOLED_PATH, PANEL_PATH):
        if not path.is_file():
            print(f"ERROR: required file not found: {path}")
            return 1

    FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
    totals = pd.read_csv(TOTALS_PATH, encoding="utf-8-sig")
    pooled = pd.read_csv(POOLED_PATH, encoding="utf-8-sig")
    panel = pd.read_csv(PANEL_PATH, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)
    month_index = sorted(panel["invoice_month"].unique())

    low_bias, high_bias = historical_bias_range(pooled)
    coverage = active_scope_coverage(panel, month_index)
    generated = datetime.now().isoformat(timespec="seconds")

    forecast_payload = {
        "generated": generated,
        "scope": (
            "Planning totals cover demand from product-country pairs that sold in the three "
            "complete months before the cutoff. They do not include the rest of the business."
        ),
        "cutoff_month": month_index[-1],
        "forecasts": forecast_entries(totals, low_bias, high_bias),
        "history_all_pairs": history_entries(panel),
        "scope_coverage": coverage,
    }
    metadata_payload = {
        "generated": generated,
        "planning_model": PLANNING_MODEL,
        "method": "Direct forecast, one model per horizon. Uncapped Tweedie (power 1.5) on quantity.",
        "horizons_months_ahead": dr.HORIZONS,
        "historical_bias_range_percent": [round(100 * low_bias, 2), round(100 * high_bias, 2)],
        "bias_definition": "(forecast - actual) / actual, pooled across three backtest folds",
        "accuracy_note": (
            "Totals have been unbiased within a few percent in backtesting. Pair-level accuracy is "
            "lower than the capped model and is not published."
        ),
        "not_published": ["pair-level quantities", "pair-level prices"],
        "limitations": [
            "Backtest covers three folds only; the bias range is not a confidence interval for the future.",
            "Forecasts assume the historical pattern continues. The data ends in December 2011.",
            "Seasonal estimates rest on two years of data.",
        ],
    }

    (FRONTEND_DIR / "forecast_totals.json").write_text(
        json.dumps(forecast_payload, indent=2), encoding="utf-8"
    )
    (FRONTEND_DIR / "forecast_metadata.json").write_text(
        json.dumps(metadata_payload, indent=2), encoding="utf-8"
    )

    coverage_line = (
        f"{coverage['active_share_percent']}% of {coverage['reference_month']} demand came from pairs "
        f"active in the preceding three months."
    )
    report = [
        "STAGE 9 FRONTEND OUTPUTS REPORT",
        f"Generated: {generated}",
        "=" * 78,
        "",
        "PLANNING TOTALS",
        "-" * 78,
        totals.to_string(index=False),
        "",
        "HISTORICAL BIAS RANGE (pooled, planning model)",
        "-" * 78,
        f"{round(100 * low_bias, 2)}% to {round(100 * high_bias, 2)}%",
        "",
        "SCOPE COVERAGE",
        "-" * 78,
        coverage_line,
        "If this share is well below 100%, the frontend must label totals as active-pair totals.",
        "",
        "FRONTEND FILES",
        "-" * 78,
        "forecast_totals.json: planning totals, plausible range, scope and history.",
        "forecast_metadata.json: method, bias definition, limitations, what is not published.",
    ]
    (OUTPUT_DIR / "stage9_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n" + "\n".join(report))
    print(f"\nFrontend JSON saved to: {FRONTEND_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage9()


if __name__ == "__main__":
    sys.exit(main())
