"""Run Stage 8: direct multi-horizon forecasts for the next three months.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage8_forecast.py

Takes roughly 10 to 25 minutes. Progress is printed.

Reads:  data\\processed\\features_panel.csv
        data\\processed\\monthly_panel_demand.csv
Writes: data\\outputs\\stage8\\     (backtests, forecasts, excluded pairs, report, config)
        models\\                    (direct models for each horizon, trained on all data)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
from joblib import dump  # noqa: E402

from src.forecasting import direct as dr  # noqa: E402
from src.forecasting import pipeline as pl  # noqa: E402
from src.models import forecasting as fm  # noqa: E402

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_panel.csv"
PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_panel_demand.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage8"
MODELS_DIR = PROJECT_ROOT / "models"
TEXT_COLUMNS = {"stock_code": str, "country": str, "invoice_month": str, "observation_status": str}


def run_stage8() -> int:
    """Backtest direct models, train final models, and write the forecasts."""
    for path in (FEATURES_PATH, PANEL_PATH):
        if not path.is_file():
            print(f"ERROR: required file not found: {path}")
            return 1

    print("Loading feature table and demand panel...")
    table = pd.read_csv(FEATURES_PATH, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)
    panel = pd.read_csv(PANEL_PATH, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)
    month_index = sorted(panel["invoice_month"].unique())
    cutoff = month_index[-1]
    cutoff_idx = len(month_index) - 1
    placeholder_idx = cutoff_idx + 1
    month_ext = month_index + [pl.month_label(cutoff, 1)]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Building direct training rows for each horizon...")
    rows_by_horizon = {h: dr.build_direct_rows(table, h) for h in dr.HORIZONS}
    for h, rows in rows_by_horizon.items():
        print(f"  horizon {h}: {len(rows):,} rows")

    print("\nBacktesting direct models across folds (this is the longest step)...")
    try:
        backtest = dr.backtest(rows_by_horizon, month_index)
    except fm.ModellingError as error:
        print(f"ERROR: {error}")
        return 1
    backtest.to_csv(OUTPUT_DIR / "backtest_direct_by_fold.csv", index=False, encoding="utf-8-sig")
    backtest_summary = dr.summarise_backtest(backtest)
    backtest_summary.to_csv(OUTPUT_DIR / "backtest_direct_summary.csv", index=False, encoding="utf-8-sig")

    print("\nTraining final direct models on all available rows...")
    quantity_models: dict[int, object] = {}
    price_models: dict[int, object] = {}
    caps: dict[int, float] = {}
    for horizon in dr.HORIZONS:
        quantity_model, price_model, cap = dr.train_final(rows_by_horizon[horizon])
        quantity_models[horizon] = quantity_model
        price_models[horizon] = price_model
        caps[horizon] = cap
        dump(quantity_model, MODELS_DIR / f"direct_quantity_h{horizon}.joblib")
        dump(price_model, MODELS_DIR / f"direct_price_change_h{horizon}.joblib")
        print(f"  horizon {horizon}: cap {cap:.1f}")

    print("\nBuilding forecast origin for active pairs...")
    last = pl.last_sale_table(panel, month_index)
    classified = pl.classify_pairs(last, cutoff_idx)
    active = classified.loc[classified["status"] == "active"].copy()
    inactive = classified.loc[classified["status"] == "inactive"].copy()
    print(f"  active pairs: {len(active):,}, inactive pairs excluded: {len(inactive):,}")

    panel_extended = pl.extend_panel(panel, active, month_ext, placeholder_idx)
    origin = pl.origin_rows(panel_extended, month_ext, placeholder_idx, active)
    print(f"  origin rows: {len(origin):,}")
    if origin.empty:
        print("ERROR: no origin rows were produced for active pairs.")
        return 1

    print("Generating forecasts...")
    forecasts = pl.make_forecasts(
        origin, quantity_models, price_models, cutoff, dr.QUANTITY_MODEL
    )
    forecast_path = OUTPUT_DIR / f"forecasts_{month_ext[placeholder_idx]}_to_{pl.month_label(cutoff, 3)}.csv"
    forecasts.to_csv(forecast_path, index=False, encoding="utf-8-sig")

    excluded_path = OUTPUT_DIR / "excluded_pairs.csv"
    inactive[pl.PANEL_KEYS + ["last_month", "months_since_last_sale", "status", "reason"]].to_csv(
        excluded_path, index=False, encoding="utf-8-sig"
    )

    config = {
        "cutoff_month": cutoff,
        "horizons": dr.HORIZONS,
        "forecast_months": [pl.month_label(cutoff, h) for h in dr.HORIZONS],
        "active_lookback_months": dr.ACTIVE_LOOKBACK_MONTHS,
        "price_min_sold_months": dr.PRICE_MIN_SOLD_MONTHS,
        "quantity_model": dr.QUANTITY_MODEL,
        "quantity_cap_by_horizon": caps,
        "feature_columns": fm.FEATURE_COLUMNS,
        "models_saved": [f"direct_quantity_h{h}.joblib" for h in dr.HORIZONS]
        + [f"direct_price_change_h{h}.joblib" for h in dr.HORIZONS],
    }
    (OUTPUT_DIR / "stage8_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    unit_totals = forecasts.groupby("forecast_month")["quantity_forecast"].sum().round(0)
    method_share = forecasts["price_method"].value_counts(normalize=True).mul(100).round(2)
    report = [
        "STAGE 8 DIRECT FORECAST REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        f"Cutoff month (last complete month): {cutoff}",
        f"Forecast months: {', '.join(config['forecast_months'])}",
        "Strategy: direct. One model per horizon. No recursive use of predictions.",
        f"Active rule: sold in one of the last {dr.ACTIVE_LOOKBACK_MONTHS} complete months.",
        f"Price rule: model change applied when a pair has at least {dr.PRICE_MIN_SOLD_MONTHS} sold months.",
        "",
        "BACKTEST SUMMARY (mean across folds)",
        "-" * 78,
        backtest_summary.to_string(index=False),
        "",
        "ACTIVE AND EXCLUDED PAIRS",
        "-" * 78,
        f"active pairs: {len(active):,}",
        f"inactive pairs (not forecast): {len(inactive):,}",
        "",
        "FORECAST TOTALS BY MONTH (sum of quantity_forecast, active pairs)",
        "-" * 78,
        unit_totals.to_string(),
        "",
        "PRICE METHOD SHARE (percent of forecast rows)",
        "-" * 78,
        method_share.to_string(),
        "",
        f"Forecast file: {forecast_path.name}",
        f"Excluded pairs: {excluded_path.name}",
    ]
    report_text = "\n".join(report) + "\n"
    (OUTPUT_DIR / "stage8_report.txt").write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"Forecasts saved to: {forecast_path}")
    print(f"Outputs saved to:   {OUTPUT_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage8()


if __name__ == "__main__":
    sys.exit(main())
