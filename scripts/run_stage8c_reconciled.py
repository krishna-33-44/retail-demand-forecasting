"""Run Stage 8c: reconciled direct forecasts.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage8c_reconciled.py

Takes roughly 20 to 40 minutes. Progress is printed.

Method
------
Pair shares:  the capped L1 model (Stage 8). It ranks pairs well.
Totals:       the uncapped Tweedie model (Stage 8b). Its totals are close to unbiased.
Reconcile:    for each forecast month, pair forecasts from the L1 model are scaled
              so they sum to the Tweedie total for that month. If the L1 total for a
              month is zero, the Tweedie values are used directly.
Price:        unchanged from Stage 8 (routed by sold history).

Acceptance (pre-specified, checked in the backtest before forecasts are used)
-----------------------------------------------------------------------------
For each horizon:
    pooled total bias within +/-5 percent, AND
    mean pair WAPE of the reconciled forecast no more than 3 points worse than the capped L1 model.

Reads:  data\\processed\\features_panel.csv
        data\\processed\\monthly_panel_demand.csv
        models\\direct_quantity_h{h}.joblib, direct_price_change_h{h}.joblib  (from Stage 8)
Writes: data\\outputs\\stage8c\\
        models\\direct_tweedie_uncapped_h{h}.joblib
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.forecasting import direct as dr  # noqa: E402
from src.forecasting import pipeline as pl  # noqa: E402
from src.models import forecasting as fm  # noqa: E402
from src.models import refinement as rf  # noqa: E402

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_panel.csv"
PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_panel_demand.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage8c"
MODELS_DIR = PROJECT_ROOT / "models"
TEXT_COLUMNS = {"stock_code": str, "country": str, "invoice_month": str, "observation_status": str}

MAX_TOTAL_BIAS_PERCENT = 5.0
MAX_WAPE_DEGRADATION_POINTS = 3.0
TWEEDIE_POWER = 1.5


def reconcile(l1: np.ndarray, tweedie: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Scale L1 pair forecasts within each group so the group sums to the Tweedie total.

    Groups are forecast months. If a group's L1 total is zero, the Tweedie values
    are used for that group.
    """
    frame = pd.DataFrame({"group": groups, "l1": l1, "tw": tweedie})
    sum_l1 = frame.groupby("group")["l1"].transform("sum").to_numpy(dtype=float)
    sum_tw = frame.groupby("group")["tw"].transform("sum").to_numpy(dtype=float)
    ratio = np.divide(sum_tw, sum_l1, out=np.zeros_like(sum_tw), where=sum_l1 > 0)
    return np.where(sum_l1 > 0, l1 * ratio, tweedie)


def fit_tweedie_uncapped(train: pd.DataFrame):
    """Tweedie model on the uncapped quantity target."""
    model = rf.build_lightgbm(objective="tweedie", tweedie_variance_power=TWEEDIE_POWER)
    model.fit(train[fm.FEATURE_COLUMNS], train["target_quantity"].to_numpy(dtype=float))
    return model


def backtest(rows_by_horizon: dict[int, pd.DataFrame], month_index: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score capped L1, uncapped Tweedie and the reconciled forecast on active test rows."""
    records: list[dict] = []
    checks: list[dict] = []
    for fold in fm.FOLDS:
        for horizon in dr.HORIZONS:
            print(f"  {fold['name']}, horizon {horizon}: fitting and reconciling...")
            train, test = dr.split_rows(rows_by_horizon[horizon], month_index, fold)
            cap = dr.direct_cap(train)
            months = test["months_since_last_sale"]
            active = test.loc[months.notna() & (months <= dr.ACTIVE_LOOKBACK_MONTHS)].copy()
            if active.empty:
                continue

            l1_model = rf.build_lightgbm(objective="l1")
            l1_model.fit(train[fm.FEATURE_COLUMNS], np.minimum(train["target_quantity"].to_numpy(), cap))
            tweedie_model = fit_tweedie_uncapped(train)

            actual = active["target_quantity"].to_numpy(dtype=float)
            l1 = np.clip(l1_model.predict(active[fm.FEATURE_COLUMNS]), 0, None)
            tweedie = np.clip(tweedie_model.predict(active[fm.FEATURE_COLUMNS]), 0, None)
            groups = active["target_time_index"].to_numpy()
            reconciled = reconcile(l1, tweedie, groups)

            check_gap = abs(float(reconciled.sum()) - float(tweedie.sum()))
            checks.append({"fold": fold["name"], "horizon": horizon,
                           "total_reconciled": float(reconciled.sum()),
                           "total_tweedie": float(tweedie.sum()),
                           "abs_gap": check_gap})

            for name, values in [("lightgbm_l1_capped", l1),
                                 ("lightgbm_tweedie_uncapped", tweedie),
                                 ("reconciled", reconciled)]:
                total_actual = float(actual.sum())
                total_predicted = float(values.sum())
                scored = fm.score(actual, values)
                records.append({
                    "fold": fold["name"], "horizon": horizon, "model": name,
                    "sum_actual": total_actual, "sum_predicted": total_predicted,
                    "bias_percent": 100 * (total_predicted - total_actual) / total_actual,
                    "wape_percent": scored["wape_percent"], "mae": scored["mae"],
                })
    return pd.DataFrame(records), pd.DataFrame(checks)


def pooled(results: pd.DataFrame) -> pd.DataFrame:
    """Pooled bias and mean pair-level accuracy across folds, per horizon and model."""
    grouped = results.groupby(["horizon", "model"]).agg(
        sum_actual=("sum_actual", "sum"),
        sum_predicted=("sum_predicted", "sum"),
        wape_percent_mean=("wape_percent", "mean"),
        mae_mean=("mae", "mean"),
    ).reset_index()
    grouped["pooled_bias_percent"] = 100 * (grouped["sum_predicted"] - grouped["sum_actual"]) / grouped["sum_actual"]
    return grouped.round(3)


def acceptance(pool: pd.DataFrame) -> pd.DataFrame:
    """Pass/fail for each horizon against the pre-specified criteria."""
    rows = []
    for horizon in dr.HORIZONS:
        frame = pool.loc[pool["horizon"] == horizon].set_index("model")
        reconciled_bias = float(frame.loc["reconciled", "pooled_bias_percent"])
        reconciled_wape = float(frame.loc["reconciled", "wape_percent_mean"])
        l1_wape = float(frame.loc["lightgbm_l1_capped", "wape_percent_mean"])
        degradation = reconciled_wape - l1_wape
        passes = abs(reconciled_bias) <= MAX_TOTAL_BIAS_PERCENT and degradation <= MAX_WAPE_DEGRADATION_POINTS
        rows.append({
            "horizon": horizon,
            "reconciled_pooled_bias_percent": round(reconciled_bias, 3),
            "reconciled_wape_percent": round(reconciled_wape, 3),
            "capped_l1_wape_percent": round(l1_wape, 3),
            "wape_degradation_points": round(degradation, 3),
            "passes": bool(passes),
        })
    return pd.DataFrame(rows)


def production_forecasts(panel: pd.DataFrame, table: pd.DataFrame, month_index: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconciled forecasts for active pairs at the latest cutoff, with price from Stage 8."""
    cutoff = month_index[-1]
    cutoff_idx = len(month_index) - 1
    placeholder_idx = cutoff_idx + 1
    month_ext = month_index + [pl.month_label(cutoff, 1)]

    last = pl.last_sale_table(panel, month_index)
    classified = pl.classify_pairs(last, cutoff_idx)
    active = classified.loc[classified["status"] == "active"].copy()
    panel_extended = pl.extend_panel(panel, active, month_ext, placeholder_idx)
    origin = pl.origin_rows(panel_extended, month_ext, placeholder_idx, active)
    if origin.empty:
        raise RuntimeError("No origin rows for active pairs.")

    frames = []
    totals = []
    for horizon in dr.HORIZONS:
        l1_model = joblib.load(MODELS_DIR / f"direct_quantity_h{horizon}.joblib")
        price_model = joblib.load(MODELS_DIR / f"direct_price_change_h{horizon}.joblib")
        tweedie_model = joblib.load(MODELS_DIR / f"direct_tweedie_uncapped_h{horizon}.joblib")

        l1 = dr.predict_quantity(l1_model, origin)
        tweedie = np.clip(tweedie_model.predict(origin[fm.FEATURE_COLUMNS]), 0, None)
        groups = np.full(len(origin), horizon)
        reconciled = reconcile(l1, tweedie, groups)
        price, _, method = dr.predict_price(price_model, origin)

        frames.append(origin[pl.PANEL_KEYS].assign(
            cutoff_month=cutoff,
            forecast_month=pl.month_label(cutoff, horizon),
            horizon=horizon,
            quantity_forecast=np.round(reconciled, 2),
            quantity_capped_l1=np.round(l1, 2),
            quantity_uncapped_tweedie=np.round(tweedie, 2),
            price_forecast=np.round(price, 4),
            price_method=method,
        ))
        totals.append({
            "forecast_month": pl.month_label(cutoff, horizon),
            "capped_l1_total": round(float(l1.sum()), 0),
            "uncapped_tweedie_total": round(float(tweedie.sum()), 0),
            "reconciled_total": round(float(reconciled.sum()), 0),
        })
    forecasts = pd.concat(frames, ignore_index=True).sort_values(pl.PANEL_KEYS + ["horizon"]).reset_index(drop=True)
    return forecasts, pd.DataFrame(totals)


def build_report(pool: pd.DataFrame, accept: pd.DataFrame, production_totals: pd.DataFrame, saved: list[str]) -> str:
    """Assemble the Stage 8c report."""
    all_pass = bool(accept["passes"].all())
    lines = [
        "STAGE 8C RECONCILED FORECAST REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "METHOD",
        "-" * 78,
        "Pair shares from capped L1 (Stage 8). Monthly totals from uncapped Tweedie (Stage 8b).",
        "Each forecast month's L1 pair forecasts are scaled to the Tweedie total.",
        "",
        "ACCEPTANCE CRITERIA (pre-specified)",
        "-" * 78,
        f"Pooled total bias within +/-{MAX_TOTAL_BIAS_PERCENT}% at each horizon.",
        f"Mean pair WAPE no more than {MAX_WAPE_DEGRADATION_POINTS} points worse than capped L1.",
        "",
        "BACKTEST, POOLED ACROSS FOLDS (active pairs)",
        "-" * 78,
        pool.to_string(index=False),
        "",
        "ACCEPTANCE RESULT",
        "-" * 78,
        accept.to_string(index=False),
        f"All horizons pass: {all_pass}",
        "" if all_pass else "WARNING: at least one horizon fails. Do not use these forecasts without review.",
        "",
        "PRODUCTION TOTALS (active pairs, units)",
        "-" * 78,
        production_totals.to_string(index=False),
        "",
        "SAVED MODELS",
        "-" * 78,
        *saved,
    ]
    return "\n".join(lines) + "\n"


def run_stage8c() -> int:
    """Backtest the reconciled forecast, check acceptance, then produce the forecasts."""
    for path in (FEATURES_PATH, PANEL_PATH):
        if not path.is_file():
            print(f"ERROR: required file not found: {path}")
            return 1
    for horizon in dr.HORIZONS:
        for name in (f"direct_quantity_h{horizon}.joblib", f"direct_price_change_h{horizon}.joblib"):
            if not (MODELS_DIR / name).is_file():
                print(f"ERROR: Stage 8 model missing: {MODELS_DIR / name}")
                return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(FEATURES_PATH, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)
    panel = pd.read_csv(PANEL_PATH, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)
    month_index = sorted(table["invoice_month"].unique())
    rows_by_horizon = {h: dr.build_direct_rows(table, h) for h in dr.HORIZONS}

    print("Backtesting reconciled forecast...")
    results, checks = backtest(rows_by_horizon, month_index)
    results.to_csv(OUTPUT_DIR / "backtest_by_fold.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUTPUT_DIR / "reconciliation_checks.csv", index=False, encoding="utf-8-sig")
    pool = pooled(results)
    pool.to_csv(OUTPUT_DIR / "backtest_pooled.csv", index=False, encoding="utf-8-sig")
    accept = acceptance(pool)
    accept.to_csv(OUTPUT_DIR / "acceptance.csv", index=False, encoding="utf-8-sig")

    if not checks.empty and (checks["abs_gap"] > 1.0).any():
        print("ERROR: reconciled totals do not match Tweedie totals. Stopping.")
        return 1

    print("\nTraining uncapped Tweedie models on all rows for production...")
    saved: list[str] = []
    for horizon in dr.HORIZONS:
        model = fit_tweedie_uncapped(rows_by_horizon[horizon])
        name = f"direct_tweedie_uncapped_h{horizon}.joblib"
        joblib.dump(model, MODELS_DIR / name)
        saved.append(name)

    print("Generating reconciled production forecasts...")
    forecasts, production_totals = production_forecasts(panel, table, month_index)
    cutoff = month_index[-1]
    forecast_path = OUTPUT_DIR / f"forecasts_reconciled_{pl.month_label(cutoff, 1)}_to_{pl.month_label(cutoff, 3)}.csv"
    forecasts.to_csv(forecast_path, index=False, encoding="utf-8-sig")
    production_totals.to_csv(OUTPUT_DIR / "production_totals.csv", index=False, encoding="utf-8-sig")

    report_text = build_report(pool, accept, production_totals, saved)
    (OUTPUT_DIR / "stage8c_report.txt").write_text(report_text, encoding="utf-8")
    (OUTPUT_DIR / "stage8c_config.json").write_text(json.dumps({
        "method": "reconciled",
        "pair_shares": "lightgbm_l1 capped (Stage 8)",
        "totals": "lightgbm tweedie power 1.5 uncapped",
        "acceptance_pass": bool(accept["passes"].all()),
        "generated": datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")

    print("\n" + report_text)
    print(f"Forecasts saved to: {forecast_path}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage8c()


if __name__ == "__main__":
    sys.exit(main())
