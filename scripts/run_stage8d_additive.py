"""Run Stage 8d: additive allocation of the Tweedie total.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage8d_additive.py

Takes roughly 20 to 40 minutes. Progress is printed.

Method
------
Pair forecasts:  capped L1 (Stage 8), as before.
Monthly totals:  uncapped Tweedie (Stage 8b), as before.
Allocation:      instead of scaling every pair by the same percentage (Stage 8c),
                 the gap between the Tweedie total and the L1 total for each month
                 is added to each pair in proportion to its 12-month average sales
                 (roll_mean_qty_12). Small pairs gain little. Pairs with no 12-month
                 history share the gap equally only if the whole group has none.
                 Forecasts are floored at zero.

Acceptance
----------
Same pre-specified criteria as Stage 8c, unchanged:
    pooled total bias within +/-5 percent at each horizon, AND
    mean pair WAPE no more than 3 points worse than capped L1.

This is the final allocation attempt. If it fails, the script writes no production
forecasts and recommends the totals-only fallback.

Reads:  data\\processed\\features_panel.csv, monthly_panel_demand.csv
        models\\direct_quantity_h{h}.joblib, direct_price_change_h{h}.joblib,
        direct_tweedie_uncapped_h{h}.joblib  (Stages 8 and 8c)
Writes: data\\outputs\\stage8d\\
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
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage8d"
MODELS_DIR = PROJECT_ROOT / "models"
TEXT_COLUMNS = {"stock_code": str, "country": str, "invoice_month": str, "observation_status": str}

MAX_TOTAL_BIAS_PERCENT = 5.0
MAX_WAPE_DEGRADATION_POINTS = 3.0
WEIGHT_COLUMN = "roll_mean_qty_12"


def reconcile_multiplicative(l1: np.ndarray, tweedie: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Stage 8c method, kept for comparison: scale each pair by the group ratio."""
    frame = pd.DataFrame({"group": groups, "l1": l1, "tw": tweedie})
    sum_l1 = frame.groupby("group")["l1"].transform("sum").to_numpy(dtype=float)
    sum_tw = frame.groupby("group")["tw"].transform("sum").to_numpy(dtype=float)
    ratio = np.divide(sum_tw, sum_l1, out=np.zeros_like(sum_tw), where=sum_l1 > 0)
    return np.where(sum_l1 > 0, l1 * ratio, tweedie)


def reconcile_additive(l1: np.ndarray, tweedie: np.ndarray, groups: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Stage 8d method: add the group gap to each pair in proportion to its weight.

    Weight is the pair's 12-month average sales. If a group has no weight at all,
    the gap is shared equally across that group. Forecasts are floored at zero.
    """
    frame = pd.DataFrame({"group": groups, "l1": l1, "tw": tweedie, "w": weights})
    sum_l1 = frame.groupby("group")["l1"].transform("sum").to_numpy(dtype=float)
    sum_tw = frame.groupby("group")["tw"].transform("sum").to_numpy(dtype=float)
    sum_w = frame.groupby("group")["w"].transform("sum").to_numpy(dtype=float)
    count = frame.groupby("group")["l1"].transform("size").to_numpy(dtype=float)
    gap = sum_tw - sum_l1
    share = np.where(sum_w > 0, weights / np.where(sum_w > 0, sum_w, 1.0), 1.0 / count)
    return np.clip(l1 + gap * share, 0, None)


def pair_weights(rows: pd.DataFrame) -> np.ndarray:
    """12-month average sales per pair, with missing history treated as zero."""
    return np.nan_to_num(rows[WEIGHT_COLUMN].to_numpy(dtype=float), nan=0.0).clip(min=0)


def backtest(rows_by_horizon: dict[int, pd.DataFrame], month_index: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the additive and multiplicative reconciled forecasts against capped L1 and uncapped Tweedie."""
    records: list[dict] = []
    checks: list[dict] = []
    for fold in fm.FOLDS:
        for horizon in dr.HORIZONS:
            print(f"  {fold['name']}, horizon {horizon}: fitting and allocating...")
            train, test = dr.split_rows(rows_by_horizon[horizon], month_index, fold)
            cap = dr.direct_cap(train)
            months = test["months_since_last_sale"]
            active = test.loc[months.notna() & (months <= dr.ACTIVE_LOOKBACK_MONTHS)].copy()
            if active.empty:
                continue

            l1_model = rf.build_lightgbm(objective="l1")
            l1_model.fit(train[fm.FEATURE_COLUMNS], np.minimum(train["target_quantity"].to_numpy(), cap))
            tweedie_model = rf.build_lightgbm(objective="tweedie", tweedie_variance_power=1.5)
            tweedie_model.fit(train[fm.FEATURE_COLUMNS], train["target_quantity"].to_numpy(dtype=float))

            actual = active["target_quantity"].to_numpy(dtype=float)
            l1 = np.clip(l1_model.predict(active[fm.FEATURE_COLUMNS]), 0, None)
            tweedie = np.clip(tweedie_model.predict(active[fm.FEATURE_COLUMNS]), 0, None)
            groups = active["target_time_index"].to_numpy()
            weights = pair_weights(active)

            multiplicative = reconcile_multiplicative(l1, tweedie, groups)
            additive = reconcile_additive(l1, tweedie, groups, weights)

            checks.append({
                "fold": fold["name"], "horizon": horizon,
                "tweedie_total": float(tweedie.sum()),
                "additive_total": float(additive.sum()),
                "abs_gap": abs(float(additive.sum()) - float(tweedie.sum())),
            })

            for name, values in [
                ("lightgbm_l1_capped", l1),
                ("lightgbm_tweedie_uncapped", tweedie),
                ("reconciled_multiplicative", multiplicative),
                ("reconciled_additive", additive),
            ]:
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
    """Pooled bias and mean pair-level accuracy across folds."""
    grouped = results.groupby(["horizon", "model"]).agg(
        sum_actual=("sum_actual", "sum"),
        sum_predicted=("sum_predicted", "sum"),
        wape_percent_mean=("wape_percent", "mean"),
        mae_mean=("mae", "mean"),
    ).reset_index()
    grouped["pooled_bias_percent"] = 100 * (grouped["sum_predicted"] - grouped["sum_actual"]) / grouped["sum_actual"]
    return grouped.round(3)


def acceptance(pool: pd.DataFrame, candidate: str) -> pd.DataFrame:
    """Pass or fail for each horizon, using the pre-specified criteria."""
    rows = []
    for horizon in dr.HORIZONS:
        frame = pool.loc[pool["horizon"] == horizon].set_index("model")
        bias = float(frame.loc[candidate, "pooled_bias_percent"])
        wape = float(frame.loc[candidate, "wape_percent_mean"])
        l1_wape = float(frame.loc["lightgbm_l1_capped", "wape_percent_mean"])
        degradation = wape - l1_wape
        rows.append({
            "horizon": horizon,
            "pooled_bias_percent": round(bias, 3),
            "pair_wape_percent": round(wape, 3),
            "capped_l1_wape_percent": round(l1_wape, 3),
            "wape_degradation_points": round(degradation, 3),
            "passes": bool(abs(bias) <= MAX_TOTAL_BIAS_PERCENT and degradation <= MAX_WAPE_DEGRADATION_POINTS),
        })
    return pd.DataFrame(rows)


def production_forecasts(panel: pd.DataFrame, month_index: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Additively reconciled forecasts for active pairs at the latest cutoff."""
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

    weights = pair_weights(origin)
    frames, totals = [], []
    for horizon in dr.HORIZONS:
        l1_model = joblib.load(MODELS_DIR / f"direct_quantity_h{horizon}.joblib")
        price_model = joblib.load(MODELS_DIR / f"direct_price_change_h{horizon}.joblib")
        tweedie_model = joblib.load(MODELS_DIR / f"direct_tweedie_uncapped_h{horizon}.joblib")

        l1 = dr.predict_quantity(l1_model, origin)
        tweedie = np.clip(tweedie_model.predict(origin[fm.FEATURE_COLUMNS]), 0, None)
        groups = np.full(len(origin), horizon)
        additive = reconcile_additive(l1, tweedie, groups, weights)
        price, _, method = dr.predict_price(price_model, origin)

        frames.append(origin[pl.PANEL_KEYS].assign(
            cutoff_month=cutoff,
            forecast_month=pl.month_label(cutoff, horizon),
            horizon=horizon,
            quantity_forecast=np.round(additive, 2),
            quantity_capped_l1=np.round(l1, 2),
            quantity_uncapped_tweedie=np.round(tweedie, 2),
            price_forecast=np.round(price, 4),
            price_method=method,
        ))
        totals.append({
            "forecast_month": pl.month_label(cutoff, horizon),
            "capped_l1_total": round(float(l1.sum()), 0),
            "uncapped_tweedie_total": round(float(tweedie.sum()), 0),
            "additive_reconciled_total": round(float(additive.sum()), 0),
        })
    forecasts = pd.concat(frames, ignore_index=True).sort_values(pl.PANEL_KEYS + ["horizon"]).reset_index(drop=True)
    return forecasts, pd.DataFrame(totals)


def build_report(pool: pd.DataFrame, accept: pd.DataFrame, passed: bool, totals: pd.DataFrame | None) -> str:
    """Assemble the Stage 8d report."""
    lines = [
        "STAGE 8D ADDITIVE ALLOCATION REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "METHOD",
        "-" * 78,
        "Pair forecasts from capped L1. Monthly totals from uncapped Tweedie.",
        "The gap for each month is added to pairs in proportion to roll_mean_qty_12.",
        "",
        "BACKTEST, POOLED ACROSS FOLDS (active pairs)",
        "-" * 78,
        pool.to_string(index=False),
        "",
        "ACCEPTANCE (same criteria as Stage 8c)",
        "-" * 78,
        accept.to_string(index=False),
        f"All horizons pass: {passed}",
    ]
    if passed and totals is not None:
        lines += ["", "PRODUCTION TOTALS (active pairs, units)", "-" * 78, totals.to_string(index=False)]
    else:
        lines += [
            "",
            "NO PRODUCTION FORECASTS WRITTEN.",
            "This was the final allocation attempt, and it did not meet the criteria.",
            "Fallback: publish the uncapped Tweedie monthly totals (unbiased to within a few percent)",
            "as the planning figure, and do not publish pair-level forecasts.",
        ]
    return "\n".join(lines) + "\n"


def run_stage8d() -> int:
    """Backtest the additive allocation, check acceptance, and produce forecasts only if it passes."""
    for path in (FEATURES_PATH, PANEL_PATH):
        if not path.is_file():
            print(f"ERROR: required file not found: {path}")
            return 1
    for horizon in dr.HORIZONS:
        for name in (f"direct_quantity_h{horizon}.joblib", f"direct_price_change_h{horizon}.joblib",
                     f"direct_tweedie_uncapped_h{horizon}.joblib"):
            if not (MODELS_DIR / name).is_file():
                print(f"ERROR: model missing: {MODELS_DIR / name}")
                return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(FEATURES_PATH, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)
    panel = pd.read_csv(PANEL_PATH, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)
    month_index = sorted(table["invoice_month"].unique())
    rows_by_horizon = {h: dr.build_direct_rows(table, h) for h in dr.HORIZONS}

    print("Backtesting additive allocation...")
    results, checks = backtest(rows_by_horizon, month_index)
    results.to_csv(OUTPUT_DIR / "backtest_by_fold.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUTPUT_DIR / "reconciliation_checks.csv", index=False, encoding="utf-8-sig")
    pool = pooled(results)
    pool.to_csv(OUTPUT_DIR / "backtest_pooled.csv", index=False, encoding="utf-8-sig")
    accept = acceptance(pool, "reconciled_additive")
    accept.to_csv(OUTPUT_DIR / "acceptance.csv", index=False, encoding="utf-8-sig")
    passed = bool(accept["passes"].all())

    totals = None
    if passed:
        print("\nAdditive allocation passed. Generating production forecasts...")
        forecasts, totals = production_forecasts(panel, month_index)
        cutoff = month_index[-1]
        path = OUTPUT_DIR / f"forecasts_additive_{pl.month_label(cutoff, 1)}_to_{pl.month_label(cutoff, 3)}.csv"
        forecasts.to_csv(path, index=False, encoding="utf-8-sig")
        totals.to_csv(OUTPUT_DIR / "production_totals.csv", index=False, encoding="utf-8-sig")
        print(f"Forecasts saved to: {path}")
    else:
        print("\nAdditive allocation did not pass. No production forecasts written.")

    report_text = build_report(pool, accept, passed, totals)
    (OUTPUT_DIR / "stage8d_report.txt").write_text(report_text, encoding="utf-8")
    (OUTPUT_DIR / "stage8d_config.json").write_text(json.dumps({
        "method": "additive_by_roll_mean_qty_12",
        "passed": passed,
        "generated": datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")

    print("\n" + report_text)
    return 0


def main() -> int:
    """Entry point."""
    return run_stage8d()


if __name__ == "__main__":
    sys.exit(main())
