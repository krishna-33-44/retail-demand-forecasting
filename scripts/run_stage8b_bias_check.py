"""Run Stage 8b: bias check and objective comparison for direct quantity forecasts.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage8b_bias_check.py

Takes roughly 15 to 30 minutes. Progress is printed.

Question answered: are the direct forecasts biased low in total, and does the
99th-percentile cap or the choice of objective cause it?

Evaluation population: test rows for pairs that were active at the forecast
origin (sold within the last 3 complete months), matching the production rule.

Reads:  data\\processed\\features_panel.csv
Writes: data\\outputs\\stage8b\\
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.forecasting import direct as dr  # noqa: E402
from src.models import forecasting as fm  # noqa: E402
from src.models import refinement as rf  # noqa: E402

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_panel.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage8b"
TEXT_COLUMNS = {"stock_code": str, "country": str, "invoice_month": str, "observation_status": str}

# name -> (objective, whether the training target is capped)
MODEL_SPECS: dict[str, tuple[str, bool]] = {
    "lightgbm_l1_capped": ("l1", True),
    "lightgbm_l2_capped": ("regression", True),
    "lightgbm_tweedie_capped": ("tweedie", True),
    "lightgbm_tweedie_uncapped": ("tweedie", False),
}
ACTIVE_MAX_MONTHS_SINCE_SALE = dr.ACTIVE_LOOKBACK_MONTHS  # origin rule: months_since_last_sale <= 3


def objective_parameters(objective: str) -> dict:
    """LightGBM objective settings for each specification."""
    if objective == "tweedie":
        return {"objective": "tweedie", "tweedie_variance_power": 1.5}
    return {"objective": objective}


def active_test_rows(test: pd.DataFrame) -> pd.DataFrame:
    """Test rows for pairs active at the origin, as defined in production.

    At row t, months_since_last_sale counts from the last sale before t. The
    production rule (last sale within 3 complete months of the cutoff t-1) is
    therefore months_since_last_sale <= 3.
    """
    months = test["months_since_last_sale"]
    return test.loc[months.notna() & (months <= ACTIVE_MAX_MONTHS_SINCE_SALE)].copy()


def evaluate_horizon(rows: pd.DataFrame, month_index: list[str], fold: dict, horizon: int):
    """Fit each specification and record totals, bias and accuracy on active test rows."""
    train, test = dr.split_rows(rows, month_index, fold)
    cap = dr.direct_cap(train)
    test_active = active_test_rows(test)
    if test_active.empty:
        return [], []
    test_active["target_month"] = test_active["target_time_index"].map(lambda i: month_index[int(i)])
    actual = test_active["target_quantity"].to_numpy(dtype=float)

    summary_rows: list[dict] = []
    month_rows: list[pd.DataFrame] = []

    def record(name: str, prediction: np.ndarray) -> None:
        predicted_total = float(prediction.sum())
        actual_total = float(actual.sum())
        scored = fm.score(actual, prediction)
        summary_rows.append({
            "fold": fold["name"], "horizon": horizon, "model": name,
            "n_rows": int(len(actual)),
            "sum_actual": round(actual_total, 1),
            "sum_predicted": round(predicted_total, 1),
            "bias_percent": round(100 * (predicted_total - actual_total) / actual_total, 3),
            "mae": scored["mae"], "wape_percent": scored["wape_percent"],
        })
        month_rows.append(pd.DataFrame({
            "fold": fold["name"], "horizon": horizon, "model": name,
            "target_month": test_active["target_month"].to_numpy(),
            "actual": actual, "predicted": prediction,
        }))

    record("last_value", test_active["lag_qty_1"].fillna(0).to_numpy(dtype=float))

    for name, (objective, capped) in MODEL_SPECS.items():
        target = np.minimum(train["target_quantity"].to_numpy(), cap) if capped else train["target_quantity"].to_numpy()
        model = rf.build_lightgbm(**objective_parameters(objective))
        model.fit(train[fm.FEATURE_COLUMNS], target)
        prediction = np.clip(model.predict(test_active[fm.FEATURE_COLUMNS]), 0, None)
        record(name, prediction)

    return summary_rows, month_rows


def pooled_summary(by_fold: pd.DataFrame) -> pd.DataFrame:
    """Pooled bias and mean accuracy per horizon and model, across folds."""
    grouped = by_fold.groupby(["horizon", "model"]).agg(
        sum_actual=("sum_actual", "sum"),
        sum_predicted=("sum_predicted", "sum"),
        wape_percent_mean=("wape_percent", "mean"),
        mae_mean=("mae", "mean"),
    ).reset_index()
    grouped["pooled_bias_percent"] = (
        100 * (grouped["sum_predicted"] - grouped["sum_actual"]) / grouped["sum_actual"]
    ).round(3)
    grouped["wape_percent_mean"] = grouped["wape_percent_mean"].round(3)
    grouped["mae_mean"] = grouped["mae_mean"].round(3)
    return grouped


def pick_model(pooled: pd.DataFrame, horizon: int) -> str:
    """Pre-specified rule: among models within 2 WAPE points of the best, the smallest absolute bias wins."""
    frame = pooled.loc[pooled["horizon"] == horizon].copy()
    best_wape = frame["wape_percent_mean"].min()
    eligible = frame.loc[frame["wape_percent_mean"] <= best_wape + 2.0].copy()
    eligible["abs_bias"] = eligible["pooled_bias_percent"].abs()
    return str(eligible.loc[eligible["abs_bias"].idxmin(), "model"])


def build_report(pooled: pd.DataFrame, choices: dict[int, str]) -> str:
    """Assemble the Stage 8b report."""
    lines = [
        "STAGE 8B BIAS CHECK AND OBJECTIVE COMPARISON",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "POPULATION",
        "-" * 78,
        "Test rows for pairs active at the origin (months_since_last_sale <= 3).",
        "This matches the production forecast population.",
        "",
        "DECISION RULE (pre-specified)",
        "-" * 78,
        "Among models within 2 WAPE points of the best mean WAPE at a horizon,",
        "choose the one with the smallest absolute pooled bias.",
        "",
        "POOLED RESULTS BY HORIZON",
        "-" * 78,
        pooled.to_string(index=False),
        "",
        "CHOICE BY HORIZON",
        "-" * 78,
        *[f"horizon {h}: {choices[h]}" for h in sorted(choices)],
        "",
        "Positive bias means forecasts exceed actuals. Negative bias means forecasts are too low.",
        "Compare lightgbm_tweedie_uncapped with lightgbm_tweedie_capped to isolate the effect of the cap.",
    ]
    return "\n".join(lines) + "\n"


def run_stage8b() -> int:
    """Run the bias check and objective comparison, then write outputs."""
    if not FEATURES_PATH.is_file():
        print(f"ERROR: feature table not found: {FEATURES_PATH}")
        return 1
    table = pd.read_csv(FEATURES_PATH, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)
    month_index = sorted(table["invoice_month"].unique())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_summary: list[dict] = []
    all_months: list[pd.DataFrame] = []
    try:
        for horizon in dr.HORIZONS:
            print(f"\nHorizon {horizon}: building rows...")
            rows = dr.build_direct_rows(table, horizon)
            for fold in fm.FOLDS:
                print(f"  {fold['name']}: fitting {len(MODEL_SPECS)} models...")
                summary_rows, month_rows = evaluate_horizon(rows, month_index, fold, horizon)
                all_summary.extend(summary_rows)
                all_months.extend(month_rows)
    except fm.ModellingError as error:
        print(f"ERROR: {error}")
        return 1

    by_fold = pd.DataFrame(all_summary)
    by_fold.to_csv(OUTPUT_DIR / "bias_by_fold.csv", index=False, encoding="utf-8-sig")
    pooled = pooled_summary(by_fold)
    pooled.to_csv(OUTPUT_DIR / "bias_pooled_summary.csv", index=False, encoding="utf-8-sig")

    monthly = pd.concat(all_months, ignore_index=True)
    totals = monthly.groupby(["horizon", "model", "target_month"]).agg(
        actual=("actual", "sum"), predicted=("predicted", "sum")).reset_index()
    totals["bias_percent"] = (100 * (totals["predicted"] - totals["actual"]) / totals["actual"]).round(3)
    totals.round(1).to_csv(OUTPUT_DIR / "totals_by_month.csv", index=False, encoding="utf-8-sig")

    choices = {h: pick_model(pooled, h) for h in dr.HORIZONS}
    report_text = build_report(pooled, choices)
    (OUTPUT_DIR / "stage8b_report.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"Outputs saved to: {OUTPUT_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage8b()


if __name__ == "__main__":
    sys.exit(main())
