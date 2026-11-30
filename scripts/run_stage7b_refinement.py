"""Run Stage 7b: refined quantity and price models, with baselines in the selection.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage7b_refinement.py

Takes roughly 5 to 15 minutes. Progress is printed.

Reads:  data\\processed\\features_panel.csv
Writes: data\\outputs\\stage7b\\   (metrics, selection, breakdowns, predictions, config, report)
        models\\                   (refined final models trained on all complete months)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import dump  # noqa: E402
from sklearn.base import clone  # noqa: E402

from src.models import forecasting as fm  # noqa: E402
from src.models import refinement as rf  # noqa: E402

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_panel.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage7b"
MODELS_DIR = PROJECT_ROOT / "models"
TEXT_COLUMNS = {"stock_code": str, "country": str, "invoice_month": str, "observation_status": str}
COMMON_QTY_SUBSET = "common_lag12_lag1"
COMMON_PRICE_SUBSET = "common_last_price"


def load_features(path: Path) -> pd.DataFrame:
    """Load the Stage 5 feature table."""
    return pd.read_csv(path, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)


def evaluate_fold(fold: dict, train: pd.DataFrame, test: pd.DataFrame) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """Score every quantity and price candidate on one fold.

    Returns:
        Metric rows, and two long prediction tables (quantity and price) used for breakdowns.
    """
    cap = fm.quantity_cap(train)
    scale = fm.naive_scale(train)
    actual_raw = test[fm.TARGET_QUANTITY].to_numpy(dtype=float)
    actual_capped = np.minimum(actual_raw, cap)

    quantity_predictions = rf.predict_quantity(train, test, cap)
    quantity_predictions.update(rf.quantity_baselines(test))
    common_qty = (test["lag_qty_12"].notna() & test["lag_qty_1"].notna()).to_numpy()

    metric_rows: list[dict] = []
    for name, values in quantity_predictions.items():
        for version, actual in [("raw", actual_raw), ("capped", actual_capped)]:
            metric_rows.append(
                {
                    "fold": fold["name"],
                    "target": fm.TARGET_QUANTITY,
                    "target_version": version,
                    "subset": COMMON_QTY_SUBSET,
                    "model": name,
                    **fm.score(actual[common_qty], values[common_qty], scale),
                }
            )

    quantity_long = test.loc[common_qty, ["stock_code", "country", "invoice_month", "cumulative_sold_months"]].copy()
    quantity_long.insert(0, "fold", fold["name"])
    quantity_long["history_bucket"] = rf.history_bucket(quantity_long["cumulative_sold_months"])
    quantity_long["actual_quantity"] = actual_raw[common_qty]
    for name, values in quantity_predictions.items():
        quantity_long[f"pred_{name}"] = values[common_qty]

    price_predictions = rf.predict_price_change(train, test)
    price_predictions[rf.PRICE_BASELINE] = test[rf.PRICE_BASELINE].fillna(0).to_numpy(dtype=float)
    priced = test[fm.TARGET_PRICE].notna().to_numpy()
    common_price = priced & test[rf.PRICE_BASELINE].notna().to_numpy()
    actual_price = test[fm.TARGET_PRICE].to_numpy(dtype=float)

    for name, values in price_predictions.items():
        metric_rows.append(
            {
                "fold": fold["name"],
                "target": fm.TARGET_PRICE,
                "target_version": "raw",
                "subset": COMMON_PRICE_SUBSET,
                "model": name,
                **fm.score(actual_price[common_price], values[common_price]),
            }
        )

    price_long = test.loc[common_price, ["stock_code", "country", "invoice_month", "cumulative_sold_months"]].copy()
    price_long.insert(0, "fold", fold["name"])
    price_long["history_bucket"] = rf.history_bucket(price_long["cumulative_sold_months"])
    price_long["actual_price"] = actual_price[common_price]
    for name, values in price_predictions.items():
        price_long[f"pred_{name}"] = values[common_price]

    return metric_rows, quantity_long, price_long


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread across folds for every candidate."""
    keys = ["target", "target_version", "subset", "model"]
    value_columns = [c for c in ["mae", "rmse", "wape_percent", "mase"] if c in metrics.columns]
    summary = metrics.groupby(keys)[value_columns].agg(["mean", "std"]).round(4)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def select_winner(summary: pd.DataFrame, target: str, subset: str, metric: str) -> str:
    """Lowest mean value of the pre-specified metric. Baselines are candidates."""
    candidates = summary.loc[
        (summary["target"] == target)
        & (summary["target_version"] == "raw")
        & (summary["subset"] == subset)
    ]
    return str(candidates.loc[candidates[f"{metric}_mean"].idxmin(), "model"])


def fit_final_models(table: pd.DataFrame, quantity_cap_all: float) -> list[str]:
    """Train the refined learners on all complete months and save them."""
    saved: list[str] = []
    capped = np.minimum(table[fm.TARGET_QUANTITY].to_numpy(), quantity_cap_all)
    for name in ["lightgbm_l1", "lightgbm_tweedie"]:
        model = rf.build_lightgbm(**rf.QUANTITY_LEARNERS[name])
        model.fit(table[fm.FEATURE_COLUMNS], capped)
        path = MODELS_DIR / f"quantity_{name}_7b.joblib"
        dump(model, path)
        saved.append(path.name)

    usable = table.loc[table[fm.TARGET_PRICE].notna() & table[rf.PRICE_BASELINE].notna()]
    change = (usable[fm.TARGET_PRICE] - usable[rf.PRICE_BASELINE]).to_numpy()
    for name in rf.PRICE_LEARNERS:
        model = rf.build_price_learner(name)
        model.fit(usable[fm.FEATURE_COLUMNS], change)
        path = MODELS_DIR / f"price_{name}_change_7b.joblib"
        dump(model, path)
        saved.append(path.name)
    return saved


def improvement_line(summary: pd.DataFrame, target: str, subset: str, metric: str,
                     winner: str, reference: str) -> str:
    """Percent change of the winner against the reference on the mean metric."""
    frame = summary.loc[
        (summary["target"] == target) & (summary["target_version"] == "raw") & (summary["subset"] == subset)
    ].set_index("model")
    column = f"{metric}_mean"
    win_value = float(frame.loc[winner, column])
    ref_value = float(frame.loc[reference, column])
    change = 100 * (win_value - ref_value) / ref_value
    return (f"{winner} vs {reference} on {metric}: {win_value:.4f} vs {ref_value:.4f} "
            f"({change:+.2f}%; negative is better)")


def build_report(summary, winners, breakdown_q, breakdown_p, sensitivity_note, saved_models) -> str:
    """Assemble the Stage 7b report."""
    quantity = summary.loc[(summary["target"] == fm.TARGET_QUANTITY) & (summary["target_version"] == "raw")]
    price = summary.loc[summary["target"] == fm.TARGET_PRICE]
    lines = [
        "STAGE 7B REFINEMENT REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "CHANGES FROM STAGE 7",
        "-" * 78,
        "1. Baselines are included in selection.",
        "2. Quantity learners: L2 (reference), L1, and Tweedie (power 1.5), trained on the capped target.",
        "3. Price learners predict the change from the last observed price, then add it back.",
        "4. Results broken down by sold months before each forecast month.",
        "",
        "PRE-SPECIFIED SELECTION RULE",
        "-" * 78,
        "Quantity: lowest mean WAPE across folds, raw actuals, common subset (baselines included).",
        "Price: lowest mean MAE across folds, common subset (baselines included).",
        "",
        "QUANTITY (mean across folds, raw actuals, common subset)",
        "-" * 78,
        quantity.to_string(index=False),
        "",
        "PRICE (mean across folds, common subset)",
        "-" * 78,
        price.to_string(index=False),
        "",
        "SELECTED",
        "-" * 78,
        f"Quantity: {winners['quantity']}",
        f"Price: {winners['price']}",
        "",
        "COMPARISONS",
        "-" * 78,
        winners["quantity_vs_last_value"],
        winners["price_vs_last_price"],
        "",
        "QUANTITY BY HISTORY BUCKET (WAPE %, raw actuals)",
        "-" * 78,
        breakdown_q.pivot(index="history_bucket", columns="candidate", values="wape_percent").to_string(),
        "",
        "QUANTITY ROW COUNTS BY HISTORY BUCKET",
        "-" * 78,
        breakdown_q.groupby("history_bucket")["n_rows"].first().to_string(),
        "",
        "PRICE BY HISTORY BUCKET (MAE)",
        "-" * 78,
        breakdown_p.pivot(index="history_bucket", columns="candidate", values="mae").to_string(),
        "",
        "SENSITIVITY",
        "-" * 78,
        sensitivity_note,
        "",
        "SAVED FINAL MODELS (trained on all complete months)",
        "-" * 78,
        *saved_models,
    ]
    return "\n".join(lines) + "\n"


def run_stage7b() -> int:
    """Evaluate refinements, select winners, break down results, and save models."""
    print(f"Reading features: {FEATURES_PATH}")
    if not FEATURES_PATH.is_file():
        print(f"\nERROR: feature table not found: {FEATURES_PATH}")
        return 1
    table = load_features(FEATURES_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict] = []
    quantity_frames: list[pd.DataFrame] = []
    price_frames: list[pd.DataFrame] = []
    try:
        for fold in fm.FOLDS:
            print(f"\n{fold['name']}: training refined candidates...")
            train, test = fm.split_by_fold(table, fold)
            rows, quantity_long, price_long = evaluate_fold(fold, train, test)
            metric_rows.extend(rows)
            quantity_frames.append(quantity_long)
            price_frames.append(price_long)
            print("  scored")
    except fm.ModellingError as error:
        print(f"\nERROR: {error}")
        return 1

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_DIR / "metrics_by_fold_7b.csv", index=False, encoding="utf-8-sig")
    summary = summarise(metrics)
    summary.to_csv(OUTPUT_DIR / "metrics_summary_7b.csv", index=False, encoding="utf-8-sig")

    winner_quantity = select_winner(summary, fm.TARGET_QUANTITY, COMMON_QTY_SUBSET, "wape_percent")
    winner_price = select_winner(summary, fm.TARGET_PRICE, COMMON_PRICE_SUBSET, "mae")
    winners = {
        "quantity": winner_quantity,
        "price": winner_price,
        "quantity_vs_last_value": improvement_line(
            summary, fm.TARGET_QUANTITY, COMMON_QTY_SUBSET, "wape_percent", winner_quantity, "last_value"),
        "price_vs_last_price": improvement_line(
            summary, fm.TARGET_PRICE, COMMON_PRICE_SUBSET, "mae", winner_price, rf.PRICE_BASELINE),
    }

    quantity_all = pd.concat(quantity_frames, ignore_index=True)
    price_all = pd.concat(price_frames, ignore_index=True)
    quantity_all.to_csv(OUTPUT_DIR / "predictions_common_quantity_7b.csv", index=False, encoding="utf-8-sig")
    price_all.to_csv(OUTPUT_DIR / "predictions_common_price_7b.csv", index=False, encoding="utf-8-sig")

    quantity_candidates = [f"pred_{name}" for name in list(rf.QUANTITY_LEARNERS) + rf.QUANTITY_BASELINES]
    price_candidates = [f"pred_{name}_change" for name in rf.PRICE_LEARNERS] + [f"pred_{rf.PRICE_BASELINE}"]
    breakdown_q = rf.bucket_breakdown(quantity_all, "actual_quantity", quantity_candidates)
    breakdown_p = rf.bucket_breakdown(price_all, "actual_price", price_candidates)
    breakdown_q.to_csv(OUTPUT_DIR / "breakdown_quantity_by_history.csv", index=False, encoding="utf-8-sig")
    breakdown_p.to_csv(OUTPUT_DIR / "breakdown_price_by_history.csv", index=False, encoding="utf-8-sig")

    print("\nTraining refined final models on all complete months...")
    quantity_cap_all = fm.quantity_cap(table)
    saved = fit_final_models(table, quantity_cap_all)

    config = {
        "quantity_cap_all_months": quantity_cap_all,
        "selected_quantity": winner_quantity,
        "selected_price": winner_price,
        "price_rule": "predicted price = last_observed_price + predicted change (for *_change models)",
        "history_bins": rf.HISTORY_LABELS,
        "models_saved": saved,
    }
    (OUTPUT_DIR / "model_config_7b.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    sensitivity_note = (
        "Delayed-match sensitivity is unchanged by Stage 7b. "
        "See data\\outputs\\stage7\\sensitivity_delayed_matches.csv."
    )
    report_text = build_report(summary, winners, breakdown_q, breakdown_p, sensitivity_note, saved)
    (OUTPUT_DIR / "stage7b_report.txt").write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print(f"Models saved to:  {MODELS_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage7b()


if __name__ == "__main__":
    sys.exit(main())
