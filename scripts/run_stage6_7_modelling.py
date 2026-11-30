"""Run Stages 6 and 7: train and evaluate the quantity and price models.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage6_7_modelling.py

This takes roughly 15 to 40 minutes, depending on the computer. Progress is printed.

Reads:  data\\processed\\features_panel.csv
        data\\processed\\monthly_panel_all_sales.csv   (for the delayed-match sensitivity check)
Writes: data\\outputs\\stage7\\                         (metrics, predictions, config, report)
        models\\                                       (final models trained on all complete months)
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

from src.features import engineering as fe  # noqa: E402
from src.models import forecasting as fm  # noqa: E402

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_panel.csv"
ALL_SALES_PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_panel_all_sales.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage7"
MODELS_DIR = PROJECT_ROOT / "models"

TEXT_COLUMNS = {"stock_code": str, "country": str, "invoice_month": str, "observation_status": str}
MODEL_NAMES = ["random_forest", "xgboost", "lightgbm"]


def load_features(path: Path) -> pd.DataFrame:
    """Load the Stage 5 feature table."""
    return pd.read_csv(path, encoding="utf-8-sig", dtype=TEXT_COLUMNS, low_memory=False)


def evaluate_quantity_fold(fold: dict, train: pd.DataFrame, test: pd.DataFrame) -> tuple[list[dict], dict]:
    """Quantity metrics for one fold, plus the predictions used for saving."""
    cap = fm.quantity_cap(train)
    scale = fm.naive_scale(train)
    actual_raw = test[fm.TARGET_QUANTITY].to_numpy(dtype=float)
    actual_capped = np.minimum(actual_raw, cap)

    predictions = fm.fit_and_predict_quantity(train, test, cap, fm.build_models())
    predictions["seasonal_naive"] = test["lag_qty_12"].fillna(0).to_numpy(dtype=float)
    predictions["last_value_naive"] = test["lag_qty_1"].fillna(0).to_numpy(dtype=float)

    common_mask = (test["lag_qty_12"].notna() & test["lag_qty_1"].notna()).to_numpy()
    all_mask = np.ones(len(test), dtype=bool)

    rows: list[dict] = []
    for subset_name, mask in [("all_test", all_mask), ("common_lag12_lag1", common_mask)]:
        for model_name, values in predictions.items():
            if subset_name == "all_test" and model_name in ("seasonal_naive", "last_value_naive"):
                continue
            for version, actual in [("raw", actual_raw), ("capped", actual_capped)]:
                rows.append(
                    {
                        "fold": fold["name"],
                        "target": fm.TARGET_QUANTITY,
                        "target_version": version,
                        "subset": subset_name,
                        "model": model_name,
                        **fm.score(actual[mask], values[mask], scale),
                    }
                )
    chosen_predictions = {
        "actual_quantity": actual_raw,
        "cap": cap,
        **{f"pred_quantity_{name}": values for name, values in predictions.items()},
    }
    return rows, chosen_predictions


def evaluate_price_fold(fold: dict, train: pd.DataFrame, test: pd.DataFrame) -> tuple[list[dict], dict]:
    """Price metrics for one fold, on sold test rows with a recorded price."""
    priced = test[fm.TARGET_PRICE].notna().to_numpy()
    actual = test[fm.TARGET_PRICE].to_numpy(dtype=float)

    predictions = fm.fit_and_predict_price(train, test, fm.build_models())
    predictions["last_observed_price"] = test["last_observed_price"].fillna(0).to_numpy(dtype=float)

    common_mask = priced & test["last_observed_price"].notna().to_numpy()
    rows: list[dict] = []
    for subset_name, mask in [("all_priced_test", priced), ("common_last_price", common_mask)]:
        for model_name, values in predictions.items():
            if subset_name == "all_priced_test" and model_name == "last_observed_price":
                continue
            rows.append(
                {
                    "fold": fold["name"],
                    "target": fm.TARGET_PRICE,
                    "target_version": "raw",
                    "subset": subset_name,
                    "model": model_name,
                    **fm.score(actual[mask], values[mask]),
                }
            )
    chosen_predictions = {
        "actual_price": actual,
        **{f"pred_price_{name}": values for name, values in predictions.items()},
    }
    return rows, chosen_predictions


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Average each metric across folds for every target, version, subset and model."""
    keys = ["target", "target_version", "subset", "model"]
    value_columns = [c for c in ["mae", "rmse", "wape_percent", "mase"] if c in metrics.columns]
    summary = metrics.groupby(keys)[value_columns].agg(["mean", "std"]).round(4)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def pick_best(summary: pd.DataFrame, target: str, subset: str, metric: str) -> str:
    """Model with the lowest mean value of the pre-specified metric on the common subset."""
    candidates = summary.loc[
        (summary["target"] == target)
        & (summary["target_version"] == "raw")
        & (summary["subset"] == subset)
        & (summary["model"].isin(MODEL_NAMES))
    ]
    column = f"{metric}_mean"
    return str(candidates.loc[candidates[column].idxmin(), "model"])


def sensitivity_check(fold: dict, demand_metrics: pd.DataFrame) -> pd.DataFrame:
    """LightGBM quantity model rebuilt on the delayed-match-inclusive panel, fold 3 only.

    Compares difficulty across definitions: the same model is scored against its own
    definition of demand, so the numbers show how much delayed matches change the
    target, not which definition is more accurate.
    """
    all_panel = pd.read_csv(
        ALL_SALES_PANEL_PATH,
        encoding="utf-8-sig",
        dtype={"stock_code": str, "country": str, "invoice_month": str, "observation_status": str},
    )
    month_index = sorted(all_panel["invoice_month"].unique())
    print("Building sensitivity features (delayed matches kept)...")
    all_table, _ = fe.build_feature_table(all_panel, month_index)

    train, test = fm.split_by_fold(all_table, fold)
    cap = fm.quantity_cap(train)
    scale = fm.naive_scale(train)
    model = fm.build_models()["lightgbm"]
    prediction = fm.fit_and_predict_quantity(train, test, cap, {"lightgbm": model})["lightgbm"]
    common = (test["lag_qty_12"].notna() & test["lag_qty_1"].notna()).to_numpy()
    actual = test[fm.TARGET_QUANTITY].to_numpy(dtype=float)

    with_delayed = fm.score(actual[common], prediction[common], scale)
    demand_row = demand_metrics.loc[
        (demand_metrics["fold"] == fold["name"])
        & (demand_metrics["target_version"] == "raw")
        & (demand_metrics["subset"] == "common_lag12_lag1")
        & (demand_metrics["model"] == "lightgbm")
    ].iloc[0]
    return pd.DataFrame(
        [
            {"definition": "demand (delayed matches excluded)", "fold": fold["name"],
             "n_rows": int(demand_row["n_rows"]), "mae": demand_row["mae"],
             "wape_percent": demand_row["wape_percent"], "mase": demand_row.get("mase")},
            {"definition": "all sales (delayed matches kept)", "fold": fold["name"],
             "n_rows": with_delayed["n_rows"], "mae": with_delayed["mae"],
             "wape_percent": with_delayed["wape_percent"], "mase": with_delayed.get("mase")},
        ]
    )


def build_report(
    summary: pd.DataFrame,
    best_quantity: str,
    best_price: str,
    sensitivity: pd.DataFrame,
    final_config: dict,
) -> str:
    """Assemble the Stage 6 and 7 report."""
    quantity = summary.loc[
        (summary["target"] == fm.TARGET_QUANTITY) & (summary["target_version"] == "raw")
    ]
    price = summary.loc[summary["target"] == fm.TARGET_PRICE]
    lines = [
        "STAGE 6 AND 7 MODELLING AND EVALUATION REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "SETUP",
        "-" * 78,
        "Chronological folds (each trains on months up to its cut-off, then tests the following months):",
        *[f"  {f['name']}: train to {f['train_end']}, test {f['test_start']} to {f['test_end']}" for f in fm.FOLDS],
        f"Quantity cap (training 99th percentile, fold-specific): see metrics_by_fold.csv",
        f"Feature count: {len(fm.FEATURE_COLUMNS)}",
        "Hyperparameters are fixed. Nothing is tuned on the test folds.",
        "",
        "PRE-SPECIFIED SELECTION RULE",
        "-" * 78,
        "Quantity: lowest mean WAPE across folds, raw actuals, common subset.",
        "Price: lowest mean MAE across folds, common subset.",
        "",
        "QUANTITY (mean across folds, raw actuals)",
        "-" * 78,
        quantity.to_string(index=False),
        "",
        "PRICE (mean across folds)",
        "-" * 78,
        price.to_string(index=False),
        "",
        "SELECTED MODELS",
        "-" * 78,
        f"Quantity: {best_quantity}",
        f"Price: {best_price}",
        "",
        "SENSITIVITY: DELAYED MATCHES (LightGBM, fold 3)",
        "-" * 78,
        sensitivity.to_string(index=False),
        "",
        "FINAL MODELS (trained on all complete months)",
        "-" * 78,
        json.dumps(final_config, indent=2, default=str),
    ]
    return "\n".join(lines) + "\n"


def run_stage7() -> int:
    """Run folds, compute metrics, train final models, and write outputs."""
    print(f"Reading features: {FEATURES_PATH}")
    if not FEATURES_PATH.is_file():
        print(f"\nERROR: feature table not found: {FEATURES_PATH}")
        return 1
    table = load_features(FEATURES_PATH)
    print(f"Feature rows: {len(table):,}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict] = []
    fold3_predictions: dict = {}
    try:
        for fold in fm.FOLDS:
            print(f"\n{fold['name']}: splitting and training...")
            train, test = fm.split_by_fold(table, fold)
            print(f"  train rows {len(train):,}, test rows {len(test):,}")

            quantity_rows, quantity_predictions = evaluate_quantity_fold(fold, train, test)
            print("  quantity models scored")
            price_rows, price_predictions = evaluate_price_fold(fold, train, test)
            print("  price models scored")

            metric_rows.extend(quantity_rows)
            metric_rows.extend(price_rows)
            if fold["name"] == "fold_3":
                fold3_predictions = {
                    **quantity_predictions,
                    **price_predictions,
                }
    except fm.ModellingError as error:
        print(f"\nERROR: {error}")
        return 1

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_DIR / "metrics_by_fold.csv", index=False, encoding="utf-8-sig")
    summary = summarise(metrics)
    summary.to_csv(OUTPUT_DIR / "metrics_summary.csv", index=False, encoding="utf-8-sig")

    best_quantity = pick_best(summary, fm.TARGET_QUANTITY, "common_lag12_lag1", "wape_percent")
    best_price = pick_best(summary, fm.TARGET_PRICE, "common_last_price", "mae")

    print("\nSaving fold 3 predictions...")
    test_fold3 = table.loc[
        (table["invoice_month"] >= "2011-06") & (table["invoice_month"] <= "2011-11"),
        ["stock_code", "country", "invoice_month", "observation_status"],
    ].reset_index(drop=True)
    predictions_frame = pd.concat(
        [test_fold3, pd.DataFrame({k: v for k, v in fold3_predictions.items() if k != "cap"})],
        axis=1,
    )
    predictions_frame.to_csv(OUTPUT_DIR / "predictions_fold_3.csv", index=False, encoding="utf-8-sig")

    print("\nRunning delayed-match sensitivity check...")
    sensitivity = sensitivity_check(fm.FOLDS[-1], metrics)
    sensitivity.to_csv(OUTPUT_DIR / "sensitivity_delayed_matches.csv", index=False, encoding="utf-8-sig")

    print("\nTraining final models on all complete months...")
    final_quantity_cap = fm.quantity_cap(table)
    final_config = {
        "quantity_cap_all_months": final_quantity_cap,
        "cap_quantile": fm.CAP_QUANTILE,
        "feature_columns": fm.FEATURE_COLUMNS,
        "selected_quantity_model": best_quantity,
        "selected_price_model": best_price,
        "folds": fm.FOLDS,
        "models_saved": [],
    }
    final_quantity_models = fm.build_models()
    final_price_models = fm.build_models()
    quantity_fitted = {
        name: fm._clone_and_fit(
            model, table[fm.FEATURE_COLUMNS],
            np.minimum(table[fm.TARGET_QUANTITY].to_numpy(), final_quantity_cap),
        )
        for name, model in final_quantity_models.items()
    }
    priced = table.loc[table[fm.TARGET_PRICE].notna()]
    price_fitted = {
        name: fm._clone_and_fit(model, priced[fm.FEATURE_COLUMNS], priced[fm.TARGET_PRICE].to_numpy())
        for name, model in final_price_models.items()
    }
    for name, model in quantity_fitted.items():
        path = MODELS_DIR / f"quantity_{name}.joblib"
        dump(model, path)
        final_config["models_saved"].append(str(path.name))
    for name, model in price_fitted.items():
        path = MODELS_DIR / f"price_{name}.joblib"
        dump(model, path)
        final_config["models_saved"].append(str(path.name))

    (OUTPUT_DIR / "model_config.json").write_text(
        json.dumps(final_config, indent=2, default=str), encoding="utf-8"
    )
    report_text = build_report(summary, best_quantity, best_price, sensitivity, final_config)
    (OUTPUT_DIR / "stage7_report.txt").write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"Metrics, predictions and report saved to: {OUTPUT_DIR}")
    print(f"Final models saved to: {MODELS_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage7()


if __name__ == "__main__":
    sys.exit(main())
