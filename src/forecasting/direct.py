"""Stage 8: direct multi-horizon forecasting.

Convention
----------
A row at month t holds features that use only months up to t-1, so its
information cutoff is the end of t-1. For horizon h, the row is paired with
the demand at month t + (h - 1). Horizon 1 is therefore the Stage 7 setup.

Each horizon has its own model, so a 3-month forecast is never built from
earlier predictions. This is the direct strategy.

Training and backtesting use only in-span rows, as in Stage 7. Forecasting is
restricted to pairs that sold recently (see pipeline.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import forecasting as fm
from src.models import refinement as rf

HORIZONS: list[int] = [1, 2, 3]
ACTIVE_LOOKBACK_MONTHS = 3
PRICE_MIN_SOLD_MONTHS = 3

QUANTITY_MODEL = "lightgbm_l1_direct"
PRICE_METHOD_MODEL = "model_change"
PRICE_METHOD_BASELINE = "last_observed_price"
PRICE_METHOD_NONE = "none"


def build_direct_rows(table: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Pair each row's features with the target at month t + (horizon - 1)."""
    origin = table[
        ["pair_id", "time_index", "stock_code", "country", "invoice_month"] + fm.FEATURE_COLUMNS
    ]
    target = table[["pair_id", "time_index", fm.TARGET_QUANTITY, fm.TARGET_PRICE]].copy()
    target["time_index"] = target["time_index"] - (horizon - 1)
    target = target.rename(
        columns={fm.TARGET_QUANTITY: "target_quantity", fm.TARGET_PRICE: "target_price"}
    )
    rows = origin.merge(target, on=["pair_id", "time_index"], how="inner")
    rows["horizon"] = horizon
    rows["target_time_index"] = rows["time_index"] + (horizon - 1)
    return rows.reset_index(drop=True)


def split_rows(
    rows: pd.DataFrame, month_index: list[str], fold: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows have targets up to train_end. Test rows have targets in the test window."""
    position = {month: index for index, month in enumerate(month_index)}
    target_index = rows["target_time_index"]
    train = rows.loc[target_index <= position[fold["train_end"]]]
    test = rows.loc[
        (target_index >= position[fold["test_start"]])
        & (target_index <= position[fold["test_end"]])
    ]
    if train.empty or test.empty:
        raise fm.ModellingError(f"Fold {fold['name']} has an empty training or test set.")
    return train, test


def direct_cap(train: pd.DataFrame) -> float:
    """Training-period 99th percentile of the quantity target."""
    return float(np.quantile(train["target_quantity"].to_numpy(), fm.CAP_QUANTILE))


def fit_direct(train: pd.DataFrame, cap: float):
    """Fit the quantity model (capped target, L1) and the price change model (L1)."""
    quantity_model = rf.build_lightgbm(objective="l1")
    quantity_model.fit(
        train[fm.FEATURE_COLUMNS],
        np.minimum(train["target_quantity"].to_numpy(), cap),
    )
    priced = train.loc[train["target_price"].notna() & train["last_observed_price"].notna()]
    price_model = rf.build_lightgbm(objective="l1")
    price_model.fit(
        priced[fm.FEATURE_COLUMNS],
        (priced["target_price"] - priced["last_observed_price"]).to_numpy(),
    )
    return quantity_model, price_model


def predict_quantity(model, rows: pd.DataFrame) -> np.ndarray:
    """Non-negative quantity forecasts."""
    return np.clip(model.predict(rows[fm.FEATURE_COLUMNS]), 0, None)


def predict_price(model, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Routed price, ungated model price, and the routing method label per row.

    Routing: pairs with at least PRICE_MIN_SOLD_MONTHS sold months before the
    cutoff get last observed price plus the predicted change. All others keep
    the last observed price.
    """
    base = rows["last_observed_price"].to_numpy(dtype=float)
    base_filled = np.nan_to_num(base, nan=0.0)
    change = model.predict(rows[fm.FEATURE_COLUMNS])
    model_price = np.clip(base_filled + change, 0, None)

    gated = (
        (rows["cumulative_sold_months"].to_numpy() >= PRICE_MIN_SOLD_MONTHS)
        & ~np.isnan(base)
    )
    routed = np.where(gated, model_price, base)
    method = np.where(
        gated,
        PRICE_METHOD_MODEL,
        np.where(~np.isnan(base), PRICE_METHOD_BASELINE, PRICE_METHOD_NONE),
    )
    return routed, model_price, method


def backtest(rows_by_horizon: dict[int, pd.DataFrame], month_index: list[str]) -> pd.DataFrame:
    """Score every horizon on every fold, against baselines, on common rows.

    Quantity common subset: rows with both a last value and a 3-month mean.
    Price subset: sold test rows with a last observed price.
    """
    results: list[dict] = []
    for fold in fm.FOLDS:
        for horizon in HORIZONS:
            train, test = split_rows(rows_by_horizon[horizon], month_index, fold)
            cap = direct_cap(train)
            quantity_model, price_model = fit_direct(train, cap)

            actual = test["target_quantity"].to_numpy(dtype=float)
            common = (test["lag_qty_1"].notna() & test["roll_mean_qty_3"].notna()).to_numpy()
            candidates = {
                QUANTITY_MODEL: predict_quantity(quantity_model, test),
                "last_value": test["lag_qty_1"].fillna(0).to_numpy(dtype=float),
                "rolling_mean_3": test["roll_mean_qty_3"].fillna(0).to_numpy(dtype=float),
            }
            for name, values in candidates.items():
                results.append({
                    "fold": fold["name"], "horizon": horizon, "target": "quantity",
                    "model": name, "subset": "common_quantity",
                    **fm.score(actual[common], values[common]),
                })

            routed, ungated, _ = predict_price(price_model, test)
            actual_price = test["target_price"].to_numpy(dtype=float)
            priced = (test["target_price"].notna() & test["last_observed_price"].notna()).to_numpy()
            price_candidates = {
                "model_routed": routed,
                "model_ungated": ungated,
                PRICE_METHOD_BASELINE: test["last_observed_price"].fillna(0).to_numpy(dtype=float),
            }
            for name, values in price_candidates.items():
                results.append({
                    "fold": fold["name"], "horizon": horizon, "target": "price",
                    "model": name, "subset": "priced_rows",
                    **fm.score(actual_price[priced], values[priced]),
                })
    return pd.DataFrame(results)


def summarise_backtest(results: pd.DataFrame) -> pd.DataFrame:
    """Mean across folds for each horizon, target, subset and model."""
    value_columns = ["mae", "rmse", "wape_percent"]
    summary = results.groupby(["target", "subset", "horizon", "model"])[value_columns].mean().round(4)
    return summary.reset_index()


def train_final(rows: pd.DataFrame):
    """Fit both direct models on all available rows for one horizon."""
    cap = direct_cap(rows)
    quantity_model, price_model = fit_direct(rows, cap)
    return quantity_model, price_model, cap
