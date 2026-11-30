"""Stage 6 and 7: baselines, global models, chronological folds and metrics.

Design
------
- One global model per target, trained across all products and countries.
  Product and country identities are not inputs, apart from a country code.
- Chronological folds only. Each fold trains on months up to its cut-off and is
  scored on the months that follow. No random splitting.
- Evaluation is one-step-ahead within each test window. Features for a test month
  use actual values from earlier months, as a monthly refresh would. Multi-month
  horizons are not measured here and are addressed in Stage 8.
- Quantity is trained on a capped target. The cap is the training-period 99th
  percentile. Predictions are scored against raw and capped actuals.
- Price is trained on sold rows only, where a price exists.
- Hyperparameters are fixed. Nothing is tuned on the test folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

TARGET_QUANTITY = "y_quantity_sold"
TARGET_PRICE = "y_avg_unit_price"
RANDOM_STATE = 42
CAP_QUANTILE = 0.99

FEATURE_COLUMNS: list[str] = [
    "lag_qty_1",
    "lag_qty_3",
    "lag_qty_6",
    "lag_qty_12",
    "roll_mean_qty_3",
    "roll_std_qty_3",
    "roll_mean_qty_6",
    "roll_std_qty_6",
    "roll_mean_qty_12",
    "roll_std_qty_12",
    "sold_share_last_6",
    "sold_share_last_12",
    "months_since_first_sale",
    "months_since_last_sale",
    "cumulative_sold_months",
    "lag_revenue_1",
    "lag_price_1",
    "last_observed_price",
    "roll_mean_price_6",
    "lag_return_units_1",
    "roll_mean_return_units_3",
    "product_qty_lag_1",
    "product_qty_roll_mean_3",
    "country_code",
    "month_of_year",
    "quarter",
    "is_q4",
]

# Chronological folds. Each trains on months up to train_end and tests on the next months.
# Fold 3 is the most recent and is the one used for the sensitivity comparison.
FOLDS: list[dict] = [
    {"name": "fold_1", "train_end": "2010-05", "test_start": "2010-06", "test_end": "2010-11"},
    {"name": "fold_2", "train_end": "2010-11", "test_start": "2010-12", "test_end": "2011-05"},
    {"name": "fold_3", "train_end": "2011-05", "test_start": "2011-06", "test_end": "2011-11"},
]


class ModellingError(Exception):
    """Raised when a fold or model cannot be trained or scored."""


def split_by_fold(table: pd.DataFrame, fold: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (training rows, test rows) for one chronological fold."""
    months = table["invoice_month"]
    train = table.loc[months <= fold["train_end"]]
    test = table.loc[(months >= fold["test_start"]) & (months <= fold["test_end"])]
    if train.empty or test.empty:
        raise ModellingError(f"Fold {fold['name']} has an empty training or test set.")
    return train, test


def build_models() -> dict[str, object]:
    """Return the three candidate models with fixed hyperparameters.

    Random Forest is wrapped with a constant imputer, because scikit-learn's
    handling of missing values differs between versions. The gradient-boosting
    models handle missing values natively.
    """
    forest = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=-1.0)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=150,
                    min_samples_leaf=20,
                    max_features=0.5,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    xgboost_model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    lightgbm_model = LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    return {"random_forest": forest, "xgboost": xgboost_model, "lightgbm": lightgbm_model}


def quantity_cap(train: pd.DataFrame) -> float:
    """Training-period 99th percentile of the quantity target. Uses training rows only."""
    return float(np.quantile(train[TARGET_QUANTITY].to_numpy(), CAP_QUANTILE))


def naive_scale(train: pd.DataFrame) -> float:
    """Mean absolute one-month change in training data, used as the MASE scale."""
    usable = train.loc[train["lag_qty_1"].notna()]
    return float(np.mean(np.abs(usable[TARGET_QUANTITY] - usable["lag_qty_1"])))


def score(actual: np.ndarray, predicted: np.ndarray, scale: float | None = None) -> dict:
    """MAE, RMSE, WAPE (percent) and optionally MASE for one set of predictions."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    absolute = np.abs(error)
    total_actual = float(np.abs(actual).sum())
    result = {
        "n_rows": int(len(actual)),
        "mae": round(float(absolute.mean()), 4),
        "rmse": round(float(np.sqrt(np.mean(error ** 2))), 4),
        "wape_percent": round(100 * float(absolute.sum()) / total_actual, 4)
        if total_actual
        else float("nan"),
    }
    if scale is not None and scale > 0:
        result["mase"] = round(result["mae"] / scale, 4)
    return result


def fit_and_predict_quantity(
    train: pd.DataFrame, test: pd.DataFrame, cap: float, models: dict
) -> dict[str, np.ndarray]:
    """Train every quantity model on the capped target and predict the test rows."""
    capped_target = np.minimum(train[TARGET_QUANTITY].to_numpy(), cap)
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        fitted = _clone_and_fit(model, train[FEATURE_COLUMNS], capped_target)
        predictions[name] = np.clip(fitted.predict(test[FEATURE_COLUMNS]), 0, None)
    return predictions


def fit_and_predict_price(
    train: pd.DataFrame, test: pd.DataFrame, models: dict
) -> dict[str, np.ndarray]:
    """Train every price model on sold rows with a price, and predict the sold test rows."""
    train_priced = train.loc[train[TARGET_PRICE].notna()]
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        fitted = _clone_and_fit(
            model, train_priced[FEATURE_COLUMNS], train_priced[TARGET_PRICE].to_numpy()
        )
        predictions[name] = np.clip(fitted.predict(test[FEATURE_COLUMNS]), 0, None)
    return predictions


def _clone_and_fit(model, features: pd.DataFrame, target: np.ndarray):
    """Fit a fresh copy of the model so folds never share fitted state."""
    from sklearn.base import clone

    fitted = clone(model)
    fitted.fit(features, target)
    return fitted
