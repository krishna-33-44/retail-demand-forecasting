"""Stage 7b: refinements after the first evaluation.

Changes from Stage 7
--------------------
1. Baselines are part of model selection, not reported beside it.
2. Quantity learners use objectives that match the error metrics better than
   squared error: L1 (median-type predictions, matches MAE) and Tweedie
   (suited to skewed non-negative counts, with zeros).
3. Price learners predict the change from the last observed price, rather
   than the raw price. Predictions are last price plus the predicted change.
4. Results are broken down by sales history before each forecast month,
   using cumulative_sold_months. This is known at forecast time.

Folds, features, the quantity cap and the common evaluation subset are the
same as Stage 7, so the results can be compared directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.models import forecasting as fm

RANDOM_STATE = fm.RANDOM_STATE

QUANTITY_LEARNERS: dict[str, dict] = {
    "lightgbm_l2": {"objective": "regression"},
    "lightgbm_l1": {"objective": "l1"},
    "lightgbm_tweedie": {"objective": "tweedie", "tweedie_variance_power": 1.5},
}
PRICE_LEARNERS: list[str] = ["lightgbm_l2", "lightgbm_l1", "random_forest"]
QUANTITY_BASELINES: list[str] = ["seasonal_naive", "last_value", "rolling_mean_3"]
PRICE_BASELINE = "last_observed_price"
HISTORY_BINS = [-1, 0, 2, 11, np.inf]
HISTORY_LABELS = ["0 sold months", "1-2 sold months", "3-11 sold months", "12+ sold months"]


def build_lightgbm(**overrides) -> LGBMRegressor:
    """LightGBM with the Stage 7 settings, plus any objective overrides."""
    parameters = dict(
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
    parameters.update(overrides)
    return LGBMRegressor(**parameters)


def build_price_learner(name: str):
    """Return a fresh price learner by name."""
    if name == "lightgbm_l2":
        return build_lightgbm()
    if name == "lightgbm_l1":
        return build_lightgbm(objective="l1")
    if name == "random_forest":
        return fm.build_models()["random_forest"]
    raise ValueError(f"Unknown price learner: {name}")


def predict_quantity(train: pd.DataFrame, test: pd.DataFrame, cap: float) -> dict[str, np.ndarray]:
    """Train each quantity learner on the capped target and predict the test rows."""
    capped_target = np.minimum(train[fm.TARGET_QUANTITY].to_numpy(), cap)
    predictions: dict[str, np.ndarray] = {}
    for name, overrides in QUANTITY_LEARNERS.items():
        model = build_lightgbm(**overrides)
        model.fit(train[fm.FEATURE_COLUMNS], capped_target)
        predictions[name] = np.clip(model.predict(test[fm.FEATURE_COLUMNS]), 0, None)
    return predictions


def quantity_baselines(test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Simple quantity forecasts already available from the feature table."""
    return {
        "seasonal_naive": test["lag_qty_12"].fillna(0).to_numpy(dtype=float),
        "last_value": test["lag_qty_1"].fillna(0).to_numpy(dtype=float),
        "rolling_mean_3": test["roll_mean_qty_3"].fillna(0).to_numpy(dtype=float),
    }


def predict_price_change(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Learn the change from the last observed price and add it back.

    Training uses priced rows that also have a last observed price, so the
    learners always see a defined baseline.
    """
    usable = train.loc[
        train[fm.TARGET_PRICE].notna() & train[PRICE_BASELINE].notna()
    ]
    change = (usable[fm.TARGET_PRICE] - usable[PRICE_BASELINE]).to_numpy()
    base = test[PRICE_BASELINE].fillna(0).to_numpy(dtype=float)

    predictions: dict[str, np.ndarray] = {}
    for name in PRICE_LEARNERS:
        model = build_price_learner(name)
        model.fit(usable[fm.FEATURE_COLUMNS], change)
        predictions[f"{name}_change"] = np.clip(base + model.predict(test[fm.FEATURE_COLUMNS]), 0, None)
    return predictions


def history_bucket(cumulative_sold_months: pd.Series) -> pd.Series:
    """Group rows by sales history before the forecast month. Known at forecast time."""
    return pd.cut(
        cumulative_sold_months,
        bins=HISTORY_BINS,
        labels=HISTORY_LABELS,
    ).astype(str)


def bucket_breakdown(frame: pd.DataFrame, actual_column: str, candidate_columns: list[str]) -> pd.DataFrame:
    """MAE and WAPE for each candidate within each history bucket."""
    rows = []
    for bucket, group in frame.groupby("history_bucket"):
        actual = group[actual_column].to_numpy(dtype=float)
        total = float(np.abs(actual).sum())
        for candidate in candidate_columns:
            error = np.abs(group[candidate].to_numpy(dtype=float) - actual)
            rows.append(
                {
                    "history_bucket": bucket,
                    "candidate": candidate,
                    "n_rows": int(len(group)),
                    "mae": round(float(error.mean()), 4),
                    "wape_percent": round(100 * float(error.sum()) / total, 4) if total else np.nan,
                }
            )
    return pd.DataFrame(rows)
