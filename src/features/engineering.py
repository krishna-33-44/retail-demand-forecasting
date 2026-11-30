"""Stage 5: feature engineering for the product-country-month panel.

No-leakage rule
---------------
Every feature for month t uses only observations from months before t, so it
could have been computed at the end of month t-1. The current month's sales,
price and returns are never used as inputs. Targets are kept separately with
the prefix "y_".

Missing history
---------------
Months before a pair's first sale are unobserved and stay missing, not zero.
Rolling averages use only the observed months in their window (min_periods),
and the sold-share features report how many months were observed.

Implementation
--------------
Each pair is a row and each month a column. Lags are column shifts and rolling
statistics run along the month axis. An independent recomputation on a random
sample checks the result (see verify_no_leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PANEL_KEYS: list[str] = ["stock_code", "country"]
TARGET_COLUMNS: list[str] = ["y_quantity_sold", "y_avg_unit_price"]
LEAKAGE_SAMPLE_SIZE = 2000
LEAKAGE_TOLERANCE = 1e-6


class FeatureError(Exception):
    """Raised when features cannot be built or fail the leakage check."""


def _matrix(work: pd.DataFrame, value: str, n_pairs: int, n_months: int) -> pd.DataFrame:
    """Pairs x months matrix of one panel column. Outside-span months are NaN."""
    pivoted = work.pivot(index="pair_id", columns="month_idx", values=value)
    return pivoted.reindex(index=range(n_pairs), columns=range(n_months))


def _rolling(frame: pd.DataFrame, window: int, how: str, min_periods: int) -> pd.DataFrame:
    """Rolling statistic along the month axis, computed per pair (row)."""
    rolled = frame.T.rolling(window=window, min_periods=min_periods)
    return getattr(rolled, how)().T


def build_feature_table(panel: pd.DataFrame, month_index: list[str]) -> tuple[pd.DataFrame, dict]:
    """Build the feature table from the Stage 4 demand panel.

    Args:
        panel: The Stage 4 primary panel (monthly_panel_demand.csv).
        month_index: The complete months, in order, e.g. "2009-12" to "2011-11".

    Returns:
        One row per in-span pair-month, with features and targets, and audit statistics.
    """
    n_months = len(month_index)
    position = {month: index for index, month in enumerate(month_index)}
    work = panel.assign(month_idx=panel["invoice_month"].map(position))
    if work["month_idx"].isna().any():
        raise FeatureError("A panel month is outside the complete-month index.")
    work["pair_id"] = work.groupby(PANEL_KEYS).ngroup()
    n_pairs = int(work["pair_id"].nunique())

    pair_attributes = (
        work.groupby("pair_id")
        .agg(
            stock_code=("stock_code", "first"),
            country=("country", "first"),
            first_idx=("month_idx", "min"),
        )
        .sort_index()
    )
    countries = sorted(pair_attributes["country"].unique())
    country_codes = pair_attributes["country"].map({c: i for i, c in enumerate(countries)})

    qty = _matrix(work, "quantity_sold", n_pairs, n_months)
    rev = _matrix(work, "revenue_sold", n_pairs, n_months)
    price = _matrix(work, "avg_unit_price", n_pairs, n_months)
    returns = _matrix(work, "return_units", n_pairs, n_months)
    inspan = qty.notna()
    sold = (qty > 0).where(inspan).astype(float)

    features: dict[str, pd.DataFrame] = {}

    # Quantity lags and rolling statistics (shifted so the current month is excluded)
    for lag in (1, 3, 6, 12):
        features[f"lag_qty_{lag}"] = qty.shift(lag, axis=1)
    qty_history = qty.shift(1, axis=1)
    for window in (3, 6, 12):
        features[f"roll_mean_qty_{window}"] = _rolling(qty_history, window, "mean", 1)
        features[f"roll_std_qty_{window}"] = _rolling(qty_history, window, "std", 2)

    # Sold share over recent observed months
    sold_history = sold.shift(1, axis=1)
    features["sold_share_last_6"] = _rolling(sold_history, 6, "mean", 1)
    features["sold_share_last_12"] = _rolling(sold_history, 12, "mean", 1)

    # Sold history: age, recency, and count of earlier sold months
    column_index = np.arange(n_months)
    first_idx = pair_attributes["first_idx"].to_numpy()[:, None]
    features["months_since_first_sale"] = pd.DataFrame(
        column_index[None, :] - first_idx, index=qty.index, columns=qty.columns
    )
    last_sold_position = pd.DataFrame(
        np.where(sold.to_numpy() == 1, column_index[None, :], np.nan),
        index=qty.index,
        columns=qty.columns,
    )
    last_sold_before = last_sold_position.ffill(axis=1).shift(1, axis=1)
    features["months_since_last_sale"] = (
        pd.DataFrame(column_index[None, :].repeat(n_pairs, axis=0),
                     index=qty.index, columns=qty.columns)
        - last_sold_before
    )
    # Count of observed sold months before t. The first month of the data has no earlier
    # observations, so the count is 0 there. Pairs that sold before December 2009 are
    # undercounted, which is why months_since_first_sale is also provided.
    features["cumulative_sold_months"] = (
        sold.fillna(0).cumsum(axis=1).shift(1, axis=1).fillna(0)
    )

    # Revenue, price and returns (previous month and recent history)
    features["lag_revenue_1"] = rev.shift(1, axis=1)
    features["lag_price_1"] = price.shift(1, axis=1)
    features["last_observed_price"] = price.ffill(axis=1).shift(1, axis=1)
    features["roll_mean_price_6"] = _rolling(price.shift(1, axis=1), 6, "mean", 1)
    features["lag_return_units_1"] = returns.shift(1, axis=1)
    features["roll_mean_return_units_3"] = _rolling(returns.shift(1, axis=1), 3, "mean", 1)

    # Product-level demand across all countries (known at the forecast date)
    product_month = (
        work.groupby(["stock_code", "month_idx"])["quantity_sold"]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=range(n_months), fill_value=0)
    )
    product_lag1 = product_month.shift(1, axis=1)
    product_roll3 = _rolling(product_lag1, 3, "mean", 1)
    features["product_qty_lag_1"] = pd.DataFrame(
        product_lag1.reindex(pair_attributes["stock_code"]).to_numpy(),
        index=qty.index, columns=qty.columns,
    )
    features["product_qty_roll_mean_3"] = pd.DataFrame(
        product_roll3.reindex(pair_attributes["stock_code"]).to_numpy(),
        index=qty.index, columns=qty.columns,
    )

    # Flatten to one row per in-span pair-month
    flat_mask = inspan.to_numpy().ravel()
    pair_grid = np.repeat(np.arange(n_pairs), n_months)[flat_mask]
    month_grid = np.tile(column_index, n_pairs)[flat_mask]
    months = np.array(month_index)
    month_of_year = np.array([int(m[5:7]) for m in month_index])[month_grid]
    year = np.array([int(m[:4]) for m in month_index])[month_grid]

    table = pd.DataFrame(
        {
            "pair_id": pair_grid,
            "stock_code": pair_attributes["stock_code"].to_numpy()[pair_grid],
            "country": pair_attributes["country"].to_numpy()[pair_grid],
            "country_code": country_codes.to_numpy()[pair_grid],
            "invoice_month": months[month_grid],
            "time_index": month_grid,
            "month_of_year": month_of_year,
            "quarter": (month_of_year - 1) // 3 + 1,
            "year": year,
            "is_q4": (month_of_year >= 10).astype(int),
        }
    )
    for name, matrix in features.items():
        aligned = matrix.reindex(index=qty.index, columns=qty.columns)
        table[name] = aligned.to_numpy().ravel()[flat_mask]

    table["y_quantity_sold"] = qty.to_numpy().ravel()[flat_mask]
    table["y_avg_unit_price"] = price.to_numpy().ravel()[flat_mask]
    table["observation_status"] = np.where(table["y_quantity_sold"] > 0, "sold", "zero_within_span")
    table = table.sort_values(["pair_id", "time_index"]).reset_index(drop=True)

    feature_names = list(features.keys())
    statistics = {
        "rows": int(len(table)),
        "pairs": n_pairs,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "missing_rate_percent": {
            name: round(100 * float(table[name].isna().mean()), 2) for name in feature_names
        },
        "target_quantity_sold_mean": round(float(table["y_quantity_sold"].mean()), 4),
        "target_avg_unit_price_available_rows": int(table["y_avg_unit_price"].notna().sum()),
    }
    return table, statistics


def verify_no_leakage(table: pd.DataFrame, panel: pd.DataFrame, month_index: list[str]) -> dict:
    """Recompute sampled features directly from the panel and compare them.

    The recomputation is independent of the matrix code. It looks up each month's
    value by (stock_code, country, month) and uses only earlier months.

    Raises:
        FeatureError: If any sampled feature differs from its recomputed value.
    """
    position = {month: index for index, month in enumerate(month_index)}
    lookup = {
        (row.stock_code, row.country, position[row.invoice_month]): float(row.quantity_sold)
        for row in panel.itertuples(index=False)
    }
    sample = table.sample(
        n=min(LEAKAGE_SAMPLE_SIZE, len(table)), random_state=42
    )

    mismatches: dict[str, int] = {
        "lag_qty_3": 0,
        "roll_mean_qty_6": 0,
        "cumulative_sold_months": 0,
        "sold_share_last_6": 0,
    }
    for row in sample.itertuples(index=False):
        key = (row.stock_code, row.country)
        t = int(row.time_index)

        expected_lag3 = lookup.get((*key, t - 3), np.nan)
        if not _close(row.lag_qty_3, expected_lag3):
            mismatches["lag_qty_3"] += 1

        previous = [lookup[(*key, m)] for m in range(max(0, t - 6), t) if (*key, m) in lookup]
        expected_roll6 = float(np.mean(previous)) if previous else np.nan
        if not _close(row.roll_mean_qty_6, expected_roll6):
            mismatches["roll_mean_qty_6"] += 1

        earlier = [m for m in range(t) if (*key, m) in lookup]
        expected_cumulative = float(sum(1 for m in earlier if lookup[(*key, m)] > 0))
        if not _close(row.cumulative_sold_months, expected_cumulative):
            mismatches["cumulative_sold_months"] += 1

        recent = [m for m in range(max(0, t - 6), t) if (*key, m) in lookup]
        expected_share = (
            float(np.mean([lookup[(*key, m)] > 0 for m in recent])) if recent else np.nan
        )
        if not _close(row.sold_share_last_6, expected_share):
            mismatches["sold_share_last_6"] += 1

    total_mismatches = sum(mismatches.values())
    if total_mismatches:
        raise FeatureError(f"Leakage check failed. Mismatches by feature: {mismatches}")
    return {"sample_size": int(len(sample)), "mismatches": mismatches, "passed": True}


def _close(actual: float, expected: float) -> bool:
    """Compare two values where NaN means 'no history'."""
    if pd.isna(actual) and pd.isna(expected):
        return True
    if pd.isna(actual) or pd.isna(expected):
        return False
    return abs(float(actual) - float(expected)) <= LEAKAGE_TOLERANCE
