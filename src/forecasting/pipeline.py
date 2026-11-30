"""Stage 8 pipeline: from the latest data to forecasts for future months.

Steps
-----
1. Classify pairs by recency. A pair is active if it sold in one of the last
   ACTIVE_LOOKBACK_MONTHS complete months. Other pairs are not forecast, and
   each one is listed with its last sale month.
2. Extend the panel for active pairs. Months after a pair's last sale, up to
   the forecast origin, are added as zeros. The data is observed through the
   cutoff, so these months are genuine zeros. A placeholder row for the first
   future month is added so the feature code can compute that month's features.
   The placeholder's quantity is never used as an input.
3. Compute features with the same code as Stage 5, and take the placeholder
   month's rows for active pairs. These are the origin rows.
4. Apply each horizon's direct model to the origin rows.

Known difference from training
------------------------------
Training rows exist only inside a pair's sales span. The forecast extension
adds zeros for active pairs after their last sale. The features describe this
state (months_since_last_sale, sold_share_last_6), but the models never saw
this exact situation in training. Stage 8 backtests should be read with this in mind.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import engineering as fe
from src.forecasting import direct as dr

PANEL_KEYS: list[str] = ["stock_code", "country"]
PLACEHOLDER_OFFSET = 0


def last_sale_table(demand_panel: pd.DataFrame, month_index: list[str]) -> pd.DataFrame:
    """Last sold month for every pair in the demand panel."""
    position = {month: index for index, month in enumerate(month_index)}
    sold = demand_panel.loc[
        demand_panel["observation_status"] == "sold", PANEL_KEYS + ["invoice_month"]
    ].copy()
    sold["month_idx"] = sold["invoice_month"].map(position)
    last = sold.groupby(PANEL_KEYS)["month_idx"].max().reset_index(name="last_idx")
    last["last_month"] = np.array(month_index)[last["last_idx"].to_numpy()]
    return last


def classify_pairs(last: pd.DataFrame, cutoff_idx: int) -> pd.DataFrame:
    """Mark each pair active or inactive, with the reason for any exclusion."""
    months_since_last_sale = cutoff_idx - last["last_idx"]
    active = months_since_last_sale < dr.ACTIVE_LOOKBACK_MONTHS
    classified = last.assign(
        months_since_last_sale=months_since_last_sale,
        status=np.where(active, "active", "inactive"),
        reason=np.where(
            active,
            "",
            f"no sale in the last {dr.ACTIVE_LOOKBACK_MONTHS} complete months",
        ),
    )
    return classified


def extend_panel(
    demand_panel: pd.DataFrame,
    active: pd.DataFrame,
    month_ext: list[str],
    placeholder_idx: int,
) -> pd.DataFrame:
    """Add zero rows for active pairs from their last sale to the placeholder month."""
    extension_rows = []
    for row in active.itertuples(index=False):
        for index in range(row.last_idx + 1, placeholder_idx + 1):
            extension_rows.append((row.stock_code, row.country, month_ext[index]))
    extension = pd.DataFrame(extension_rows, columns=PANEL_KEYS + ["invoice_month"])
    extension["observation_status"] = "extension_zero"
    extension["quantity_sold"] = 0
    extension["revenue_sold"] = 0.0
    extension["transactions"] = 0
    extension["invoices"] = 0
    extension["avg_unit_price"] = np.nan
    extension["return_units"] = 0
    extension["return_revenue"] = 0.0
    extension["net_quantity"] = 0
    extension["net_revenue"] = 0.0

    base = demand_panel.copy()
    base["observation_status"] = base["observation_status"].astype(str)
    combined = pd.concat([base, extension], ignore_index=True, sort=False)
    return combined


def origin_rows(
    panel_extended: pd.DataFrame,
    month_ext: list[str],
    placeholder_idx: int,
    active_keys: pd.DataFrame,
) -> pd.DataFrame:
    """Features at the placeholder month, for active pairs only."""
    table, _ = fe.build_feature_table(panel_extended, month_ext)
    at_origin = table.loc[table["time_index"] == placeholder_idx]
    return at_origin.merge(active_keys[PANEL_KEYS], on=PANEL_KEYS, how="inner").reset_index(drop=True)


def month_label(cutoff: str, horizon: int) -> str:
    """Forecast month for a horizon: cutoff month plus the horizon."""
    return (pd.Period(cutoff, freq="M") + horizon).strftime("%Y-%m")


def make_forecasts(
    origin: pd.DataFrame,
    quantity_models: dict[int, object],
    price_models: dict[int, object],
    cutoff: str,
    quantity_model_name: str,
) -> pd.DataFrame:
    """Forecast every active pair for each horizon, with method labels."""
    frames = []
    for horizon in dr.HORIZONS:
        quantity = dr.predict_quantity(quantity_models[horizon], origin)
        price, _, method = dr.predict_price(price_models[horizon], origin)
        frame = origin[PANEL_KEYS].assign(
            cutoff_month=cutoff,
            forecast_month=month_label(cutoff, horizon),
            horizon=horizon,
            quantity_forecast=np.round(quantity, 2),
            price_forecast=np.round(price, 4),
            price_method=method,
            quantity_model=quantity_model_name,
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values(
        PANEL_KEYS + ["horizon"]
    ).reset_index(drop=True)
