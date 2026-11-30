"""Stage 4: monthly aggregation of cleaned transactions into a product-country-month panel.

Panel definition
----------------
Grain: StockCode x Country x calendar month, complete months only.

Each pair is observed from its first to its last month with a sale in the window:

    sold              the pair had sales that month
    zero_within_span  no sales that month, but the month lies between the pair's
                      first and last sale, so zero demand is a genuine observation
    (outside span)    before the first sale or after the last sale. These months are
                      NOT included, because the product may not have been on sale.

Price is observed only in sold months. In zero months it is left missing rather
than carried forward, so later stages choose the price rule explicitly.

Two panels are built with identical rules:

    demand    uses is_demand_sale and is_demand_return (primary, for forecasting)
    all_sales uses is_sales_row and is_valid_return (sensitivity, keeps delayed matches)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PANEL_KEYS: list[str] = ["stock_code", "country"]
PANEL_GRAIN: list[str] = PANEL_KEYS + ["invoice_month"]


class AggregationError(Exception):
    """Raised when the panel fails a reconciliation or structural check."""


def build_month_index(complete: pd.DataFrame) -> list[str]:
    """Sorted list of the complete calendar months in the analysis window."""
    return sorted(complete["invoice_month"].unique())


def aggregate_sales(sales: pd.DataFrame) -> pd.DataFrame:
    """Total quantity, revenue, transactions and invoices per pair and month."""
    return (
        sales.groupby(PANEL_GRAIN)
        .agg(
            quantity_sold=("quantity", "sum"),
            revenue_sold=("revenue", "sum"),
            transactions=("quantity", "size"),
            invoices=("invoice", "nunique"),
        )
        .reset_index()
    )


def aggregate_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """Return units and value per pair and month, as positive numbers."""
    grouped = (
        returns.groupby(PANEL_GRAIN)
        .agg(return_units=("quantity", "sum"), return_revenue=("revenue", "sum"))
        .reset_index()
    )
    grouped["return_units"] = -grouped["return_units"]
    grouped["return_revenue"] = -grouped["return_revenue"]
    return grouped


def build_spans(sales_monthly: pd.DataFrame, month_index: list[str]) -> pd.DataFrame:
    """First and last month position with a sale, for each product-country pair."""
    position = {month: index for index, month in enumerate(month_index)}
    with_position = sales_monthly.assign(
        month_idx=sales_monthly["invoice_month"].map(position)
    )
    if with_position["month_idx"].isna().any():
        raise AggregationError("A sale falls outside the complete-month index.")
    return (
        with_position.groupby(PANEL_KEYS)
        .agg(first_idx=("month_idx", "min"), last_idx=("month_idx", "max"))
        .reset_index()
    )


def expand_spans(spans: pd.DataFrame) -> pd.DataFrame:
    """One row per pair per month from its first to its last sale month, inclusive."""
    lengths = (spans["last_idx"] - spans["first_idx"] + 1).to_numpy()
    repeated = spans.loc[spans.index.repeat(lengths)].reset_index(drop=True)
    offsets = np.concatenate([np.arange(length) for length in lengths])
    repeated["month_idx"] = repeated["first_idx"].to_numpy() + offsets
    return repeated


def build_panel(
    sales: pd.DataFrame,
    returns: pd.DataFrame,
    month_index: list[str],
) -> tuple[pd.DataFrame, dict]:
    """Build a panel from sales and returns, using the span rules described above.

    Returns:
        The panel DataFrame, and a dictionary of audit statistics.
    """
    sales_monthly = aggregate_sales(sales)
    returns_monthly = aggregate_returns(returns)
    spans = build_spans(sales_monthly, month_index)

    grid = expand_spans(spans)
    month_array = np.array(month_index)
    grid["invoice_month"] = month_array[grid["month_idx"].to_numpy()]

    panel = grid.merge(sales_monthly, on=PANEL_GRAIN, how="left").merge(
        returns_monthly, on=PANEL_GRAIN, how="left"
    )
    for column in ["quantity_sold", "revenue_sold", "transactions", "invoices",
                   "return_units", "return_revenue"]:
        panel[column] = panel[column].fillna(0)
    for column in ["quantity_sold", "transactions", "invoices", "return_units"]:
        panel[column] = panel[column].astype("int64")

    sold = panel["quantity_sold"] > 0
    panel["observation_status"] = np.where(sold, "sold", "zero_within_span")
    panel["avg_unit_price"] = (
        panel["revenue_sold"] / panel["quantity_sold"].replace(0, np.nan)
    ).round(4)
    panel["net_quantity"] = panel["quantity_sold"] - panel["return_units"]
    panel["net_revenue"] = (panel["revenue_sold"] - panel["return_revenue"]).round(2)
    panel["pair_first_month"] = month_array[panel["first_idx"].to_numpy()]
    panel["pair_last_month"] = month_array[panel["last_idx"].to_numpy()]

    panel = panel[
        PANEL_KEYS
        + [
            "invoice_month",
            "observation_status",
            "quantity_sold",
            "revenue_sold",
            "transactions",
            "invoices",
            "avg_unit_price",
            "return_units",
            "return_revenue",
            "net_quantity",
            "net_revenue",
            "pair_first_month",
            "pair_last_month",
        ]
    ].sort_values(PANEL_GRAIN).reset_index(drop=True)

    statistics = _panel_statistics(panel, sales_monthly, returns_monthly, spans, month_index)
    return panel, statistics


def _panel_statistics(
    panel: pd.DataFrame,
    sales_monthly: pd.DataFrame,
    returns_monthly: pd.DataFrame,
    spans: pd.DataFrame,
    month_index: list[str],
) -> dict:
    """Reconciliation and coverage statistics for the audit report."""
    sold_rows = int((panel["observation_status"] == "sold").sum())
    zero_rows = int((panel["observation_status"] == "zero_within_span").sum())

    # Returns that fall outside a pair's sales span are not in the panel.
    position = {month: index for index, month in enumerate(month_index)}
    returns_positioned = returns_monthly.assign(
        month_idx=returns_monthly["invoice_month"].map(position)
    ).merge(spans, on=PANEL_KEYS, how="left")
    outside_mask = (
        returns_positioned["first_idx"].isna()
        | (returns_positioned["month_idx"] < returns_positioned["first_idx"])
        | (returns_positioned["month_idx"] > returns_positioned["last_idx"])
    )
    units_outside = int(returns_positioned.loc[outside_mask, "return_units"].sum())

    span_lengths = panel.groupby(PANEL_KEYS).size()
    return {
        "panel_rows": int(len(panel)),
        "pairs": int(len(spans)),
        "complete_months": len(month_index),
        "sold_rows": sold_rows,
        "zero_within_span_rows": zero_rows,
        "zero_within_span_share_percent": round(100 * zero_rows / len(panel), 2),
        "median_span_months": float(span_lengths.median()),
        "pairs_with_single_span_month": int((span_lengths == 1).sum()),
        "quantity_sold_total": int(panel["quantity_sold"].sum()),
        "revenue_sold_total": round(float(panel["revenue_sold"].sum()), 2),
        "return_units_in_panel": int(panel["return_units"].sum()),
        "return_units_outside_spans_excluded": units_outside,
        "sales_pair_months_in_aggregation": int(len(sales_monthly)),
    }


def build_pair_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per pair: history length and sold share. Used for sparse-pair tiering in Stage 6."""
    working = panel.assign(is_sold=(panel["observation_status"] == "sold").astype("int64"))
    summary = (
        working.groupby(PANEL_KEYS)
        .agg(
            first_month=("invoice_month", "min"),
            last_month=("invoice_month", "max"),
            span_months=("invoice_month", "size"),
            sold_months=("is_sold", "sum"),
            quantity_sold=("quantity_sold", "sum"),
            revenue_sold=("revenue_sold", "sum"),
            return_units=("return_units", "sum"),
        )
        .reset_index()
    )
    summary["zero_months"] = summary["span_months"] - summary["sold_months"]
    summary["sold_share_percent"] = (
        100 * summary["sold_months"] / summary["span_months"]
    ).round(2)
    summary["revenue_sold"] = summary["revenue_sold"].round(2)
    return summary


def validate_panel(panel: pd.DataFrame, sales: pd.DataFrame, returns: pd.DataFrame) -> None:
    """Check the panel against the source rows it was built from.

    Raises:
        AggregationError: If keys are duplicated, a sold row has no sales, or totals
        do not reconcile with the cleaned sales and returns.
    """
    if panel.duplicated(subset=PANEL_GRAIN).any():
        raise AggregationError("Panel keys are not unique at StockCode x Country x month.")
    if (panel.loc[panel["observation_status"] == "sold", "quantity_sold"] <= 0).any():
        raise AggregationError("A 'sold' row has zero quantity.")
    if (panel.loc[panel["observation_status"] == "zero_within_span", "quantity_sold"] != 0).any():
        raise AggregationError("A zero-span row has positive quantity.")

    panel_quantity = int(panel["quantity_sold"].sum())
    source_quantity = int(sales["quantity"].sum())
    if panel_quantity != source_quantity:
        raise AggregationError(
            f"Quantity does not reconcile: panel {panel_quantity:,} vs sales {source_quantity:,}."
        )
    panel_revenue = float(panel["revenue_sold"].sum())
    source_revenue = float(sales["revenue"].sum())
    if abs(panel_revenue - source_revenue) > 1.0:
        raise AggregationError(
            f"Revenue does not reconcile: panel {panel_revenue:,.2f} vs sales {source_revenue:,.2f}."
        )
