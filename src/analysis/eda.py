"""Stage 3 exploratory data analysis on the cleaned transactions.

Every output is a numerical summary. No charts or dashboards are produced,
as required by the project brief.

Analysis window: partial months are excluded, so month-to-month and
country-to-country comparisons are not distorted by an incomplete final month.
Anomaly checks (largest quantities, highest prices, negative quantities) use
all rows, so no unusual record is hidden by the window.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TEXT_COLUMNS: list[str] = [
    "invoice",
    "stock_code",
    "description",
    "canonical_description",
    "country",
    "invoice_month",
    "source_sheet",
]
BOOL_COLUMNS: list[str] = [
    "is_cancellation",
    "is_return_quantity",
    "is_product",
    "has_customer_id",
    "has_valid_price",
    "is_partial_month",
    "is_sales_row",
    "is_zero_price_return",
    "is_entry_cancel_pair",
    "is_valid_return",
    "is_delayed_cancel_pair",
    "is_demand_sale",
    "is_demand_return",
]
ANALYSIS_PERCENTILES: list[float] = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
MIN_SALES_ROWS_FOR_VARIABILITY = 10
ANOMALY_ROW_LIMIT = 20
ANOMALY_COLUMNS: list[str] = [
    "invoice",
    "stock_code",
    "canonical_description",
    "quantity",
    "unit_price",
    "revenue",
    "country",
    "invoice_date",
    "is_cancellation",
    "is_product",
    "is_partial_month",
]


class EDAError(Exception):
    """Raised when the cleaned dataset is missing or cannot be analysed."""


def load_cleaned_transactions(path: Path) -> pd.DataFrame:
    """Load the Stage 2 cleaned dataset with explicit column types.

    Raises:
        EDAError: If the file does not exist.
    """
    if not path.is_file():
        raise EDAError(f"Cleaned dataset not found: {path}")
    dtypes = (
        {column: str for column in TEXT_COLUMNS}
        | {column: bool for column in BOOL_COLUMNS}
        | {"customer_id": "Int64"}
    )
    return pd.read_csv(
        path,
        dtype=dtypes,
        parse_dates=["invoice_date"],
        encoding="utf-8-sig",
    )


def split_analysis_window(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (complete-month rows, complete-month sales rows)."""
    complete = frame.loc[~frame["is_partial_month"]]
    sales = complete.loc[complete["is_demand_sale"]]
    return complete, sales


def build_overall_summary(
    frame: pd.DataFrame, complete: pd.DataFrame, sales: pd.DataFrame
) -> dict:
    """Headline numbers for the analysis window."""
    sales_units = int(sales["quantity"].sum())
    sales_revenue = float(sales["revenue"].sum())
    return {
        "rows_total": int(len(frame)),
        "rows_partial_month_excluded": int(frame["is_partial_month"].sum()),
        "rows_analysis_window": int(len(complete)),
        "analysis_window_start": str(complete["invoice_date"].min()),
        "analysis_window_end": str(complete["invoice_date"].max()),
        "complete_months_in_window": int(complete["invoice_month"].nunique()),
        "sales_rows": int(len(sales)),
        "sales_units": sales_units,
        "sales_revenue": round(sales_revenue, 2),
        "weighted_average_unit_price": round(sales_revenue / sales_units, 4),
        "distinct_invoices_with_sales": int(sales["invoice"].nunique()),
        "distinct_products_sold": int(sales["stock_code"].nunique()),
        "distinct_countries_sold": int(sales["country"].nunique()),
        "distinct_customers_with_id": int(sales["customer_id"].nunique()),
    }


def build_monthly_trends(complete: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Sales, returns and average price for each complete calendar month."""
    sales_by_month = sales.groupby("invoice_month").agg(
        sales_units=("quantity", "sum"),
        sales_revenue=("revenue", "sum"),
        sales_invoices=("invoice", "nunique"),
        active_products=("stock_code", "nunique"),
        active_countries=("country", "nunique"),
    )
    returns = complete.loc[complete["is_demand_return"]]
    returns_by_month = returns.groupby("invoice_month").agg(
        return_units=("quantity", "sum"),
        return_revenue=("revenue", "sum"),
        return_rows=("quantity", "size"),
    )

    trends = sales_by_month.join(returns_by_month, how="outer").fillna(0)
    trends["return_units"] = -trends["return_units"]
    trends["return_revenue"] = -trends["return_revenue"]

    count_columns = [
        "sales_units",
        "sales_invoices",
        "active_products",
        "active_countries",
        "return_units",
        "return_rows",
    ]
    trends[count_columns] = trends[count_columns].astype("int64")

    sales_units_safe = trends["sales_units"].replace(0, np.nan)
    trends["avg_unit_price"] = (trends["sales_revenue"] / sales_units_safe).round(4)
    trends["return_rate_units"] = (trends["return_units"] / sales_units_safe).round(4)

    return trends.rename_axis("invoice_month").reset_index()


def build_seasonality(trends: pd.DataFrame) -> pd.DataFrame:
    """Average monthly figures by calendar month across the years in the window.

    With a 24-month window, each calendar month appears at most twice, so these
    averages are rough indicators, not stable seasonal estimates.
    """
    by_calendar_month = trends.assign(
        calendar_month=trends["invoice_month"].str[-2:]
    )
    seasonality = by_calendar_month.groupby("calendar_month").agg(
        months_observed=("invoice_month", "nunique"),
        mean_sales_units=("sales_units", "mean"),
        mean_sales_revenue=("sales_revenue", "mean"),
        mean_return_rate_units=("return_rate_units", "mean"),
    )
    return seasonality.round(4).reset_index()


def build_country_performance(sales: pd.DataFrame) -> pd.DataFrame:
    """Sales totals, share and cumulative share for each country, largest first."""
    countries = sales.groupby("country").agg(
        sales_revenue=("revenue", "sum"),
        sales_units=("quantity", "sum"),
        sales_invoices=("invoice", "nunique"),
        distinct_products=("stock_code", "nunique"),
        distinct_customers=("customer_id", "nunique"),
    )
    countries = countries.sort_values("sales_revenue", ascending=False)
    total_revenue = countries["sales_revenue"].sum()
    countries["revenue_share_percent"] = (
        100 * countries["sales_revenue"] / total_revenue
    ).round(4)
    countries["cumulative_revenue_share_percent"] = (
        countries["revenue_share_percent"].cumsum().round(4)
    )
    return countries.reset_index()


def build_country_concentration(country_performance: pd.DataFrame) -> dict:
    """Share of revenue from the largest one, three and five countries."""
    shares = country_performance["revenue_share_percent"].to_numpy()
    return {
        "countries": int(len(shares)),
        "top_1_country_share_percent": round(float(shares[:1].sum()), 4),
        "top_3_countries_share_percent": round(float(shares[:3].sum()), 4),
        "top_5_countries_share_percent": round(float(shares[:5].sum()), 4),
        "united_kingdom_share_percent": round(
            float(
                country_performance.loc[
                    country_performance["country"] == "United Kingdom",
                    "revenue_share_percent",
                ].sum()
            ),
            4,
        ),
    }


def build_product_performance(sales: pd.DataFrame) -> pd.DataFrame:
    """Sales totals and share for each StockCode, largest first."""
    products = sales.groupby("stock_code").agg(
        canonical_description=("canonical_description", "first"),
        sales_revenue=("revenue", "sum"),
        sales_units=("quantity", "sum"),
        sales_invoices=("invoice", "nunique"),
        distinct_countries=("country", "nunique"),
        active_months=("invoice_month", "nunique"),
    )
    products = products.sort_values("sales_revenue", ascending=False)
    total_revenue = products["sales_revenue"].sum()
    products["revenue_share_percent"] = (
        100 * products["sales_revenue"] / total_revenue
    ).round(4)
    products["cumulative_revenue_share_percent"] = (
        products["revenue_share_percent"].cumsum().round(4)
    )
    return products.reset_index()


def build_product_concentration(product_performance: pd.DataFrame) -> dict:
    """Revenue concentration across products (Pareto-style summary)."""
    revenue = product_performance["sales_revenue"].to_numpy()
    cumulative = np.cumsum(revenue) / revenue.sum()
    count = len(revenue)

    result: dict = {"products": int(count)}
    for fraction in (0.01, 0.05, 0.10, 0.20):
        top_count = max(1, int(np.ceil(count * fraction)))
        label = int(fraction * 100)
        result[f"top_{label}_percent_of_products_revenue_share"] = round(
            float(cumulative[top_count - 1]), 4
        )
    for target in (0.5, 0.8):
        products_needed = int(np.searchsorted(cumulative, target)) + 1
        result[f"products_for_{int(target * 100)}_percent_revenue"] = products_needed
    return result


def build_product_country_activity(sales: pd.DataFrame) -> pd.DataFrame:
    """One row per product-country pair that has any sales in the window.

    Pairs with no sales at all in the window do not appear here. Stage 4 must
    handle them separately from pairs with genuine zero demand.
    """
    pairs = sales.groupby(["stock_code", "country"]).agg(
        active_months=("invoice_month", "nunique"),
        sales_units=("quantity", "sum"),
        sales_revenue=("revenue", "sum"),
    )
    return pairs.reset_index()


def build_activity_distribution(pairs: pd.DataFrame) -> pd.DataFrame:
    """How many product-country pairs were active in exactly N months."""
    counts = pairs["active_months"].value_counts().sort_index()
    table = counts.rename_axis("active_months").reset_index(name="pair_count")
    table["share_of_pairs_percent"] = (
        100 * table["pair_count"] / table["pair_count"].sum()
    ).round(4)
    table["cumulative_share_of_pairs_percent"] = (
        table["share_of_pairs_percent"].cumsum().round(4)
    )
    return table


def build_activity_statistics(pairs: pd.DataFrame) -> dict:
    """Sparsity summary: how much history product-country pairs have."""
    total_revenue = pairs["sales_revenue"].sum()
    total_pairs = len(pairs)

    def share_of_pairs(mask: pd.Series) -> float:
        return round(100 * float(mask.sum()) / total_pairs, 4) if total_pairs else 0.0

    def revenue_share(mask: pd.Series) -> float:
        return round(100 * float(pairs.loc[mask, "sales_revenue"].sum()) / total_revenue, 4)

    long_history = pairs["active_months"] >= 12
    short_history = pairs["active_months"] < 3
    return {
        "product_country_pairs_with_sales": int(total_pairs),
        "median_active_months_per_pair": float(pairs["active_months"].median()),
        "pairs_active_1_month_percent": share_of_pairs(pairs["active_months"] == 1),
        "pairs_active_under_3_months_percent": share_of_pairs(short_history),
        "pairs_active_12_plus_months_percent": share_of_pairs(long_history),
        "revenue_share_from_pairs_12_plus_months_percent": revenue_share(long_history),
        "revenue_share_from_pairs_under_3_months_percent": revenue_share(short_history),
    }


def describe_series_collection(series_by_label: dict[str, pd.Series]) -> pd.DataFrame:
    """Describe several numeric series side by side, including skewness."""
    columns: dict[str, pd.Series] = {}
    for label, series in series_by_label.items():
        described = series.describe(percentiles=ANALYSIS_PERCENTILES)
        described["skewness"] = series.skew()
        columns[label] = described
    return pd.DataFrame(columns).rename_axis("statistic").reset_index()


def build_price_variability(sales: pd.DataFrame) -> pd.DataFrame:
    """Within-product price spread, for products with enough sales rows.

    The coefficient of variation (standard deviation divided by mean) compares
    spread across products with different price levels.
    """
    grouped = sales.groupby("stock_code")["unit_price"]
    table = pd.DataFrame(
        {
            "sales_rows": grouped.size(),
            "median_price": grouped.median(),
            "mean_price": grouped.mean(),
            "std_price": grouped.std(),
            "p10_price": grouped.quantile(0.10),
            "p90_price": grouped.quantile(0.90),
        }
    )
    table = table.loc[table["sales_rows"] >= MIN_SALES_ROWS_FOR_VARIABILITY].copy()
    table["coefficient_of_variation"] = (table["std_price"] / table["mean_price"]).round(4)
    names = sales.groupby("stock_code")["canonical_description"].first()
    table["canonical_description"] = table.index.map(names)
    table = table.round(4).sort_values("coefficient_of_variation", ascending=False)
    return table.rename_axis("stock_code").reset_index()


def build_price_variability_statistics(price_variability: pd.DataFrame) -> dict:
    """Summary of how much prices vary within products."""
    cv = price_variability["coefficient_of_variation"].dropna()
    return {
        "products_with_enough_sales_for_variability": int(len(cv)),
        "median_coefficient_of_variation": round(float(cv.median()), 4),
        "p75_coefficient_of_variation": round(float(cv.quantile(0.75)), 4),
        "p90_coefficient_of_variation": round(float(cv.quantile(0.90)), 4),
    }


def build_distributions(complete: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Distribution table for sales quantity, sales unit price and returned quantity."""
    returned_quantity = complete.loc[complete["is_demand_return"], "quantity"].abs()
    return describe_series_collection(
        {
            "sales_quantity": sales["quantity"],
            "sales_unit_price": sales["unit_price"],
            "returned_quantity_absolute": returned_quantity,
        }
    )


def build_returns_summary(complete: pd.DataFrame, sales: pd.DataFrame) -> dict:
    """Returns and cancellations, split into 'C' invoices and other negative-quantity rows."""
    returns = complete.loc[complete["is_demand_return"]]
    cancellations = returns.loc[returns["is_cancellation"]]
    other_negatives = returns.loc[~returns["is_cancellation"]]
    zero_price_returns = complete.loc[complete["is_zero_price_return"]]

    sales_units = float(sales["quantity"].sum())
    sales_revenue = float(sales["revenue"].sum())
    return_units = -float(returns["quantity"].sum())
    return_revenue = -float(returns["revenue"].sum())

    return {
        "zero_price_return_rows_excluded": int(len(zero_price_returns)),
        "zero_price_return_units_excluded": -int(zero_price_returns["quantity"].sum()),
        "return_rows_in_window": int(len(returns)),
        "cancellation_rows_in_window": int(len(cancellations)),
        "other_negative_quantity_rows_in_window": int(len(other_negatives)),
        "return_units_total": int(return_units),
        "return_units_cancellations": int(-cancellations["quantity"].sum()),
        "return_units_other_negatives": int(-other_negatives["quantity"].sum()),
        "return_revenue_total": round(return_revenue, 2),
        "return_units_as_percent_of_sales_units": round(100 * return_units / sales_units, 4),
        "return_revenue_as_percent_of_sales_revenue": round(
            100 * return_revenue / sales_revenue, 4
        ),
    }


def build_negative_quantity_codes(frame: pd.DataFrame) -> pd.DataFrame:
    """StockCodes behind negative-quantity rows that are not 'C' invoices.

    These rows are probably stock adjustments. Uses all rows, not only the
    analysis window, so no adjustment is hidden.
    """
    rows = frame.loc[frame["is_return_quantity"] & ~frame["is_cancellation"]]
    table = rows.groupby("stock_code").agg(
        canonical_description=("canonical_description", "first"),
        rows=("quantity", "size"),
        units=("quantity", "sum"),
        revenue=("revenue", "sum"),
        is_product=("is_product", "first"),
    )
    table = table.sort_values("rows", ascending=False).round(2)
    return table.rename_axis("stock_code").reset_index()


def build_largest_rows(frame: pd.DataFrame, column: str, limit: int) -> pd.DataFrame:
    """Rows with the largest absolute value in `column`, for manual inspection."""
    ranked = frame.assign(_absolute_value=frame[column].abs())
    largest = ranked.nlargest(limit, "_absolute_value")
    return largest[ANOMALY_COLUMNS].reset_index(drop=True)
