"""Stage 2 cleaning rules for the UCI Online Retail II transactions.

Actions here:

- Exact duplicate rows are removed (decision confirmed by the project owner).
- Entry-then-cancel pairs are flagged and excluded from sales and returns.
  A pair is a sale line and a cancellation line for the same StockCode,
  country and quantity, where the cancellation comes shortly after the sale.
  These are most likely order entry errors, not demand.
- Everything else is kept and marked with a flag column, so later stages can
  include or exclude rows explicitly and every decision stays auditable.
"""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from src.data.loader import SHEET_SOURCE_COLUMN

COLUMN_RENAME: dict[str, str] = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}
KEY_COLUMNS: list[str] = list(COLUMN_RENAME.values())
TEXT_COLUMNS: list[str] = ["invoice", "stock_code", "description", "country"]
CANCELLATION_PREFIX = "C"

# Standard product codes: five digits followed by up to two letters (e.g. 85123A).
PRODUCT_CODE_PATTERN = r"^\d{5}[A-Za-z]{0,2}$"

# A cancellation counts as reversing a sale if it follows the sale within this window.
# Stage 1 examples were reversed after 12 and 16 minutes, so 60 minutes is conservative.
PAIR_WINDOW_MINUTES = 60

# Delayed cancellations: a valid return matched to an earlier sale of the same customer,
# product and quantity, within this many days. Chosen after the delayed-match check.
DELAYED_WINDOW_DAYS = 60

FLAG_COLUMNS: list[str] = [
    "is_cancellation",
    "is_return_quantity",
    "is_zero_price_return",
    "is_entry_cancel_pair",
    "is_valid_return",
    "is_product",
    "has_customer_id",
    "has_valid_price",
    "is_partial_month",
    "is_sales_row",
    "is_delayed_cancel_pair",
    "is_demand_sale",
    "is_demand_return",
]


class CleaningError(Exception):
    """Raised when the data breaks an assumption the cleaning rules depend on."""


def standardise_columns(combined: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case and enforce consistent data types.

    Text is stripped of surrounding whitespace and empty descriptions become
    missing. Numeric and date fields are converted strictly, so an unexpected
    value raises an error instead of being silently changed.

    Raises:
        CleaningError: If expected columns are missing or Customer IDs are not whole numbers.
    """
    missing = [column for column in COLUMN_RENAME if column not in combined.columns]
    if missing:
        raise CleaningError(f"Missing expected columns: {missing}")

    frame = combined.rename(columns=COLUMN_RENAME).copy()

    for column in TEXT_COLUMNS:
        frame[column] = frame[column].str.strip()
    frame["description"] = frame["description"].replace("", np.nan)

    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"], errors="raise")
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="raise").astype("int64")
    frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="raise").astype(
        "float64"
    )

    customer_ids = pd.to_numeric(frame["customer_id"], errors="raise")
    if not (customer_ids.dropna() % 1 == 0).all():
        raise CleaningError("Customer ID contains values that are not whole numbers.")
    frame["customer_id"] = customer_ids.astype("Int64")

    return frame


def remove_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicate rows, keeping the first occurrence.

    A row is a duplicate only when all eight standardised business columns match.
    The source sheet is not part of the comparison. The number of duplicates
    whose copies come from both sheets is recorded for the audit trail.
    """
    excess_mask = frame.duplicated(subset=KEY_COLUMNS, keep="first")

    group_ids = frame.groupby(KEY_COLUMNS, dropna=False, sort=False).ngroup()
    sheets_per_group = frame[SHEET_SOURCE_COLUMN].groupby(group_ids).nunique()
    cross_sheet_group_ids = sheets_per_group.index[sheets_per_group > 1]
    cross_sheet_excess = int((excess_mask & group_ids.isin(cross_sheet_group_ids)).sum())

    cleaned = frame.loc[~excess_mask].copy()
    statistics = {
        "rows_before": int(len(frame)),
        "excess_duplicates_removed": int(excess_mask.sum()),
        "excess_duplicates_removed_cross_sheet": cross_sheet_excess,
        "rows_after": int(len(cleaned)),
    }
    return cleaned, statistics


def add_canonical_descriptions(frame: pd.DataFrame) -> pd.DataFrame:
    """Add one display name per StockCode, chosen as its most frequent description.

    Ties are broken alphabetically. The original description is kept unchanged.
    StockCode remains the only product key.
    """
    named = frame.dropna(subset=["stock_code", "description"])
    counts = (
        named.groupby(["stock_code", "description"])
        .size()
        .reset_index(name="occurrences")
        .sort_values(
            ["stock_code", "occurrences", "description"],
            ascending=[True, False, True],
        )
    )
    canonical = (
        counts.drop_duplicates(subset="stock_code")[["stock_code", "description"]]
        .rename(columns={"description": "canonical_description"})
    )
    return frame.merge(canonical, on="stock_code", how="left")


def detect_partial_months(invoice_dates: pd.Series) -> list[str]:
    """Return the months that the data covers only partially.

    The first month is partial if data starts after the 1st. The last month is
    partial if data ends before the final calendar day.
    """
    first = invoice_dates.min()
    last = invoice_dates.max()
    partial_months: set[str] = set()
    if first.day != 1:
        partial_months.add(first.strftime("%Y-%m"))
    last_day_of_month = calendar.monthrange(last.year, last.month)[1]
    if last.day < last_day_of_month:
        partial_months.add(last.strftime("%Y-%m"))
    return sorted(partial_months)


def product_mask(frame: pd.DataFrame) -> pd.Series:
    """True where the StockCode matches the standard product pattern."""
    return frame["stock_code"].fillna("").str.match(PRODUCT_CODE_PATTERN).astype(bool)


def cancellation_mask(frame: pd.DataFrame) -> pd.Series:
    """True where the invoice number starts with 'C'."""
    return frame["invoice"].fillna("").str.startswith(CANCELLATION_PREFIX)


def identify_entry_cancel_pairs(frame: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Find cancellation lines that reverse an earlier sale line.

    Matching rule, applied to product lines only:
        - same StockCode, same country, same absolute quantity;
        - the cancellation occurs 0 to PAIR_WINDOW_MINUTES after the sale;
        - each line is used at most once, and the smallest time gap is matched first.

    Customer ID is not required to match, because it is often missing on entry errors.

    Returns:
        A boolean Series aligned with frame.index (True for both lines in a matched
        pair), and statistics about the matching for the audit report.
    """
    is_product = product_mask(frame)
    is_cancel_line = cancellation_mask(frame) & (frame["quantity"] < 0) & is_product
    is_sale_line = ~cancellation_mask(frame) & (frame["quantity"] > 0) & is_product

    cancels = (
        frame.loc[is_cancel_line, ["stock_code", "country", "quantity", "invoice_date"]]
        .assign(abs_quantity=lambda data: data["quantity"].abs())
        .drop(columns="quantity")
        .rename(columns={"invoice_date": "cancel_time"})
        .rename_axis("cancel_row_id")
        .reset_index()
    )
    sales = (
        frame.loc[is_sale_line, ["stock_code", "country", "quantity", "invoice_date"]]
        .rename(columns={"quantity": "abs_quantity", "invoice_date": "sale_time"})
        .rename_axis("sale_row_id")
        .reset_index()
    )

    candidates = cancels.merge(
        sales, on=["stock_code", "country", "abs_quantity"], how="inner"
    )
    candidates["gap"] = candidates["cancel_time"] - candidates["sale_time"]
    window = pd.Timedelta(minutes=PAIR_WINDOW_MINUTES)
    candidates = candidates.loc[
        (candidates["gap"] >= pd.Timedelta(0)) & (candidates["gap"] <= window)
    ].sort_values(["gap", "cancel_row_id", "sale_row_id"])
    candidate_count = int(len(candidates))

    used_cancels: set[int] = set()
    used_sales: set[int] = set()
    matched_gaps: list[pd.Timedelta] = []
    for cancel_id, sale_id, gap in zip(
        candidates["cancel_row_id"], candidates["sale_row_id"], candidates["gap"]
    ):
        if cancel_id in used_cancels or sale_id in used_sales:
            continue
        used_cancels.add(cancel_id)
        used_sales.add(sale_id)
        matched_gaps.append(gap)

    flags = pd.Series(False, index=frame.index, name="is_entry_cancel_pair")
    matched_ids = list(used_cancels | used_sales)
    if matched_ids:
        flags.loc[matched_ids] = True

    gap_minutes = [gap.total_seconds() / 60 for gap in matched_gaps]
    statistics = {
        "pair_window_minutes": PAIR_WINDOW_MINUTES,
        "candidate_pairs_in_window_before_matching": candidate_count,
        "pairs_matched": len(matched_gaps),
        "cancellation_lines_in_pairs": len(used_cancels),
        "sales_lines_in_pairs": len(used_sales),
        "median_gap_minutes": round(float(np.median(gap_minutes)), 2) if gap_minutes else None,
        "max_gap_minutes": round(float(max(gap_minutes)), 2) if gap_minutes else None,
        "pairs_within_10_minutes": int(sum(1 for minutes in gap_minutes if minutes <= 10)),
    }
    return flags, statistics


def identify_delayed_pairs(frame: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Find valid returns that reverse an earlier sale, beyond the 60-minute window.

    Applied after the 60-minute pairs are excluded, so only lines still counted as
    sales (is_sales_row) and valid returns (is_valid_return) are candidates.

    Matching rule:
        - same customer ID, same StockCode, same absolute quantity (both lines need a customer ID);
        - the return occurs 0 to DELAYED_WINDOW_DAYS after the sale;
        - each line is used at most once, and the smallest gap is matched first.

    Returns:
        A boolean Series aligned with frame.index (True for both lines of a match),
        and statistics for the audit report.
    """
    window = pd.Timedelta(days=DELAYED_WINDOW_DAYS)
    has_customer = frame["customer_id"].notna()

    returns = (
        frame.loc[
            frame["is_valid_return"] & has_customer,
            ["customer_id", "stock_code", "quantity", "invoice_date"],
        ]
        .assign(abs_quantity=lambda data: data["quantity"].abs())
        .drop(columns="quantity")
        .rename(columns={"invoice_date": "return_time"})
        .rename_axis("return_row_id")
        .reset_index()
    )
    sales = (
        frame.loc[
            frame["is_sales_row"] & has_customer,
            ["customer_id", "stock_code", "quantity", "invoice_date"],
        ]
        .rename(columns={"quantity": "abs_quantity", "invoice_date": "sale_time"})
        .rename_axis("sale_row_id")
        .reset_index()
    )

    candidates = returns.merge(
        sales, on=["customer_id", "stock_code", "abs_quantity"], how="inner"
    )
    candidates["gap"] = candidates["return_time"] - candidates["sale_time"]
    candidates = candidates.loc[
        (candidates["gap"] >= pd.Timedelta(0)) & (candidates["gap"] <= window)
    ].sort_values(["gap", "return_row_id", "sale_row_id"])
    candidate_count = int(len(candidates))

    used_returns: set[int] = set()
    used_sales: set[int] = set()
    kept_positions: list[int] = []
    for position, (return_id, sale_id) in enumerate(
        zip(candidates["return_row_id"], candidates["sale_row_id"])
    ):
        if return_id in used_returns or sale_id in used_sales:
            continue
        used_returns.add(return_id)
        used_sales.add(sale_id)
        kept_positions.append(position)

    matched = candidates.iloc[kept_positions]
    flags = pd.Series(False, index=frame.index, name="is_delayed_cancel_pair")
    matched_ids = list(used_returns | used_sales)
    if matched_ids:
        flags.loc[matched_ids] = True

    gap_days = matched["gap"].dt.total_seconds() / 86400
    statistics = {
        "window_days": DELAYED_WINDOW_DAYS,
        "candidate_pairs_before_matching": candidate_count,
        "pairs_matched": int(len(matched)),
        "return_lines_matched": len(used_returns),
        "sale_lines_matched": len(used_sales),
        "units_matched": int(matched["abs_quantity"].sum()),
        "customers_with_matches": int(matched["customer_id"].nunique()),
        "median_gap_days": round(float(gap_days.median()), 3) if len(matched) else None,
        "share_of_matches_under_1_day_percent": round(
            100 * float((gap_days <= 1).mean()), 2
        ) if len(matched) else None,
        "share_of_matches_30_to_60_days_percent": round(
            100 * float((gap_days > 30).mean()), 2
        ) if len(matched) else None,
        "share_of_matches_with_quantity_12_or_less_percent": round(
            100 * float((matched["abs_quantity"] <= 12).mean()), 2
        ) if len(matched) else None,
    }
    return flags, statistics


def add_demand_flags(frame: pd.DataFrame, delayed_flags: pd.Series) -> pd.DataFrame:
    """Add the delayed-cancellation flag and the demand definitions used for forecasting.

    is_demand_sale:   a sales row not reversed by a delayed cancellation.
    is_demand_return: a valid return not part of a delayed match.

    The 60-minute pair rule is already applied inside is_sales_row and is_valid_return,
    so the demand definitions exclude both kinds of pair. The forecasting target uses
    these two flags.
    """
    frame = frame.copy()
    frame["is_delayed_cancel_pair"] = (
        delayed_flags.reindex(frame.index, fill_value=False).astype(bool)
    )
    frame["is_demand_sale"] = frame["is_sales_row"] & ~frame["is_delayed_cancel_pair"]
    frame["is_demand_return"] = frame["is_valid_return"] & ~frame["is_delayed_cancel_pair"]
    return frame


def add_flags_and_derived_columns(
    frame: pd.DataFrame,
    partial_months: list[str],
    entry_cancel_pair_flags: pd.Series,
) -> pd.DataFrame:
    """Add row-level flags and derived columns used by later stages.

    Flags:
        is_cancellation: invoice number starts with "C".
        is_return_quantity: quantity is negative (any invoice).
        is_zero_price_return: negative quantity with a zero or negative price.
        is_entry_cancel_pair: line is part of a matched entry-then-cancel pair.
        is_valid_return: negative quantity, positive price, not part of a pair.
            This is the single definition of returns used by Stage 3 onwards.
        is_product: StockCode matches the standard product pattern.
        has_customer_id: Customer ID is present.
        has_valid_price: unit price is greater than zero.
        is_partial_month: invoice month is in partial_months.
        is_sales_row: product, positive quantity, positive price, not a cancellation,
            not part of a pair. This is the single definition of sales.

    Derived columns:
        invoice_month (YYYY-MM) and revenue (quantity times unit price, net of returns).
    """
    frame = frame.copy()
    frame["invoice_month"] = frame["invoice_date"].dt.strftime("%Y-%m")
    frame["is_cancellation"] = cancellation_mask(frame)
    frame["is_return_quantity"] = frame["quantity"] < 0
    frame["is_product"] = product_mask(frame)
    frame["has_customer_id"] = frame["customer_id"].notna()
    frame["has_valid_price"] = frame["unit_price"] > 0
    frame["is_zero_price_return"] = frame["is_return_quantity"] & ~frame["has_valid_price"]
    frame["is_entry_cancel_pair"] = (
        entry_cancel_pair_flags.reindex(frame.index, fill_value=False).astype(bool)
    )
    frame["is_valid_return"] = (
        frame["is_return_quantity"]
        & frame["has_valid_price"]
        & ~frame["is_entry_cancel_pair"]
    )
    frame["is_partial_month"] = frame["invoice_month"].isin(partial_months)
    frame["is_sales_row"] = (
        frame["is_product"]
        & (frame["quantity"] > 0)
        & frame["has_valid_price"]
        & ~frame["is_cancellation"]
        & ~frame["is_entry_cancel_pair"]
    )
    frame["revenue"] = frame["quantity"] * frame["unit_price"]
    return frame


def summarise_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Count how many rows carry each flag, so each decision's impact is visible."""
    total = len(frame)
    rows = []
    for column in FLAG_COLUMNS:
        true_count = int(frame[column].sum())
        rows.append(
            {
                "flag": column,
                "true_rows": true_count,
                "true_percent": round(100 * true_count / total, 4) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def validate_cleaned(frame: pd.DataFrame) -> None:
    """Check the guarantees that Stage 3 and later stages rely on.

    Raises:
        CleaningError: If duplicates remain, dates are missing, or the sales and
        return definitions overlap with pairs, non-products or invalid prices.
    """
    if frame.duplicated(subset=KEY_COLUMNS).any():
        raise CleaningError("Exact duplicates remain after cleaning.")
    if frame["invoice_date"].isna().any():
        raise CleaningError("Missing invoice dates remain after cleaning.")
    if (frame["is_sales_row"] & ~frame["is_product"]).any():
        raise CleaningError("A sales row has a non-product StockCode.")
    if (frame["is_sales_row"] & ~frame["has_valid_price"]).any():
        raise CleaningError("A sales row has a non-positive price.")
    if (frame["is_sales_row"] & frame["is_entry_cancel_pair"]).any():
        raise CleaningError("A pair line is still counted as a sale.")
    if (frame["is_valid_return"] & frame["is_entry_cancel_pair"]).any():
        raise CleaningError("A pair line is still counted as a valid return.")
    if (frame["is_valid_return"] & ~frame["has_valid_price"]).any():
        raise CleaningError("A zero-price line is counted as a valid return.")
    if "is_demand_sale" in frame.columns:
        if (frame["is_demand_sale"] & frame["is_delayed_cancel_pair"]).any():
            raise CleaningError("A delayed-pair line is counted as demand sale.")
        if (frame["is_demand_return"] & frame["is_delayed_cancel_pair"]).any():
            raise CleaningError("A delayed-pair line is counted as demand return.")
