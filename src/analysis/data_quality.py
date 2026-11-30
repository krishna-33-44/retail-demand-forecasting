"""Stage 1 data quality checks for the UCI Online Retail II dataset.

Every function is read-only and returns plain Python values or DataFrames.
Nothing is dropped, renamed or corrected at this stage.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.data.loader import EXPECTED_COLUMNS, SHEET_SOURCE_COLUMN

CANCELLATION_PREFIX = "C"
STANDARD_STOCKCODE_PATTERN = r"^\d{5}[A-Za-z]{0,2}$"
SAMPLE_ROW_LIMIT = 1000
REPORT_TABLE_ROW_LIMIT = 20


def check_expected_columns(sheets: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Return, for each sheet, the expected columns that are missing from it."""
    return {
        sheet_name: [col for col in EXPECTED_COLUMNS if col not in frame.columns]
        for sheet_name, frame in sheets.items()
    }


def build_sheet_overview(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarise each sheet's size and InvoiceDate range."""
    rows = []
    for sheet_name, frame in sheets.items():
        parsed_dates = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
        unparseable = int((parsed_dates.isna() & frame["InvoiceDate"].notna()).sum())
        rows.append(
            {
                "sheet": sheet_name,
                "rows": len(frame),
                "columns": frame.shape[1],
                "invoice_date_min": parsed_dates.min(),
                "invoice_date_max": parsed_dates.max(),
                "unparseable_invoice_dates": unparseable,
            }
        )
    return pd.DataFrame(rows)


def build_schema_summary(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Describe every column of every sheet: dtype, nulls and distinct values."""
    rows = []
    for sheet_name, frame in sheets.items():
        total = len(frame)
        for column in frame.columns:
            null_count = int(frame[column].isna().sum())
            rows.append(
                {
                    "sheet": sheet_name,
                    "column": column,
                    "dtype": str(frame[column].dtype),
                    "null_count": null_count,
                    "null_percent": round(100 * null_count / total, 4) if total else 0.0,
                    "distinct_values": int(frame[column].nunique(dropna=True)),
                }
            )
    return pd.DataFrame(rows)


def build_missing_value_summary(combined: pd.DataFrame) -> pd.DataFrame:
    """Count missing values per column across all sheets combined."""
    missing_counts = combined.isna().sum()
    total = len(combined)
    return pd.DataFrame(
        {
            "column": missing_counts.index,
            "missing_count": missing_counts.values,
            "missing_percent": (missing_counts.values / total * 100).round(4)
            if total
            else 0.0,
        }
    )


def build_monthly_record_counts(combined: pd.DataFrame) -> pd.DataFrame:
    """Count rows per sheet per calendar month, to reveal coverage gaps and overlap."""
    parsed_dates = pd.to_datetime(combined["InvoiceDate"], errors="coerce")
    table = pd.DataFrame(
        {
            SHEET_SOURCE_COLUMN: combined[SHEET_SOURCE_COLUMN],
            "year_month": parsed_dates.dt.to_period("M").astype(str),
            "row": 1,
        }
    )
    return (
        table.groupby([SHEET_SOURCE_COLUMN, "year_month"], as_index=False)["row"]
        .sum()
        .rename(columns={"row": "row_count"})
    )


def analyse_date_range(combined: pd.DataFrame) -> dict:
    """Overall InvoiceDate range and number of distinct calendar months."""
    parsed_dates = pd.to_datetime(combined["InvoiceDate"], errors="coerce")
    return {
        "combined_min_invoice_date": str(parsed_dates.min()),
        "combined_max_invoice_date": str(parsed_dates.max()),
        "distinct_calendar_months": int(parsed_dates.dt.to_period("M").nunique()),
    }


def analyse_duplicates(base: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Find exact duplicate rows (all original columns identical).

    Returns:
        Summary metrics, and a sample of duplicated rows for inspection.
    """
    excess_mask = base.duplicated(keep="first")
    group_mask = base.duplicated(keep=False)
    total = len(base)
    metrics = {
        "exact_duplicate_rows_excess": int(excess_mask.sum()),
        "rows_in_duplicate_groups": int(group_mask.sum()),
        "duplicate_percent_of_rows": round(100 * excess_mask.sum() / total, 4)
        if total
        else 0.0,
    }
    sample = base.loc[group_mask].head(SAMPLE_ROW_LIMIT)
    return metrics, sample


def analyse_unique_counts(combined: pd.DataFrame) -> dict:
    """Count distinct entities and rows lacking a Customer ID."""
    total = len(combined)
    missing_customer = int(combined["Customer ID"].isna().sum())
    return {
        "unique_invoices": int(combined["Invoice"].nunique(dropna=True)),
        "unique_stockcodes": int(combined["StockCode"].nunique(dropna=True)),
        "unique_descriptions": int(combined["Description"].nunique(dropna=True)),
        "unique_customers": int(combined["Customer ID"].nunique(dropna=True)),
        "unique_countries": int(combined["Country"].nunique(dropna=True)),
        "unique_stockcode_country_pairs": int(
            combined[["StockCode", "Country"]].drop_duplicates().shape[0]
        ),
        "rows_missing_customer_id": missing_customer,
        "rows_missing_customer_id_percent": round(100 * missing_customer / total, 4)
        if total
        else 0.0,
    }


def analyse_quantity(combined: pd.DataFrame) -> dict:
    """Characterise zero and negative quantities, split by cancellation invoices."""
    quantity = pd.to_numeric(combined["Quantity"], errors="coerce")
    is_cancellation = combined["Invoice"].fillna("").str.startswith(CANCELLATION_PREFIX)
    negative = quantity < 0
    positive = quantity[quantity > 0]
    return {
        "quantity_missing": int(quantity.isna().sum()),
        "quantity_zero_rows": int((quantity == 0).sum()),
        "quantity_negative_rows": int(negative.sum()),
        "quantity_negative_rows_with_C_invoice": int((negative & is_cancellation).sum()),
        "quantity_negative_rows_without_C_invoice": int(
            (negative & ~is_cancellation).sum()
        ),
        "quantity_positive_rows_with_C_invoice": int(
            ((quantity > 0) & is_cancellation).sum()
        ),
        "quantity_min": float(quantity.min()),
        "quantity_max": float(quantity.max()),
        "quantity_positive_median": float(positive.median()),
        "quantity_positive_p99": float(positive.quantile(0.99)),
    }


def analyse_price(combined: pd.DataFrame) -> dict:
    """Characterise zero, negative and missing unit prices."""
    price = pd.to_numeric(combined["Price"], errors="coerce")
    positive = price[price > 0]
    return {
        "price_missing": int(price.isna().sum()),
        "price_zero_rows": int((price == 0).sum()),
        "price_negative_rows": int((price < 0).sum()),
        "price_min": float(price.min()),
        "price_max": float(price.max()),
        "price_positive_median": float(positive.median()),
    }


def analyse_cancellations(combined: pd.DataFrame) -> dict:
    """Summarise invoices whose number starts with 'C' (cancellations or returns)."""
    is_cancellation = combined["Invoice"].fillna("").str.startswith(CANCELLATION_PREFIX)
    quantity = pd.to_numeric(combined["Quantity"], errors="coerce")
    total = len(combined)
    cancellation_rows = int(is_cancellation.sum())
    return {
        "cancellation_rows": cancellation_rows,
        "cancellation_row_percent": round(100 * cancellation_rows / total, 4)
        if total
        else 0.0,
        "cancellation_unique_invoices": int(
            combined.loc[is_cancellation, "Invoice"].nunique()
        ),
        "cancellation_total_quantity": float(quantity[is_cancellation].sum()),
    }


def analyse_stockcodes(combined: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Flag StockCodes that do not follow the usual five-digit product pattern.

    Non-standard codes such as POST, DOT, M or BANK CHARGES are often fees,
    adjustments or administrative entries rather than physical products.

    Returns:
        Summary metrics, and a table of non-standard codes with row counts.
    """
    codes = combined["StockCode"].dropna().astype(str).str.strip()
    is_standard = codes.str.match(STANDARD_STOCKCODE_PATTERN)
    non_standard_codes = (
        codes[~is_standard]
        .value_counts()
        .rename_axis("StockCode")
        .reset_index(name="row_count")
    )
    metrics = {
        "rows_with_non_standard_stockcode": int((~is_standard).sum()),
        "rows_with_non_standard_stockcode_percent": round(
            100 * (~is_standard).sum() / len(combined), 4
        )
        if len(combined)
        else 0.0,
        "unique_non_standard_stockcodes": int(len(non_standard_codes)),
    }
    return metrics, non_standard_codes


def analyse_descriptions(combined: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Find StockCodes that carry more than one product description.

    Descriptions are compared after stripping surrounding whitespace only, so
    the count reflects real text differences rather than formatting noise.

    Returns:
        Summary metrics, and a table of inconsistent StockCodes with examples.
    """
    text_frame = combined[["StockCode", "Description"]].dropna(
        subset=["StockCode", "Description"]
    ).copy()
    text_frame["clean_description"] = text_frame["Description"].str.strip()

    distinct_per_code = text_frame.groupby("StockCode")["clean_description"].nunique()
    inconsistent_codes = distinct_per_code[distinct_per_code > 1].index
    inconsistent_rows = text_frame[text_frame["StockCode"].isin(inconsistent_codes)]

    table = pd.DataFrame({"distinct_descriptions": distinct_per_code[inconsistent_codes]})
    table["example_descriptions"] = inconsistent_rows.groupby("StockCode")[
        "clean_description"
    ].agg(lambda names: " | ".join(sorted(names.unique())[:5]))
    table = table.reset_index().sort_values("distinct_descriptions", ascending=False)

    descriptions = combined["Description"].dropna()
    metrics = {
        "rows_missing_description": int(combined["Description"].isna().sum()),
        "rows_missing_stockcode": int(combined["StockCode"].isna().sum()),
        "descriptions_with_extra_whitespace": int(
            (descriptions != descriptions.str.strip()).sum()
        ),
        "stockcodes_with_multiple_descriptions": int(len(inconsistent_codes)),
        "rows_for_stockcodes_with_multiple_descriptions": int(len(inconsistent_rows)),
    }
    return metrics, table


def analyse_sheet_overlap(sheets: dict[str, pd.DataFrame]) -> dict:
    """Measure how many invoice numbers appear in both sheets.

    The two periods are expected to overlap around late 2010, so shared
    invoice numbers are a key input to the Stage 2 duplicate decision.
    """
    sheet_names = list(sheets)
    if len(sheet_names) < 2:
        return {"note": "Fewer than two sheets; overlap check skipped."}

    first_name, second_name = sheet_names[0], sheet_names[1]
    first_invoices = set(sheets[first_name]["Invoice"].dropna().astype(str))
    second_invoices = set(sheets[second_name]["Invoice"].dropna().astype(str))
    return {
        "sheet_a": first_name,
        "sheet_b": second_name,
        "unique_invoices_sheet_a": len(first_invoices),
        "unique_invoices_sheet_b": len(second_invoices),
        "invoice_numbers_in_both_sheets": len(first_invoices & second_invoices),
    }


def build_report_text(metrics: dict, tables: dict[str, pd.DataFrame]) -> str:
    """Assemble the human-readable Stage 1 report from metrics and tables."""
    lines = [
        "STAGE 1 DATA QUALITY REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 70,
        "",
    ]
    for section_title, section_metrics in metrics.items():
        lines.append(section_title.upper().replace("_", " "))
        lines.append("-" * 70)
        for key, value in section_metrics.items():
            lines.append(f"{key}: {value}")
        lines.append("")

    for table_title, frame in tables.items():
        lines.append(table_title.upper())
        lines.append("-" * 70)
        if frame.empty:
            lines.append("(no rows)")
        else:
            lines.append(frame.head(REPORT_TABLE_ROW_LIMIT).to_string(index=False))
            if len(frame) > REPORT_TABLE_ROW_LIMIT:
                lines.append(
                    f"... {len(frame) - REPORT_TABLE_ROW_LIMIT} more rows in the CSV file"
                )
        lines.append("")
    return "\n".join(lines)
