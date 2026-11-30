"""Inspect the September 2010 return spike before Stage 4.

Run from the project root in PowerShell:
    py -3.13 scripts\\inspect_sep_2010_returns.py

Reads:  data\\processed\\cleaned_transactions.csv
Prints: the largest valid return lines in 2010-09, how concentrated they are,
        and how many distinct invoices they come from. Read-only.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
TARGET_MONTH = "2010-09"
TOP_LINES = 20


def main() -> int:
    """Print the September 2010 return lines for manual inspection."""
    import pandas as pd

    if not CLEANED_PATH.is_file():
        print(f"ERROR: cleaned dataset not found: {CLEANED_PATH}")
        return 1

    frame = pd.read_csv(
        CLEANED_PATH,
        encoding="utf-8-sig",
        dtype={"invoice": str, "stock_code": str, "customer_id": "Int64"},
        parse_dates=["invoice_date"],
        low_memory=False,
    )

    returns = frame.loc[(frame["invoice_month"] == TARGET_MONTH) & frame["is_valid_return"]].copy()
    returns["abs_quantity"] = returns["quantity"].abs()
    total_units = int(returns["abs_quantity"].sum())
    top = returns.nlargest(TOP_LINES, "abs_quantity")

    print(f"Valid return lines in {TARGET_MONTH}: {len(returns):,}")
    print(f"Valid return units in {TARGET_MONTH}: {total_units:,}")
    print(f"Distinct invoices: {returns['invoice'].nunique():,}")
    print(f"Distinct countries: {returns['country'].nunique():,}")
    print(
        f"Share of units in the top {TOP_LINES} lines: "
        f"{100 * top['abs_quantity'].sum() / total_units:.1f}%"
    )
    print(f"Lines with a customer ID: {100 * returns['customer_id'].notna().mean():.1f}%")
    print()

    columns = [
        "invoice",
        "stock_code",
        "canonical_description",
        "abs_quantity",
        "unit_price",
        "country",
        "customer_id",
        "invoice_date",
    ]
    print(f"TOP {TOP_LINES} RETURN LINES BY UNITS")
    print("-" * 78)
    print(top[columns].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
