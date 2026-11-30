"""Check how many valid returns reverse an earlier sale, beyond the 60-minute pair window.

Matching rule (a read-only check; nothing is removed from the cleaned data):
    - same customer ID, same StockCode, same absolute quantity;
    - the return occurs 0 to WINDOW after the sale;
    - each sale and each return is used at most once, and the smallest gap is matched first.

Run from the project root in PowerShell:
    py -3.13 scripts\\check_delayed_returns.py

Reads:  data\\processed\\cleaned_transactions.csv
Writes: data\\outputs\\stage3\\delayed_return_matches_60d.csv  (matches for the primary window)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "outputs" / "stage3" / "delayed_return_matches_60d.csv"

WINDOWS: dict[str, pd.Timedelta] = {
    "1_hour": pd.Timedelta(hours=1),
    "1_day": pd.Timedelta(days=1),
    "7_days": pd.Timedelta(days=7),
    "60_days": pd.Timedelta(days=60),
}
PRIMARY_WINDOW = "60_days"


def load_inputs(path: Path) -> pd.DataFrame:
    """Load only the columns this check needs."""
    columns = [
        "invoice",
        "stock_code",
        "quantity",
        "invoice_date",
        "customer_id",
        "is_valid_return",
        "is_sales_row",
    ]
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=columns,
        dtype={"invoice": str, "stock_code": str, "customer_id": "Int64"},
        parse_dates=["invoice_date"],
        low_memory=False,
    )


def build_sides(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return valid returns and sales that have a customer ID, ready for matching."""
    base = frame.assign(abs_quantity=frame["quantity"].abs())
    has_customer = base["customer_id"].notna()

    returns = (
        base.loc[base["is_valid_return"] & has_customer,
                 ["customer_id", "stock_code", "abs_quantity", "invoice_date", "invoice"]]
        .rename(columns={"invoice_date": "return_time", "invoice": "return_invoice"})
        .rename_axis("return_row_id")
        .reset_index()
    )
    sales = (
        base.loc[base["is_sales_row"] & has_customer,
                 ["customer_id", "stock_code", "abs_quantity", "invoice_date", "invoice"]]
        .rename(columns={"invoice_date": "sale_time", "invoice": "sale_invoice"})
        .rename_axis("sale_row_id")
        .reset_index()
    )
    return returns, sales


def match_within_window(
    returns: pd.DataFrame, sales: pd.DataFrame, window: pd.Timedelta
) -> pd.DataFrame:
    """Greedy one-to-one matching of returns to earlier sales within the window."""
    candidates = returns.merge(
        sales, on=["customer_id", "stock_code", "abs_quantity"], how="inner"
    )
    candidates["gap"] = candidates["return_time"] - candidates["sale_time"]
    candidates = candidates.loc[
        (candidates["gap"] >= pd.Timedelta(0)) & (candidates["gap"] <= window)
    ].sort_values(["gap", "return_row_id", "sale_row_id"])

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

    return candidates.iloc[kept_positions].reset_index(drop=True)


def main() -> int:
    """Run the check for every window and report the results."""
    if not CLEANED_PATH.is_file():
        print(f"ERROR: cleaned dataset not found: {CLEANED_PATH}")
        return 1

    print("Loading cleaned dataset (this takes a minute)...")
    frame = load_inputs(CLEANED_PATH)
    returns, sales = build_sides(frame)

    valid_returns = frame.loc[frame["is_valid_return"]]
    valid_units = int(valid_returns["quantity"].abs().sum())
    no_customer = valid_returns.loc[valid_returns["customer_id"].isna()]
    no_customer_units = int(no_customer["quantity"].abs().sum())

    print(f"Valid return lines: {len(valid_returns):,} ({valid_units:,} units)")
    print(
        f"Valid return lines without a customer ID (cannot be matched): "
        f"{len(no_customer):,} ({no_customer_units:,} units)"
    )
    print()
    print(f"{'window':<10} {'matched_lines':>14} {'matched_units':>14} {'share_of_return_units_%':>24}")
    print("-" * 66)

    primary_matches = None
    for name, window in WINDOWS.items():
        matches = match_within_window(returns, sales, window)
        matched_units = int(matches["abs_quantity"].sum()) if len(matches) else 0
        share = 100 * matched_units / valid_units if valid_units else 0.0
        print(f"{name:<10} {len(matches):>14,} {matched_units:>14,} {share:>24.2f}")
        if name == PRIMARY_WINDOW:
            primary_matches = matches

    if primary_matches is not None and len(primary_matches):
        output = primary_matches.assign(
            gap_days=(primary_matches["gap"].dt.total_seconds() / 86400).round(3)
        )[
            ["return_invoice", "sale_invoice", "stock_code", "customer_id",
             "abs_quantity", "sale_time", "return_time", "gap_days"]
        ].sort_values("gap_days", ascending=False)
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
        print(f"\nPrimary window ({PRIMARY_WINDOW}) matches saved to: {OUTPUT_PATH}")
        print("Largest gaps first:")
        print(output.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
