"""Run Stage 2: combine, standardise and clean the transactions.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage2_cleaning.py

The raw workbook is read only. Outputs:
    data\\processed\\cleaned_transactions.csv        (cleaned dataset for later stages)
    data\\outputs\\stage2\\                          (cleaning log, report, summary, pair audits)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data.loader import (  # noqa: E402
    SHEET_SOURCE_COLUMN,
    DatasetLoadError,
    combine_sheets,
    load_workbook_sheets,
)
from src.preprocessing import cleaning as cl  # noqa: E402

DEFAULT_INPUT_PATH = Path(
    r"C:\Users\FLEX 5 67IN\OneDrive\Desktop\Dashboard\0\online_retail_II.xlsx"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage2"
CLEANED_FILENAME = "cleaned_transactions.csv"

# Invoices reviewed in Stage 3, used as a check that 60-minute matching works.
KNOWN_PAIR_EXAMPLES: list[tuple[str, str]] = [
    ("581483", "C581484"),
    ("541431", "C541433"),
]

AUDIT_COLUMNS: list[str] = [
    "invoice",
    "stock_code",
    "canonical_description",
    "quantity",
    "unit_price",
    "country",
    "customer_id",
    "invoice_date",
    "is_cancellation",
    "is_partial_month",
]

FLAG_RULE_DESCRIPTIONS: dict[str, str] = {
    "is_cancellation": "Invoice starts with C (cancellation or return). Kept.",
    "is_return_quantity": "Quantity is negative, any invoice. Kept.",
    "is_zero_price_return": "Negative quantity with zero or negative price. Kept. Not a valid return.",
    "is_entry_cancel_pair": "Line matched to a 60-minute entry-then-cancel pair. Excluded from sales and returns.",
    "is_valid_return": "Negative quantity, positive price, not a 60-minute pair.",
    "is_product": "StockCode is not a product code. Kept. Excluded from forecasting.",
    "has_customer_id": "Customer ID missing. Kept. Delayed matching needs it.",
    "has_valid_price": "Unit price is zero or negative. Kept. Excluded from price averages.",
    "is_partial_month": "Month only partly covered by the data. Excluded from training targets in Stage 4.",
    "is_sales_row": "Product, positive quantity, positive price, not cancelled, not a 60-minute pair.",
    "is_delayed_cancel_pair": "Line matched to a delayed cancellation (same customer, product, quantity, within 60 days). Excluded from demand.",
    "is_demand_sale": "Sales row not reversed by a delayed cancellation. Basis for the forecasting target.",
    "is_demand_return": "Valid return not part of a delayed match. The return definition used for analysis.",
}


def parse_arguments() -> argparse.Namespace:
    """Read optional command-line arguments."""
    parser = argparse.ArgumentParser(description="Stage 2 data cleaning.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the UCI Online Retail II .xlsx file.",
    )
    return parser.parse_args()


def build_cleaning_log(
    rows_raw: int,
    raw_exact_duplicates: int,
    duplicate_statistics: dict,
    pair_statistics: dict,
    delayed_statistics: dict,
    cleaned: pd.DataFrame,
) -> pd.DataFrame:
    """Build the step-by-step audit log: each rule, rows touched, and the action taken."""
    steps = [
        {"step": "1", "rule": "Combine both sheets", "rows_affected": rows_raw,
         "rows_remaining": rows_raw, "action": "none"},
        {"step": "2", "rule": "Exact duplicates on raw values (should match Stage 1)",
         "rows_affected": raw_exact_duplicates, "rows_remaining": rows_raw,
         "action": "informational"},
        {"step": "3", "rule": "Exact duplicates after whitespace standardisation (removed)",
         "rows_affected": duplicate_statistics["excess_duplicates_removed"],
         "rows_remaining": duplicate_statistics["rows_after"], "action": "dropped"},
        {"step": "3a", "rule": "   of which the duplicated record appears in both sheets",
         "rows_affected": duplicate_statistics["excess_duplicates_removed_cross_sheet"],
         "rows_remaining": None, "action": "included in step 3"},
        {"step": "4", "rule": "60-minute entry-then-cancel pair lines matched",
         "rows_affected": pair_statistics["cancellation_lines_in_pairs"]
         + pair_statistics["sales_lines_in_pairs"],
         "rows_remaining": len(cleaned), "action": "flagged, excluded from sales and returns"},
        {"step": "5", "rule": "Delayed cancellation lines matched (60 days, same customer)",
         "rows_affected": delayed_statistics["return_lines_matched"]
         + delayed_statistics["sale_lines_matched"],
         "rows_remaining": len(cleaned), "action": "flagged, excluded from demand"},
    ]
    for index, flag in enumerate(cl.FLAG_COLUMNS, start=1):
        steps.append(
            {
                "step": f"6.{index}",
                "rule": f"{flag}: {FLAG_RULE_DESCRIPTIONS[flag]}",
                "rows_affected": int(cleaned[flag].sum()),
                "rows_remaining": len(cleaned),
                "action": "flagged",
            }
        )
    return pd.DataFrame(steps)


def check_known_examples(cleaned: pd.DataFrame) -> list[str]:
    """Report whether the invoices reviewed in Stage 3 were matched as 60-minute pairs."""
    lines = []
    for sale_invoice, cancel_invoice in KNOWN_PAIR_EXAMPLES:
        for invoice in (sale_invoice, cancel_invoice):
            rows = cleaned.loc[cleaned["invoice"] == invoice]
            if rows.empty:
                lines.append(f"{invoice}: not found in cleaned data")
            else:
                flagged = bool(rows["is_entry_cancel_pair"].all())
                lines.append(
                    f"{invoice}: is_entry_cancel_pair = {flagged} "
                    f"(rows: {len(rows)}, stock codes: {', '.join(rows['stock_code'].astype(str).unique())})"
                )
    return lines


def build_report_text(
    statistics: dict,
    cleaning_log: pd.DataFrame,
    flag_summary: pd.DataFrame,
    known_example_lines: list[str],
) -> str:
    """Assemble the human-readable Stage 2 cleaning report."""
    pair = statistics["pair_statistics"]
    delayed = statistics["delayed_statistics"]
    lines = [
        "STAGE 2 DATA CLEANING REPORT (UPDATED: DELAYED CANCELLATIONS EXCLUDED FROM DEMAND)",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "DECISIONS",
        "-" * 78,
        "1. Exact duplicate rows are removed. Compared on all eight business columns after",
        "   whitespace is stripped. The first occurrence is kept.",
        "2. Non-product StockCodes are kept, flagged, and excluded from demand.",
        "3. Cancellation and return rows are kept and flagged, never deleted.",
        f"4. 60-minute pairs: a cancellation is paired with an earlier sale of the same StockCode,",
        f"   country and quantity, within {pair['pair_window_minutes']} minutes. Both lines are excluded from sales and returns.",
        f"5. Delayed cancellations: a valid return is paired with an earlier sale of the same",
        f"   customer, StockCode and quantity, within {delayed['window_days']} days. Both lines are excluded from demand.",
        "   Each line is used at most once, and the smallest gap is matched first.",
        "6. Demand definitions (used by Stage 3 and the forecasting target):",
        "   is_demand_sale   = sales row, not a delayed match.",
        "   is_demand_return = valid return, not a delayed match.",
        "7. Zero and negative prices are kept, flagged, and excluded from price averages.",
        "8. Partial months are kept, flagged, and excluded from training targets in Stage 4.",
        "9. Missing Customer IDs and descriptions are kept. StockCode is the product key.",
        "",
        "60-MINUTE PAIR STATISTICS",
        "-" * 78,
        *[f"{key}: {value}" for key, value in pair.items()],
        "",
        "DELAYED CANCELLATION STATISTICS (OPTION B: EXCLUDED FROM DEMAND)",
        "-" * 78,
        *[f"{key}: {value}" for key, value in delayed.items()],
        "",
        "KNOWN EXAMPLES FROM STAGE 3 REVIEW",
        "-" * 78,
        *known_example_lines,
        "",
        "CLEANING LOG",
        "-" * 78,
        cleaning_log.to_string(index=False),
        "",
        "FLAG SUMMARY (cleaned dataset)",
        "-" * 78,
        flag_summary.to_string(index=False),
        "",
        "PARTIAL MONTHS DETECTED",
        "-" * 78,
        ", ".join(statistics["partial_months"]) or "none",
        "",
        "ROW COUNTS",
        "-" * 78,
        f"rows_raw_combined: {statistics['rows_raw']}",
        f"rows_after_deduplication: {statistics['rows_cleaned']}",
        f"sales_rows (before delayed exclusion): {statistics['sales_rows']}",
        f"demand_sale_rows: {statistics['demand_sale_rows']}",
        f"valid_return_rows (before delayed exclusion): {statistics['valid_return_rows']}",
        f"demand_return_rows: {statistics['demand_return_rows']}",
    ]
    return "\n".join(lines) + "\n"


def run_stage2(input_path: Path) -> int:
    """Execute the Stage 2 cleaning pipeline and write all outputs.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    print(f"Input workbook: {input_path}")
    print("Loading workbook. This takes 1 to 3 minutes...")

    try:
        sheets = load_workbook_sheets(input_path)
    except DatasetLoadError as error:
        print(f"\nERROR: {error}")
        return 1

    combined = combine_sheets(sheets)
    rows_raw = len(combined)
    raw_exact_duplicates = int(combined.drop(columns=[SHEET_SOURCE_COLUMN]).duplicated().sum())
    print(f"Combined rows: {rows_raw:,}")
    print(f"Exact duplicates on raw values: {raw_exact_duplicates:,}")

    try:
        print("Standardising columns and types...")
        standardised = cl.standardise_columns(combined)

        print("Removing exact duplicates...")
        deduplicated, duplicate_statistics = cl.remove_exact_duplicates(standardised)

        print("Adding canonical descriptions...")
        with_descriptions = cl.add_canonical_descriptions(deduplicated)

        print("Matching 60-minute entry-then-cancel pairs...")
        pair_flags, pair_statistics = cl.identify_entry_cancel_pairs(with_descriptions)
        print(f"60-minute pairs matched: {pair_statistics['pairs_matched']:,}")

        partial_months = cl.detect_partial_months(with_descriptions["invoice_date"])
        print(f"Partial months detected: {partial_months or 'none'}")

        print("Adding flags and derived columns...")
        flagged = cl.add_flags_and_derived_columns(
            with_descriptions, partial_months, pair_flags
        )

        print("Matching delayed cancellations (60 days, same customer)...")
        delayed_flags, delayed_statistics = cl.identify_delayed_pairs(flagged)
        print(f"Delayed matches: {delayed_statistics['pairs_matched']:,}")

        cleaned = cl.add_demand_flags(flagged, delayed_flags)
        cl.validate_cleaned(cleaned)
    except cl.CleaningError as error:
        print(f"\nERROR: {error}")
        return 1

    expected_rows = rows_raw - duplicate_statistics["excess_duplicates_removed"]
    if len(cleaned) != expected_rows:
        print(f"\nERROR: row count mismatch. Expected {expected_rows}, got {len(cleaned)}.")
        return 1

    flag_summary = cl.summarise_flags(cleaned)
    known_example_lines = check_known_examples(cleaned)
    cleaning_log = build_cleaning_log(
        rows_raw,
        raw_exact_duplicates,
        duplicate_statistics,
        pair_statistics,
        delayed_statistics,
        cleaned,
    )
    statistics = {
        "input_file": str(input_path),
        "rows_raw": rows_raw,
        "raw_exact_duplicates": raw_exact_duplicates,
        "duplicate_statistics": duplicate_statistics,
        "pair_statistics": pair_statistics,
        "delayed_statistics": delayed_statistics,
        "partial_months": partial_months,
        "rows_cleaned": len(cleaned),
        "sales_rows": int(cleaned["is_sales_row"].sum()),
        "valid_return_rows": int(cleaned["is_valid_return"].sum()),
        "demand_sale_rows": int(cleaned["is_demand_sale"].sum()),
        "demand_return_rows": int(cleaned["is_demand_return"].sum()),
        "flag_counts": {
            row["flag"]: row["true_rows"] for _, row in flag_summary.iterrows()
        },
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Writing cleaned dataset (large file, this takes a while)...")
    cleaned.to_csv(PROCESSED_DIR / CLEANED_FILENAME, index=False, encoding="utf-8-sig")

    entry_audit = cleaned.loc[cleaned["is_entry_cancel_pair"], AUDIT_COLUMNS].sort_values(
        ["stock_code", "invoice_date"]
    )
    delayed_audit = cleaned.loc[cleaned["is_delayed_cancel_pair"], AUDIT_COLUMNS].sort_values(
        ["customer_id", "stock_code", "invoice_date"]
    )

    cleaning_log.to_csv(OUTPUT_DIR / "cleaning_log.csv", index=False, encoding="utf-8-sig")
    flag_summary.to_csv(OUTPUT_DIR / "flag_summary.csv", index=False, encoding="utf-8-sig")
    entry_audit.to_csv(OUTPUT_DIR / "entry_cancel_pair_rows.csv", index=False, encoding="utf-8-sig")
    delayed_audit.to_csv(OUTPUT_DIR / "delayed_cancel_pair_rows.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "stage2_summary.json").write_text(
        json.dumps(statistics, indent=2, default=str), encoding="utf-8"
    )
    report_text = build_report_text(
        statistics, cleaning_log, flag_summary, known_example_lines
    )
    (OUTPUT_DIR / "stage2_cleaning_report.txt").write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"Cleaned dataset saved to: {PROCESSED_DIR / CLEANED_FILENAME}")
    print(f"Audit outputs saved to:   {OUTPUT_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    arguments = parse_arguments()
    return run_stage2(arguments.input)


if __name__ == "__main__":
    sys.exit(main())
