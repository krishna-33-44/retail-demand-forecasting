"""Run Stage 4: build the product-country-month panel.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage4_aggregation.py

Reads:  data\\processed\\cleaned_transactions.csv
Writes: data\\processed\\monthly_panel_demand.csv        (primary panel for forecasting)
        data\\processed\\monthly_panel_all_sales.csv     (sensitivity panel, keeps delayed matches)
        data\\outputs\\stage4\\                          (report, summary, pair summary)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.preprocessing import aggregation as agg  # noqa: E402

CLEANED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage4"

BOOL_COLUMNS = [
    "is_partial_month",
    "is_demand_sale",
    "is_demand_return",
    "is_sales_row",
    "is_valid_return",
]
NEEDED_COLUMNS = [
    "invoice",
    "stock_code",
    "country",
    "quantity",
    "revenue",
    "invoice_month",
] + BOOL_COLUMNS


def load_cleaned(path: Path) -> pd.DataFrame:
    """Load only the columns needed for aggregation."""
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=NEEDED_COLUMNS,
        dtype={"invoice": str, "stock_code": str, "country": str, "invoice_month": str,
               **{column: bool for column in BOOL_COLUMNS}},
        low_memory=False,
    )


def build_report_text(demand_stats: dict, all_sales_stats: dict, pair_summary: pd.DataFrame) -> str:
    """Assemble the Stage 4 audit report."""
    status_counts = pair_summary["sold_share_percent"].describe(
        percentiles=[0.25, 0.5, 0.75]
    ).round(2)
    lines = [
        "STAGE 4 MONTHLY AGGREGATION REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "PANEL RULES",
        "-" * 78,
        "Grain: StockCode x Country x complete calendar month (24 months, Dec 2009 to Nov 2011).",
        "Each pair is observed from its first to its last sale month.",
        "  sold: pair had sales that month.",
        "  zero_within_span: no sales, but the month lies inside the pair's span. Genuine zero.",
        "  outside span: not in the panel (product may not have been on sale).",
        "Price is observed only in sold months. Zero months have no price.",
        "",
        "PRIMARY PANEL (demand definitions, used for forecasting)",
        "-" * 78,
        *[f"{key}: {value}" for key, value in demand_stats.items()],
        "",
        "SENSITIVITY PANEL (keeps delayed matches, for the Stage 7 comparison)",
        "-" * 78,
        *[f"{key}: {value}" for key, value in all_sales_stats.items()],
        "",
        "PAIR HISTORY (primary panel): sold share of span months, percent",
        "-" * 78,
        status_counts.to_string(),
        "",
        "Full pair table: pair_span_summary.csv",
    ]
    return "\n".join(lines) + "\n"


def run_stage4() -> int:
    """Build both panels, validate them, and write all outputs.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    print(f"Reading cleaned dataset: {CLEANED_PATH}")
    if not CLEANED_PATH.is_file():
        print(f"\nERROR: cleaned dataset not found: {CLEANED_PATH}")
        return 1

    frame = load_cleaned(CLEANED_PATH)
    complete = frame.loc[~frame["is_partial_month"]]
    month_index = agg.build_month_index(complete)
    print(f"Complete months in window: {len(month_index)} ({month_index[0]} to {month_index[-1]})")

    try:
        print("Building primary panel (demand definitions)...")
        demand_sales = complete.loc[complete["is_demand_sale"]]
        demand_returns = complete.loc[complete["is_demand_return"]]
        demand_panel, demand_stats = agg.build_panel(demand_sales, demand_returns, month_index)
        agg.validate_panel(demand_panel, demand_sales, demand_returns)

        print("Building sensitivity panel (keeps delayed matches)...")
        all_sales = complete.loc[complete["is_sales_row"]]
        all_returns = complete.loc[complete["is_valid_return"]]
        all_panel, all_sales_stats = agg.build_panel(all_sales, all_returns, month_index)
        agg.validate_panel(all_panel, all_sales, all_returns)
    except agg.AggregationError as error:
        print(f"\nERROR: {error}")
        return 1

    pair_summary = agg.build_pair_summary(demand_panel)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Writing panels...")
    demand_panel.to_csv(PROCESSED_DIR / "monthly_panel_demand.csv", index=False, encoding="utf-8-sig")
    all_panel.to_csv(PROCESSED_DIR / "monthly_panel_all_sales.csv", index=False, encoding="utf-8-sig")
    pair_summary.to_csv(OUTPUT_DIR / "pair_span_summary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "month_index": month_index,
        "primary_panel": demand_stats,
        "sensitivity_panel": all_sales_stats,
        "pair_history_sold_share_percent": pair_summary["sold_share_percent"]
        .describe(percentiles=[0.25, 0.5, 0.75]).round(2).to_dict(),
    }
    (OUTPUT_DIR / "stage4_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    report_text = build_report_text(demand_stats, all_sales_stats, pair_summary)
    (OUTPUT_DIR / "stage4_panel_report.txt").write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"Primary panel saved to:     {PROCESSED_DIR / 'monthly_panel_demand.csv'}")
    print(f"Sensitivity panel saved to: {PROCESSED_DIR / 'monthly_panel_all_sales.csv'}")
    print(f"Audit outputs saved to:     {OUTPUT_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage4()


if __name__ == "__main__":
    sys.exit(main())
