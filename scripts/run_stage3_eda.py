"""Run Stage 3: exploratory data analysis on the cleaned transactions.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage3_eda.py

Reads:  data\\processed\\cleaned_transactions.csv
Writes: data\\outputs\\stage3\\  (CSV tables, JSON summary, text report)
No charts are produced.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.analysis import eda  # noqa: E402

CLEANED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage3"
REPORT_TOP_ROWS = 10


def write_csv(frame: pd.DataFrame, filename: str) -> None:
    """Save a table as CSV in the Stage 3 output folder."""
    frame.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")


def build_report_text(
    overall: dict,
    seasonality: pd.DataFrame,
    countries: pd.DataFrame,
    country_concentration: dict,
    products: pd.DataFrame,
    product_concentration: dict,
    activity_distribution: pd.DataFrame,
    activity_statistics: dict,
    distributions: pd.DataFrame,
    price_statistics: dict,
    returns: dict,
) -> str:
    """Assemble the human-readable Stage 3 report from the computed summaries."""

    def section(title: str) -> list[str]:
        return [title, "-" * 78]

    def key_values(values: dict) -> list[str]:
        return [f"{key}: {value}" for key, value in values.items()]

    lines = [
        "STAGE 3 EXPLORATORY DATA ANALYSIS REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "ANALYSIS WINDOW",
        "-" * 78,
        "Partial months are excluded from trends, rankings and concentration.",
        "Anomaly checks use all rows.",
        "",
        *section("OVERALL SUMMARY"),
        *key_values(overall),
        "",
        *section("RETURNS AND CANCELLATIONS (analysis window)"),
        *key_values(returns),
        "",
        *section("COUNTRY CONCENTRATION"),
        *key_values(country_concentration),
        "",
        *section(f"TOP {REPORT_TOP_ROWS} COUNTRIES BY REVENUE"),
        countries.head(REPORT_TOP_ROWS).to_string(index=False),
        "",
        *section("PRODUCT CONCENTRATION"),
        *key_values(product_concentration),
        "",
        *section(f"TOP {REPORT_TOP_ROWS} PRODUCTS BY REVENUE"),
        products.head(REPORT_TOP_ROWS).to_string(index=False),
        "",
        *section("PRODUCT-COUNTRY SPARSITY (pairs with any sales)"),
        *key_values(activity_statistics),
        "",
        activity_distribution.head(REPORT_TOP_ROWS).to_string(index=False),
        "...full table in pair_activity_distribution.csv",
        "",
        *section("SEASONALITY BY CALENDAR MONTH (rough: at most 2 observations each)"),
        seasonality.to_string(index=False),
        "",
        *section("DISTRIBUTIONS"),
        distributions.to_string(index=False),
        "",
        *section("PRICE VARIABILITY WITHIN PRODUCTS"),
        *key_values(price_statistics),
        "",
    ]
    return "\n".join(lines) + "\n"


def run_stage3() -> int:
    """Execute every Stage 3 computation and write the outputs.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    print(f"Reading cleaned dataset: {CLEANED_PATH}")
    try:
        frame = eda.load_cleaned_transactions(CLEANED_PATH)
    except eda.EDAError as error:
        print(f"\nERROR: {error}")
        return 1

    print(f"Loaded {len(frame):,} rows. Computing summaries...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    complete, sales = eda.split_analysis_window(frame)

    overall = eda.build_overall_summary(frame, complete, sales)
    trends = eda.build_monthly_trends(complete, sales)
    seasonality = eda.build_seasonality(trends)
    countries = eda.build_country_performance(sales)
    country_concentration = eda.build_country_concentration(countries)
    products = eda.build_product_performance(sales)
    product_concentration = eda.build_product_concentration(products)
    pairs = eda.build_product_country_activity(sales)
    activity_distribution = eda.build_activity_distribution(pairs)
    activity_statistics = eda.build_activity_statistics(pairs)
    distributions = eda.build_distributions(complete, sales)
    price_variability = eda.build_price_variability(sales)
    price_statistics = eda.build_price_variability_statistics(price_variability)
    returns = eda.build_returns_summary(complete, sales)
    negative_codes = eda.build_negative_quantity_codes(frame)
    largest_quantities = eda.build_largest_rows(frame, "quantity", eda.ANOMALY_ROW_LIMIT)
    highest_prices = eda.build_largest_rows(frame, "unit_price", eda.ANOMALY_ROW_LIMIT)

    print("Writing tables...")
    write_csv(trends, "monthly_trends.csv")
    write_csv(seasonality, "seasonality_by_calendar_month.csv")
    write_csv(countries, "country_performance.csv")
    write_csv(products, "product_performance.csv")
    write_csv(activity_distribution, "pair_activity_distribution.csv")
    write_csv(pairs, "product_country_activity.csv")
    write_csv(distributions, "distributions.csv")
    write_csv(price_variability, "price_variability_by_product.csv")
    write_csv(negative_codes, "negative_quantity_non_cancellation_codes.csv")
    write_csv(largest_quantities, "largest_absolute_quantity_rows.csv")
    write_csv(highest_prices, "highest_unit_price_rows.csv")

    summary = {
        "overall": overall,
        "country_concentration": country_concentration,
        "product_concentration": product_concentration,
        "product_country_activity": activity_statistics,
        "price_variability": price_statistics,
        "returns": returns,
    }
    (OUTPUT_DIR / "stage3_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    report_text = build_report_text(
        overall=overall,
        seasonality=seasonality,
        countries=countries,
        country_concentration=country_concentration,
        products=products,
        product_concentration=product_concentration,
        activity_distribution=activity_distribution,
        activity_statistics=activity_statistics,
        distributions=distributions,
        price_statistics=price_statistics,
        returns=returns,
    )
    (OUTPUT_DIR / "stage3_eda_report.txt").write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"Outputs saved to: {OUTPUT_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage3()


if __name__ == "__main__":
    sys.exit(main())
