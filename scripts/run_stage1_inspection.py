"""Run Stage 1: dataset inspection and data quality assessment.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage1_inspection.py

To point at a different file:
    py -3.13 scripts\\run_stage1_inspection.py --input "C:\\path\\to\\file.xlsx"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.analysis import data_quality as dq  # noqa: E402
from src.data.loader import (  # noqa: E402
    DatasetLoadError,
    SHEET_SOURCE_COLUMN,
    combine_sheets,
    load_workbook_sheets,
)

DEFAULT_INPUT_PATH = Path(
    r"C:\Users\FLEX 5 67IN\OneDrive\Desktop\Dashboard\0\online_retail_II.xlsx"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage1"


def parse_arguments() -> argparse.Namespace:
    """Read optional command-line arguments."""
    parser = argparse.ArgumentParser(description="Stage 1 dataset inspection.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the UCI Online Retail II .xlsx file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder where Stage 1 outputs are written.",
    )
    return parser.parse_args()


def print_candidate_workbooks(folder: Path) -> None:
    """Help the user find the right file when the default path is wrong."""
    if not folder.is_dir():
        print(f"The folder does not exist either: {folder}")
        return
    workbooks = sorted(folder.glob("*.xlsx"))
    if workbooks:
        print(f"Excel files found in {folder}:")
        for workbook in workbooks:
            print(f"  - {workbook.name}")
        print("Re-run with --input \"<full path>\" using one of these names.")
    else:
        print(f"No .xlsx files found in {folder}.")


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame as CSV. utf-8-sig keeps special characters readable in Excel."""
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def run_stage1(input_path: Path, output_dir: Path) -> int:
    """Execute every Stage 1 check and write the outputs.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    print(f"Input workbook: {input_path}")
    print("Loading workbook. Roughly 1,000,000 rows can take 1 to 3 minutes...")

    try:
        sheets = load_workbook_sheets(input_path)
    except DatasetLoadError as error:
        print(f"\nERROR: {error}")
        print_candidate_workbooks(input_path.parent)
        return 1

    missing_by_sheet = {
        name: missing
        for name, missing in dq.check_expected_columns(sheets).items()
        if missing
    }
    if missing_by_sheet:
        print("\nERROR: Expected columns are missing:")
        for name, missing in missing_by_sheet.items():
            print(f"  {name}: {missing}")
        return 1

    print(f"Loaded {len(sheets)} sheet(s): {list(sheets)}")
    combined = combine_sheets(sheets)
    base = combined.drop(columns=[SHEET_SOURCE_COLUMN])

    print("Running checks...")
    output_dir.mkdir(parents=True, exist_ok=True)

    sheet_overview = dq.build_sheet_overview(sheets)
    schema_summary = dq.build_schema_summary(sheets)
    missing_summary = dq.build_missing_value_summary(combined)
    monthly_counts = dq.build_monthly_record_counts(combined)

    duplicate_metrics, duplicate_sample = dq.analyse_duplicates(base)
    stockcode_metrics, non_standard_codes = dq.analyse_stockcodes(combined)
    description_metrics, inconsistent_descriptions = dq.analyse_descriptions(combined)

    metrics = {
        "dataset": {
            "input_file": str(input_path),
            "sheets": ", ".join(sheets),
            "combined_rows": len(combined),
            "combined_columns": combined.shape[1] - 1,
        },
        "date_range": dq.analyse_date_range(combined),
        "sheet_overlap": dq.analyse_sheet_overlap(sheets),
        "unique_counts": dq.analyse_unique_counts(combined),
        "duplicates": duplicate_metrics,
        "quantity": dq.analyse_quantity(combined),
        "price": dq.analyse_price(combined),
        "cancellations": dq.analyse_cancellations(combined),
        "stockcodes": stockcode_metrics,
        "descriptions": description_metrics,
    }

    tables = {
        "sheet overview": sheet_overview,
        "schema summary": schema_summary,
        "missing values": missing_summary,
        "non-standard stockcodes (top rows)": non_standard_codes,
        "inconsistent descriptions (top rows)": inconsistent_descriptions,
    }

    report_text = dq.build_report_text(metrics, tables)
    (output_dir / "stage1_data_quality_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    (output_dir / "stage1_summary_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    write_csv(sheet_overview, output_dir / "sheet_overview.csv")
    write_csv(schema_summary, output_dir / "schema_summary.csv")
    write_csv(missing_summary, output_dir / "missing_values.csv")
    write_csv(monthly_counts, output_dir / "monthly_record_counts.csv")
    write_csv(non_standard_codes, output_dir / "non_standard_stockcodes.csv")
    write_csv(inconsistent_descriptions, output_dir / "inconsistent_descriptions.csv")
    write_csv(duplicate_sample, output_dir / "duplicate_rows_sample.csv")

    print("\n" + report_text)
    print(f"\nOutputs saved to: {output_dir}")
    return 0


def main() -> int:
    """Entry point."""
    arguments = parse_arguments()
    return run_stage1(arguments.input, arguments.output_dir)


if __name__ == "__main__":
    sys.exit(main())
