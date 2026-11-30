"""Loading helpers for the UCI Online Retail II Excel workbook.

The workbook is read-only in this project: nothing here writes to the source file.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS: list[str] = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]
SHEET_SOURCE_COLUMN = "source_sheet"


class DatasetLoadError(Exception):
    """Raised when the workbook is missing, has the wrong format, or cannot be read."""


def load_workbook_sheets(file_path: Path) -> dict[str, pd.DataFrame]:
    """Read every sheet of an .xlsx workbook into a dictionary of DataFrames.

    Invoice, StockCode and Description are read as text so that cancellation
    prefixes (the letter "C") and product codes are preserved exactly.

    Args:
        file_path: Path to the .xlsx workbook.

    Returns:
        Mapping of sheet name to DataFrame.

    Raises:
        DatasetLoadError: If the file is missing, not an .xlsx file, or unreadable.
    """
    if not file_path.is_file():
        raise DatasetLoadError(f"File not found: {file_path}")
    if file_path.suffix.lower() != ".xlsx":
        raise DatasetLoadError(f"Expected an .xlsx file, got: {file_path.name}")

    try:
        sheets = pd.read_excel(
            file_path,
            sheet_name=None,
            engine="openpyxl",
            dtype={"Invoice": str, "StockCode": str, "Description": str},
        )
    except Exception as error:  # pandas/openpyxl raise several exception types
        raise DatasetLoadError(
            f"Could not read workbook '{file_path.name}': {error}"
        ) from error

    if not sheets:
        raise DatasetLoadError("The workbook contains no sheets.")
    return sheets


def combine_sheets(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack all sheets into one DataFrame, tagging each row with its source sheet.

    The source tag is kept so that Stage 2 can trace every record back to its
    original sheet.
    """
    frames = []
    for sheet_name, frame in sheets.items():
        tagged = frame.copy()
        tagged[SHEET_SOURCE_COLUMN] = sheet_name
        frames.append(tagged)
    return pd.concat(frames, ignore_index=True)
