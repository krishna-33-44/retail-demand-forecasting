"""Run Stage 5: build forecasting features from the Stage 4 demand panel.

Run from the project root in PowerShell:
    py -3.13 scripts\\run_stage5_features.py

Reads:  data\\processed\\monthly_panel_demand.csv
Writes: data\\processed\\features_panel.csv     (features and targets, one row per in-span pair-month)
        data\\outputs\\stage5\\                  (report and JSON summary)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.features import engineering as fe  # noqa: E402

PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_panel_demand.csv"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features_panel.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs" / "stage5"


def load_panel(path: Path) -> pd.DataFrame:
    """Load the Stage 4 primary panel with explicit text types."""
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"stock_code": str, "country": str, "invoice_month": str,
               "observation_status": str},
    )


def build_report_text(statistics: dict, leakage: dict) -> str:
    """Assemble the Stage 5 audit report."""
    missing_lines = [
        f"{name}: {rate}%" for name, rate in statistics["missing_rate_percent"].items()
    ]
    lines = [
        "STAGE 5 FEATURE ENGINEERING REPORT",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 78,
        "",
        "NO-LEAKAGE RULE",
        "-" * 78,
        "Every feature for month t uses only months before t. Targets are the y_ columns.",
        "Months before a pair's first sale are missing, not zero.",
        "",
        "TABLE",
        "-" * 78,
        f"rows: {statistics['rows']}",
        f"pairs: {statistics['pairs']}",
        f"feature_count: {statistics['feature_count']}",
        f"target_quantity_sold_mean: {statistics['target_quantity_sold_mean']}",
        f"target_avg_unit_price_available_rows: {statistics['target_avg_unit_price_available_rows']}",
        "",
        "MISSING RATE BY FEATURE (share of rows without history)",
        "-" * 78,
        *missing_lines,
        "",
        "LEAKAGE CHECK (independent recomputation on a random sample)",
        "-" * 78,
        f"sample_size: {leakage['sample_size']}",
        f"mismatches: {leakage['mismatches']}",
        f"passed: {leakage['passed']}",
    ]
    return "\n".join(lines) + "\n"


def run_stage5() -> int:
    """Build features, verify them, and write outputs.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    print(f"Reading demand panel: {PANEL_PATH}")
    if not PANEL_PATH.is_file():
        print(f"\nERROR: panel not found: {PANEL_PATH}")
        return 1

    panel = load_panel(PANEL_PATH)
    month_index = sorted(panel["invoice_month"].unique())
    print(f"Panel rows: {len(panel):,}, months: {len(month_index)}")

    try:
        print("Building features...")
        table, statistics = fe.build_feature_table(panel, month_index)

        print("Running leakage check on a random sample...")
        leakage = fe.verify_no_leakage(table, panel, month_index)
    except fe.FeatureError as error:
        print(f"\nERROR: {error}")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Writing feature table...")
    table.to_csv(FEATURES_PATH, index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "stage5_summary.json").write_text(
        json.dumps({"statistics": statistics, "leakage_check": leakage},
                   indent=2, default=str),
        encoding="utf-8",
    )
    report_text = build_report_text(statistics, leakage)
    (OUTPUT_DIR / "stage5_feature_report.txt").write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"Feature table saved to: {FEATURES_PATH}")
    print(f"Audit outputs saved to: {OUTPUT_DIR}")
    return 0


def main() -> int:
    """Entry point."""
    return run_stage5()


if __name__ == "__main__":
    sys.exit(main())
