"""Module 1: Read and validate the employee salary CSV without modifying it."""
from pathlib import Path
import argparse
import pandas as pd

REQUIRED_COLUMNS = {"age", "department", "job_title", "salary"}
DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "data" / "sample_employees.csv"


def load_data(path=DEFAULT_DATASET):
    """Load the CSV and validate its shape and required column names."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, dtype=str)
    df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    if df.empty:
        raise ValueError("Dataset is empty")
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found")
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Required columns missing: {', '.join(missing)}")
    if df["salary"].isna().all():
        raise ValueError("No salary values found")
    return df


def inspect_data(df):
    """Print a simple report; keep all cleaning for Module 2."""
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("Column types:\n" + df.dtypes.to_string())
    print("Salary samples:", df["salary"].dropna().head(5).tolist())


def main():
    parser = argparse.ArgumentParser(description="Inspect employee salary CSV")
    parser.add_argument("dataset", nargs="?", default=str(DEFAULT_DATASET))
    args = parser.parse_args()
    try:
        inspect_data(load_data(args.dataset))
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.exit(1, f"Data ingestion failed: {exc}\n")


if __name__ == "__main__":
    main()
