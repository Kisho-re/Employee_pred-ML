"""Module 2: Clean employee data and prepare features without fitting a model."""
from pathlib import Path
import argparse
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_ingestion import load_data

NUMERIC = ["age", "years_of_experience"]
CATEGORICAL = ["department", "job_title", "experience_level"]
TARGET = "salary"


def clean_data(df):
    """Clean records and add an experience band; keep imputation for model training."""
    data = df.copy().replace(r"^\s*$", pd.NA, regex=True).drop_duplicates()
    required = set(NUMERIC + ["department", "job_title", TARGET])
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    for col in NUMERIC + [TARGET]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=[TARGET])
    data = data.loc[(data[TARGET] > 0) & (data["years_of_experience"].isna() | (data["years_of_experience"] >= 0))]
    data.loc[~data["age"].between(16, 100), "age"] = float("nan")
    data.loc[data["years_of_experience"] > 60, "years_of_experience"] = float("nan")
    for col in ["department", "job_title"]:
        data[col] = data[col].astype("string").str.strip().str.title()
    if data.empty:
        raise ValueError("No rows with valid positive numeric salaries remain")
    data["experience_level"] = pd.cut(data["years_of_experience"], bins=[-1, 2, 7, float("inf")], labels=["Entry", "Mid", "Senior"]).astype("string")
    return data.reset_index(drop=True)


def split_features_target(data):
    """Separate predictors from the salary target."""
    return data[NUMERIC + CATEGORICAL], data[TARGET]


def build_preprocessor():
    """Return an UNFITTED transformer: fit only on training data in Module 3."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)])


def describe_data(data):
    """Print basic exploratory summaries without exposing employee contact details."""
    print(f"Clean rows: {len(data)} | Columns: {len(data.columns)}")
    print("Missing feature values:", int(data[NUMERIC + CATEGORICAL].isna().sum().sum()))
    print("Salary summary (annual INR):", data[TARGET].describe().round(2).to_dict())
    print("Mean salary by department:", data.groupby("department")[TARGET].mean().round(2).to_dict())


def main():
    parser = argparse.ArgumentParser(description="Validate Module 2 cleaning and EDA")
    parser.add_argument("dataset", nargs="?", default=str(Path(__file__).resolve().parents[1] / "data" / "sample_employees.csv"))
    args = parser.parse_args()
    try:
        data = clean_data(load_data(args.dataset))
        x, y = split_features_target(data)
        describe_data(data)
        print(f"Features: {x.shape[1]} | Target rows: {len(y)}")
        print("Preprocessor created (not fitted):", type(build_preprocessor()).__name__)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.exit(1, f"Preprocessing failed: {exc}\n")


if __name__ == "__main__":
    main()
