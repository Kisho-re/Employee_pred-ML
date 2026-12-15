"""Module 3: Split the data and train three salary regression models."""
from pathlib import Path
import argparse
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from data_ingestion import load_data
from data_preprocessing import clean_data, split_features_target, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "linear_regression": LinearRegression,
    "decision_tree": lambda: DecisionTreeRegressor(random_state=42),
    "random_forest": lambda: RandomForestRegressor(n_estimators=100, random_state=42),
}


def train_models(csv_path, output_dir):
    """Train using 80% of the data; leave the remaining 20% for Module 4."""
    data = clean_data(load_data(csv_path))
    if len(data) < 10:
        raise ValueError("At least 10 valid records are required for training")
    features, target = split_features_target(data)
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.20, random_state=42)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, estimator in MODELS.items():
        model = Pipeline([("preprocessing", build_preprocessor()), ("regressor", estimator())])
        model.fit(x_train, y_train)
        preview = model.predict(x_test.iloc[:1])
        if len(preview) != 1 or not np.isfinite(preview).all():
            raise ValueError(f"Invalid prediction from {name}")
        joblib.dump(model, output_dir / f"{name}.joblib")
        print(f"Trained {name}: one sample prediction = INR {preview[0]:,.0f}")
    print(f"Training rows: {len(x_train)} | Held-out test rows: {len(x_test)}")
    print("Model files saved in:", output_dir)
    return len(x_train), len(x_test)


def main():
    parser = argparse.ArgumentParser(description="Train initial salary prediction models")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "sample_employees.csv"))
    parser.add_argument("--output", default=str(ROOT / "models"))
    args = parser.parse_args()
    try:
        train_models(args.dataset, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
