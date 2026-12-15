"""Module 4: Compare regression models with train-only CV and tune parameters."""
from pathlib import Path
import argparse
import csv
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from data_ingestion import load_data
from data_preprocessing import build_preprocessor, clean_data, split_features_target

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "linear_regression": (LinearRegression(), {"regressor__fit_intercept": [True, False]}),
    "decision_tree": (DecisionTreeRegressor(random_state=42), {"regressor__max_depth": [3, 5, None], "regressor__min_samples_leaf": [1, 3]}),
    "random_forest": (RandomForestRegressor(n_estimators=60, random_state=42, n_jobs=1), {"regressor__max_depth": [5, None], "regressor__min_samples_leaf": [1, 2]}),
}


def evaluate_models(csv_path, report_dir, model_dir):
    """Choose the model by training cross-validation, then test the winner once."""
    data = clean_data(load_data(csv_path))
    if len(data) < 20:
        raise ValueError("At least 20 valid rows are needed for 5-fold evaluation")
    x, y = split_features_target(data)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results, candidates = [], {}
    for name, (regressor, grid) in MODELS.items():
        pipeline = Pipeline([("preprocessing", build_preprocessor()), ("regressor", regressor)])
        baseline_mae = -cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1).mean()
        search = GridSearchCV(pipeline, grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=1, refit=True)
        search.fit(x_train, y_train)
        tuned_mae = -search.best_score_
        results.append({"model": name, "baseline_cv_mae": round(baseline_mae, 2), "tuned_cv_mae": round(tuned_mae, 2), "best_parameters": str(search.best_params_)})
        candidates[name] = search.best_estimator_
        print(f"{name}: baseline CV MAE = INR {baseline_mae:,.2f}, tuned CV MAE = INR {tuned_mae:,.2f}")
    winner = min(results, key=lambda item: item["tuned_cv_mae"])
    best = candidates[winner["model"]]
    predictions = best.predict(x_test)
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite test predictions")
    metrics = {"mae": mean_absolute_error(y_test, predictions), "rmse": np.sqrt(mean_squared_error(y_test, predictions)), "r2": r2_score(y_test, predictions)}
    report_dir, model_dir = Path(report_dir), Path(model_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "module4_cv_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    joblib.dump(best, model_dir / "best_model_module4.joblib")
    print("Selected model (training CV):", winner["model"])
    print(f'Test MAE: INR {metrics["mae"]:,.2f} | RMSE: INR {metrics["rmse"]:,.2f} | R²: {metrics["r2"]:.4f}')
    print("Test records:", len(y_test), "| saved:", model_dir / "best_model_module4.joblib")
    return winner, metrics


def main():
    parser = argparse.ArgumentParser(description="Module 4 model comparison and tuning")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "sample_employees.csv"))
    parser.add_argument("--reports", default=str(ROOT / "reports"))
    parser.add_argument("--models", default=str(ROOT / "models"))
    args = parser.parse_args()
    try:
        evaluate_models(args.dataset, args.reports, args.models)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
