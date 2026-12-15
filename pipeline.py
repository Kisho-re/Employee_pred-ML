"""Module 5: One-command retraining with versioned salary models."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import sys
import tempfile
from uuid import uuid4
import joblib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data_ingestion import load_data
from data_preprocessing import clean_data, split_features_target
from model_evaluation import evaluate_models


def run_pipeline(dataset, models_dir=ROOT / "models", reports_dir=ROOT / "reports"):
    """Validate, tune, refit on all clean records, and save a NEW model version."""
    dataset = Path(dataset)
    clean = clean_data(load_data(dataset))
    if len(clean) < 20:
        raise ValueError("At least 20 valid records needed for retraining")
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        winner, metrics = evaluate_models(dataset, temp / "reports", temp / "models")
        model = joblib.load(temp / "models" / "best_model_module4.joblib")
        features, target = split_features_target(clean)
        model.fit(features, target)  # Production fit uses all validated rows AFTER evaluation.
        models_dir, reports_dir = Path(models_dir), Path(reports_dir)
        version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
        models_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        destination = models_dir / f"salary_model_{version}.joblib"
        staging = models_dir / f".{version}.tmp"
        try:
            joblib.dump(model, staging)
            os.replace(staging, destination)
        finally:
            staging.unlink(missing_ok=True)
        metadata = {
            "version": version,
            "model_name": winner["model"],
            "training_rows": len(clean),
            "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
            "test_metrics": {key: float(value) for key, value in metrics.items()},
            "note": "Metrics from held-out synthetic sample; final artifact refitted on all data.",
        }
        (reports_dir / f"salary_model_{version}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"New model saved: {destination.name} | rows: {len(clean)} | selected: {winner['model']}")
        return destination


def main():
    parser = argparse.ArgumentParser(description="Retrain and version a salary prediction model")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "sample_employees.csv"))
    parser.add_argument("--models", default=str(ROOT / "models"))
    parser.add_argument("--reports", default=str(ROOT / "reports"))
    args = parser.parse_args()
    try:
        run_pipeline(args.dataset, args.models, args.reports)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Pipeline failed: {exc}\n")


if __name__ == "__main__":
    main()
