"""Module 5: Predict annual INR salary with the latest versioned model."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def latest_model(models_dir=ROOT / "models"):
    files = sorted(Path(models_dir).glob("salary_model_*.joblib"))
    if not files:
        raise FileNotFoundError("No versioned model found. Run python pipeline.py first.")
    return files[-1]


def predict_salary(age, department, job_title, experience, model_path=None):
    """Validate a single employee, engineer an experience band, and predict."""
    age, experience = int(age), float(experience)
    if not 16 <= age <= 100 or not 0 <= experience <= 60:
        raise ValueError("Age must be 16–100 and experience must be 0–60")
    if not department.strip() or not job_title.strip():
        raise ValueError("Department and job title must be provided")
    level = "Entry" if experience <= 2 else "Mid" if experience <= 7 else "Senior"
    row = pd.DataFrame([{
        "age": age,
        "years_of_experience": experience,
        "department": department.strip().title(),
        "job_title": job_title.strip().title(),
        "experience_level": level,
    }])
    model = joblib.load(model_path or latest_model())
    prediction = float(model.predict(row)[0])
    if not np.isfinite(prediction):
        raise ValueError("Model produced an invalid prediction")
    return prediction


def main():
    parser = argparse.ArgumentParser(description="Predict employee salary in annual INR")
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--department", required=True)
    parser.add_argument("--job-title", required=True)
    parser.add_argument("--experience", type=float, required=True)
    parser.add_argument("--model", default=None, help="Optional path to a saved model version")
    args = parser.parse_args()
    try:
        result = predict_salary(args.age, args.department, args.job_title, args.experience, args.model)
        print(f"Estimated annual salary: INR {result:,.2f}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Prediction failed: {exc}\n")


if __name__ == "__main__":
    main()
