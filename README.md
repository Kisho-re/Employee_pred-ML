# Employee Salary Prediction (Regression ML)

An entry-level, five-module machine learning project using employee salary data.

## Progress

| Module | Scope | Weight | Status |
| --- | --- | ---: | --- |
| 1 | Data ingestion and validation | 15% | Complete — validated locally |
| 2 | Cleaning, EDA and feature engineering | 25% | Complete — local CMD checks passed |
| 3 | Model training | 20% | Complete — local command-line checks passed |
| 4 | Evaluation and hyperparameter tuning | 25% | Pending |
| 5 | Prediction and versioned retraining pipeline | 15% | Pending |

**Project completion: 60%.**

## Folder layout

- `src/data_ingestion.py` — Module 1: loads and inspects a CSV.
- `src/data_preprocessing.py` — Module 2: cleans salary data, generates experience bands, and provides an unfitted preprocessing transformer.
- `src/model_training.py` — Module 3: trains Linear Regression, Decision Tree and Random Forest on an 80/20 split.
- `data/` — public synthetic sample CSV; original employee CSV stays private.
- `models/` — versioned model output (created during later modules).
- `requirements.txt` — Python dependencies.
- `pipeline.py` and the other `src/` modules will be added in their respective modules.

## Run Module 1

```bash
python -m pip install -r requirements.txt
python src/data_ingestion.py data/sample_employees.csv
```

The original privately provided CSV has 31 rows and mixed salary formats (INR, USD, LPA). The public 120-row synthetic sample uses plain numeric annual INR salaries. Module 2 does not convert between currencies: nonnumeric salary entries are removed, so datasets containing mixed currencies must be standardized before training. Train/test splitting will happen in Module 3. Do not upload original employee records to this public repository.

## Sample dataset

`data/sample_employees.csv` includes 120 **synthetic** records with `age`, `department`, `job_title`, `years_of_experience` and `salary` (annual INR). These are invented examples, not observations from the uploaded employee dataset. To inspect a private dataset, pass its path explicitly: `python src/data_ingestion.py data/employees.csv`. The original CSV with names, email addresses and phone numbers must not be pushed publicly. Results from synthetic data do not establish real-world salary prediction accuracy.

## Run Module 2

```bash
python src/data_preprocessing.py data/sample_employees.csv
```

Module 2 removes duplicate rows and invalid salary targets, validates feature columns, converts numeric fields, creates an `experience_level` category, and prints basic EDA summaries. Missing feature values are left for the scikit-learn imputer. The transformer returned by `build_preprocessor()` is **unfitted** and must only be fitted on training data in Module 3, preventing leakage. On the public synthetic sample, all 120 rows remain, there are 5 predictive features, and mean annual salary is INR 928,080. Tests cover missing data, duplicates, invalid salaries, and nonexistent CSV paths. No trained model exists yet.

## Module 2 — EDA graphs

The four committed image files under [`reports/images/`](reports/images/) are generated from the **synthetic** 120-row sample dataset. You can view them directly on GitHub:

- ![Salary distribution](reports/images/salary_distribution.svg)
- ![Average salary by department](reports/images/salary_by_department.svg)
- ![Experience versus salary](reports/images/experience_vs_salary.svg)
- ![Correlation heatmap](reports/images/correlation_heatmap.svg)

Regenerate the images locally using the provided Python script (it uses matplotlib):

```bash
python src/eda_visualizations.py data/sample_employees.csv
```

Charts are descriptive only, not model evaluation. Existing Module 2 cleaning and preprocessing logic remains unchanged.

## Module 3 — Train regression models

Run the following after installing `requirements.txt`:

```bash
python src/model_training.py data/sample_employees.csv
```

This trains three baseline estimators: Linear Regression, Decision Tree Regressor, and Random Forest Regressor. The preprocessing pipeline is fitted **only on the training split**. With the 120-record synthetic CSV, the split is **96 training / 24 held-out test rows**, using `random_state=42`. It writes `linear_regression.joblib`, `decision_tree.joblib`, and `random_forest.joblib` to the `models/` folder. These generated binary files stay local and are excluded from GitHub by `.gitignore`.

The module verifies a finite sample prediction but does **not** rank models using test data. Module 4 will provide evaluation metrics and tuning. Module 5 will implement automatic retraining and versioned model filenames. Running Module 3 again currently overwrites these temporary baseline model files.

Locally checked: three models trained and reloaded from saved files; error handling passed for missing dataset, too few valid records and invalid salary values. The synthetic dataset provides no evidence of real-world predictive performance.
