# Employee Salary Prediction (Regression ML)

An entry-level, five-module machine learning project using employee salary data.

## Progress

| Module | Scope | Weight | Status |
| --- | --- | ---: | --- |
| 1 | Data ingestion and validation | 15% | Complete — validated locally |
| 2 | Cleaning, EDA and feature engineering | 25% | Complete — local CMD checks passed |
| 3 | Model training | 20% | Complete — local command-line checks passed |
| 4 | Evaluation and hyperparameter tuning | 25% | Complete — locally validated and committed |
| 5 | Prediction and versioned retraining pipeline | 15% | Complete — validated and committed |

**Project completion: 100% (five modules implemented and validated).**

## Folder layout

- `src/data_ingestion.py` — Module 1: loads and inspects a CSV.
- `src/data_preprocessing.py` — Module 2: cleans salary data, generates experience bands, and provides an unfitted preprocessing transformer.
- `src/model_training.py` — Module 3: trains Linear Regression, Decision Tree and Random Forest on an 80/20 split.
- `src/model_evaluation.py` — Module 4: five-fold CV, GridSearchCV and held-out evaluation.
- `src/model_prediction.py` — Module 5: estimate salary from employee fields.
- `pipeline.py` — Module 5: one-command retraining with model versioning.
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

## Module 4 — Evaluation and hyperparameter tuning

```bash
python src/model_evaluation.py data/sample_employees.csv
```

- Uses the same deterministic **96 training / 24 testing** split as Module 3.
- Fits preprocessing only on training folds during five-fold cross-validation; **held-out test records are not used to select hyperparameters**.
- Compares Linear Regression, Decision Tree, and Random Forest by training cross-validation MAE (lower is better).
- Tunes via small GridSearchCV grids, selects the model by training-fold CV MAE, and evaluates the selected model once using held-out MAE, RMSE and R².
- Writes `reports/module4_cv_results.csv` and local `models/best_model_module4.joblib`. Generated `.joblib` files are not committed and can be regenerated by running the command.
- Saves a sample comparison visualization at [reports/images/module4_model_comparison.svg](reports/images/module4_model_comparison.svg).

### Results on synthetic data

| Model | Baseline CV MAE (INR) | Tuned CV MAE (INR) |
| --- | ---: | ---: |
| Linear Regression | 17,944.29 | 17,944.29 |
| Decision Tree | 64,385.05 | 64,385.05 |
| Random Forest | 61,681.30 | 61,681.30 |

The best training-CV model was **Linear Regression** (fit_intercept=False). Its held-out metrics: **MAE ₹17,174.70; RMSE ₹20,614.68; R² 0.9950**. No model showed a reduction in CV MAE from the small tuning search. Results only describe **synthetically generated salaries**, and cannot be used to claim real-world salary prediction performance.

Local tests passed for the 120-record sample, saved-model reload and predictions, missing CSV, invalid salaries, and insufficient valid records. Module 5 will add prediction interfaces, automatic retraining and versioned model filenames.

## Module 5 — Prediction and automatic retraining

**Retrain with the full current CSV:**

```bash
python pipeline.py
```

Or use another CSV (with the required columns `age`, `department`, `job_title`, `years_of_experience`, and numeric annual-INR `salary`):

```bash
python pipeline.py data/updated_employees.csv
```

Each invocation loads the dataset, cleans it, runs the Module 4 5-fold cross-validation and tuning procedure, selects the best estimator **without selecting on held-out test data**, then refits that estimator on *all* validated records for future prediction. Every run creates a **new** timestamp-and-random-suffix artifact at `models/salary_model_<version>.joblib` and a matching `reports/salary_model_<version>.json` with row count, dataset SHA-256, chosen model name, and held-out evaluation metrics. Previously saved files are not overwritten. It does not monitor files continuously; rerun the command after adding records.

**Make a prediction using the most recent saved version:**

```bash
python src/model_prediction.py --age 29 --department Engineering --job-title "Data Analyst" --experience 5
```

Choose an older version if needed with `--model models/salary_model_<version>.joblib`. These predictions are **annual INR estimates**.

**Module 5 local validation:** The first pipeline run trained and saved a model on 120 synthetic rows. A second run created a second distinct model file; adding a new record to the CSV and running again trained on 121 records and saved a third version without overwriting either earlier version. Reloading a model and predicting for a 29-year-old Engineering Data Analyst with 5 years' experience returned an illustrative annual salary of approximately **₹8,76,592**. Missing CSV, missing model and invalid age tests failed gracefully. No Pytest was used.

**Important limitations:** All numbers reflect a deliberately synthetic dataset; do not use the model for real compensation decisions. The public GitHub repository stores *source code*, not the generated `.joblib` model binaries. Those are created in the execution environment where `pipeline.py` is run. GitHub alone does not automatically execute this pipeline, train new models, or permanently store execution-environment artifacts. Do not publish original employee personal information. Mixed currency salary strings need to be converted to one unit before training.
