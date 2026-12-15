# Employee Salary Prediction (Regression ML)

An entry-level, five-module machine learning project using employee salary data.

## Progress

| Module | Scope | Weight | Status |
| --- | --- | ---: | --- |
| 1 | Data ingestion and validation | 15% | Complete — validated locally |
| 2 | Cleaning, EDA and feature engineering | 25% | Pending |
| 3 | Model training | 20% | Pending |
| 4 | Evaluation and hyperparameter tuning | 25% | Pending |
| 5 | Prediction and versioned retraining pipeline | 15% | Pending |

**Project completion: 15%.**

## Folder layout

- `src/data_ingestion.py` — Module 1: loads and inspects a CSV.
- `data/` — public synthetic sample CSV; original employee CSV stays private.
- `models/` — versioned model output (created during later modules).
- `requirements.txt` — Python dependencies.
- `pipeline.py` and the other `src/` modules will be added in their respective modules.

## Run Module 1

```bash
python -m pip install -r requirements.txt
python src/data_ingestion.py data/sample_employees.csv
```

The supplied sample has only 31 rows and mixed salary formats (INR, USD, LPA). It is suitable for exercising ingestion but not for making reliable salary predictions. Conversion, validation and train/test splitting will be handled in later modules. Do not upload the original employee CSV to a public repository.

## Sample dataset

`data/sample_employees.csv` includes 120 **synthetic** records with `age`, `department`, `job_title`, `years_of_experience` and `salary` (annual INR). These are invented examples, not observations from the uploaded employee dataset. To inspect a private dataset, pass its path explicitly: `python src/data_ingestion.py data/employees.csv`. The original CSV with names, email addresses and phone numbers must not be pushed publicly. Results from synthetic data do not establish real-world salary prediction accuracy.
