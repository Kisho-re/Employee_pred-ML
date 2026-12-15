# Model artifacts

Run `python pipeline.py` at the repository root to train and save a new version here:

`salary_model_YYYYMMDDTHHMMSSffffffZ_<random>.joblib`

Each pipeline execution generates a **new unique model filename**. Previous versions remain intact; the latest version is selected by `src/model_prediction.py` unless `--model` specifies a different version.

For each model, `reports/salary_model_<version>.json` records a small metadata summary. The artifacts are **local outputs**, excluded from GitHub. GitHub contains the scripts required to recreate them. To retain generated models across sessions, run the pipeline in a persistent local environment or upload the artifacts to an appropriate private storage service. Only load models produced by a trusted source, since `joblib.load` can execute code when reading untrusted files.
