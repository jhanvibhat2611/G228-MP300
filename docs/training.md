# Model training and viva notes

Install the service dependencies plus the recorded MLflow version:

```sh
python -m pip install -r requirements-training.txt
```

The repository already contains completed training, its SQLite registry and
both registered artifacts. Do not delete or replace these to demonstrate the
project. `python -m src.mp300.train` deliberately refuses to train when its
registered model already exists. To reproduce training, use a separate scratch
copy with the original CSVs, source and findings template but without the
existing mlflow.db or generated models. This creates new run IDs; do not copy
those results over the submission's recorded runs.

The cleaner runs once on raw training data. The eight FEATURE_COLUMNS exclude
billing leakage and the target. We compare Ridge, random forest and histogram
gradient boosting on the same chronological 800/200 split. Ridge has the lowest
validation MAE (0.197802 GB versus 0.285933 and 0.222757), so we refit it on all
1,000 cleaned training rows as v1. Category encoding is inside the saved
pipeline, so the API passes a DataFrame directly to predict.

V2 uses those 1,000 rows plus the first 210 later rows sorted by date, record_id
and original order. Both models are compared on the same remaining 90 rows.
V1 MAE is 0.7742215992 GB; v2 is 0.5727945150 GB. The 26.02% reduction exceeds
12%, so the registry champion is version 2. models/model.joblib holds the
serving pipeline. The monitoring command verifies its holdout predictions
against the registered champion without retraining or modifying the registry.

Each of the five MLflow runs records an MAE and the SHA-256 of the untouched
train.csv. The training code writes only the tracking section of findings.
