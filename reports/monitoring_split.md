# MP300 monitoring and promotion results

The monitoring command reads the original train.csv, later.csv, and the
registered Hardik model artifacts already committed to this repository. It does
not retrain models or alter mlflow.db.

later.csv has 300 rows. After sorting by date, then record_id for rows on the
same date, the first 210 rows are the v2 training portion and the last 90 rows
are the shared v1/v2 comparison portion. The boundary falls on 2026-08-10:
record R20210 is in the first portion and R20211 begins the comparison portion.

## Drift

PSI uses ten quantile bins from cleaned training data, with a 0.5-row smoothing
correction for empty bins.

| Feature | PSI |
| --- | ---: |
| age | 0.0318399819 |
| screen_hours | 0.0235447847 |
| apps_installed | 0.0291133091 |
| plan_gb_limit | 2.4249936091 |
| video_minutes | 0.0329912455 |
| wifi_hours | 0.0238390079 |

plan_gb_limit is the most drifted feature.

## Performance and decision

V1 MAE on all later rows is 0.345907 GB for Urban, 0.313328 GB for Semi-urban,
and 1.764566 GB for Rural customers. Rural is the worst-served group.

On the shared last 90 rows, v1 MAE is 0.774222 GB and v2 MAE is 0.572795 GB.
V2 is about 26.0% lower, exceeding the required 12% reduction, so version 2
remains the champion. The holdout output has 250 predictions in source ID order
and exactly the columns record_id,prediction.

The monitoring command checks that the computed promotion decision agrees with
the registered champion alias. Before writing predictions it compares the
serving model against that registered version on every holdout row, then uses
the registered champion for the output. A mismatch stops the command.
