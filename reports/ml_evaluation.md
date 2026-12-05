# ML evaluation - SoukElFallah hoarding detector

Synthetic labeled data: 3 warehouses x 90 days, hourly, seed 42 (6480 rows). Test = last 30 days (2160 rows, 27.0% anomalies).
IsolationForest contamination chosen on validation: **0.08**.

## Point metrics (test set)

| Setup | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Rolling Z-Score only | 0.974 | 0.381 | 0.547 | 222 | 6 | 361 |
| IsolationForest only | 0.685 | 0.985 | 0.808 | 574 | 264 | 9 |
| Combined decision (alerts) | 0.984 | 0.954 | 0.969 | 556 | 9 | 27 |
| IsolationForest trained on raw history | 0.965 | 0.235 | 0.378 | 137 | 5 | 446 |

## Episode metrics (test set)

| Setup | Episodes caught | Mean delay (h) | False alarms on market shocks / glitches |
|---|---|---|---|
| Rolling Z-Score only | 5/6 | 5.6 | 0.9% |
| IsolationForest only | 6/6 | 1.3 | 65.4% |
| Combined decision (alerts) | 6/6 | 4.7 | 0.0% |
| IsolationForest trained on raw history | 6/6 | 13.3 | 1.8% |

Combined recall by type: hoarding 0.967, quality drift 0.933.

## 24h price-change forecast (test set, errors in price fraction)

| Forecaster | MAE all | Median AE all | MAE during hoarding |
|---|---|---|---|
| Damped linear trend | 0.0601 | 0.0161 | 0.0691 |
| Naive no-change | 0.0471 | 0.0167 | 0.0712 |
