# Independent price-action evaluation

This is a post-thesis, AI-assisted reproducibility extension, not a reconstruction of the submitted results. The original source and PDFs are unchanged. It implements the original three-class mapping and 2% / three-observation label horizon with a separate, deliberately simple evaluation pipeline.

## Run locally

Tested with Python 3.12.16 and the direct package versions in the requirements file.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
python -m research.evaluation
```

The direct dependencies are pinned; transitive dependencies are not locked. The local run used SciPy 1.17.0, joblib 1.5.3 and threadpoolctl 3.6.0.

## Method and data provenance

The fixture is generated entirely in code from a seeded NumPy random generator, with mildly autocorrelated log returns, a constructed OHLC range and independent random volume. No actual historical market data, exchange calendar, account data or credentials are used. Simulated dates are daily UTC timestamps, including weekends, not an actual instrument's trading sessions. Feature values use completed bars only, and labels use the close three observations ahead. The last three unlabeled rows and the initial 99 warm-up rows are excluded.

The resulting rows are split chronologically 60/20/20; any training or validation observation with a label horizon reaching the next partition is purged. The test set remains untouched during fitting. The majority-class classifier and logistic regression are fixed in advance, with scaling fitted only on training data via a pipeline. No resampling or hyperparameter search is performed. Metrics include class counts, accuracy, macro-F1 and confusion matrices in sell/hold/buy order.

## Observed synthetic run

Default seed 42, 2,400 generated bars, 2,298 eligible samples, 6 purged across boundaries.

| Partition | Dates (simulated) | Rows | Sell / hold / buy |
| --- | --- | ---: | --- |
| Train | 2020-04-09 – 2024-01-13 | 1,375 | 321 / 728 / 326 |
| Validation | 2024-01-17 – 2025-04-17 | 457 | 151 / 238 / 68 |
| Test | 2025-04-21 – 2026-07-24 | 460 | 118 / 222 / 120 |

| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority | 0.5208 | 0.2283 | 0.4826 | 0.2170 |
| Logistic regression | 0.5164 | 0.2270 | 0.4848 | 0.2954 |

The logistic model predicted no sell cases on the held-out sample. Its small accuracy difference from the majority baseline is not evidence of useful trading performance. The command prints full confusion matrices and label-end dates for auditability.

## Limitations

This validates the evaluation mechanics on a single simulated series, not the thesis's XGBoost model, cross-symbol behaviour, market execution or real returns. Features include absolute price levels as in the original code; stationarity and cross-asset generalization require further study. Results are one seed and one split, not a confidence interval. There is no backtest, transaction-cost assumption or investment recommendation. Real licensed data and walk-forward comparisons would be required for a separate empirical study.
