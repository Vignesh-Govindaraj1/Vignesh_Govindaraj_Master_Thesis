# Data-Driven Trading Strategies

Master's thesis repository by Vignesh Govindaraj, MSc Applied Information and Data Science, Hochschule Luzern.

This work explores financial market data, technical indicators, supervised learning and news sentiment for a research-oriented trading analytics application. The original academic submission and source files are preserved alongside the documentation.

## Thesis

- [Full thesis (PDF)](Vignesh_Govindaraj_Master_Thesis.pdf)
- [Short version (PDF)](Vignesh_Govindaraj_Master_Thesis_Short_Version.pdf)

## Implementation

| Component | Source | Purpose |
| --- | --- | --- |
| Market data ingestion | [Broad_market_data.py](Python_Html_files/Data_Scrapping/Broad_market_data.py) | Import market symbol data from CSV into PostgreSQL. |
| Price-action model | [train_priceaction.py](Python_Html_files/Final_models/train_priceaction.py) | Construct rolling and lagged features, label price movements, and train an XGBoost classifier. |
| Support and resistance | [Support_model.py](Python_Html_files/Final_models/Support_model.py) | Identify candidate levels from historical OHLCV observations. |
| News sentiment | [Market_sentiment.py](Python_Html_files/Final_models/Market_sentiment.py) | Retrieve headlines and classify their sentiment using FinBERT. |
| Research application | [app.py](Python_Html_files/Final_models/app.py) | Flask application for charting, analytics and model outputs. |
| Web interface | [HTML templates](Python_Html_files/html) | Templates retained from the original application. |

The primary data flow is market observations to feature construction, price-movement classification and model artifacts, with support/resistance and news sentiment as separate analytical components. PostgreSQL supplies historical observations to the research scripts and application.

### Price-action features

The training script calculates return and rolling volatility, RSI, moving averages, Bollinger Bands, average true range, log volume, price range, and lagged prices/volumes. Its original target uses a three-observation forward horizon and a 2% price-movement threshold, mapping outcomes to sell, hold and buy classes.

See the thesis for the original research context; this README does not claim independently reproduced model performance or trading returns.

## Reproduction status

The repository is an academic research snapshot, not yet a standalone installation. The existing scripts depend on a PostgreSQL database, historical one-minute OHLCV data, symbol CSVs, optional external market/news services, and locally generated model artifacts. The database contents, complete schema, locked dependencies and trained model files are not included in the repository.

The main Python dependencies used by the source include pandas, NumPy, psycopg2, SQLAlchemy, scikit-learn, imbalanced-learn, XGBoost, Flask, Flask-Bcrypt, Flask-SQLAlchemy, Flask-Login, python-dotenv, matplotlib, requests, Beautiful Soup, PyTorch, transformers and kiteconnect. Compatible versions have not yet been verified.

Several scripts read database configuration from `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER` and `DB_PASS`. Never commit real connection details, application secrets or broker credentials. The original Flask application also expects a local template directory and runtime data; it should not be deployed publicly as-is.

For a syntax-only check, from the repository root:

```bash
python -m compileall -q Python_Html_files
```

This does not validate the environment, train a model or test application behaviour.

## Independent reproducibility extension

The [synthetic-data evaluation](research/README.md) provides a standalone, tested example of chronological splitting, label-horizon purging, training-only scaling and baseline comparison. It is not a reproduction of the thesis results and does not require the original database.

## Research limitations and next steps

The original training script is retained for academic traceability. The following items should be resolved in a separately validated research revision before its evaluation is used as evidence of prospective performance:

- Use chronological train/validation/test boundaries, with a gap for forward-looking labels.
- Fit preprocessing and apply class resampling only on training data (within each validation fold where applicable).
- Exclude observations whose forward price is unavailable instead of treating them as hold labels.
- Establish deterministic sample data, dependency versions, a database schema and automated regression tests.
- Evaluate against simple baselines and report out-of-sample results with transaction costs where relevant.
- Separate local development configuration from deployment, and verify template and model-artifact paths.

This repository is for research and technical demonstration. It is not a production brokerage or automated trading system.
