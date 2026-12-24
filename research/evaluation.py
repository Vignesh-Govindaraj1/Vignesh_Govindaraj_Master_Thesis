"""Independent, synthetic-data evaluation of the thesis price-action task."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = [0, 1, 2]  # Sell, Hold, Buy (same mapping as the thesis)
FEATURES = [
    "close", "volume", "volatility", "rsi", "ma_20", "ma_50", "ma_100",
    "bollinger_upper", "bollinger_lower", "atr_14", "log_volume", "price_range",
    "close_lag1", "close_lag2", "close_lag3", "vol_lag1", "vol_lag2", "vol_lag3",
]


def synthetic_ohlcv(n=2400, seed=42):
    """One simulated asset; successive observations are not actual market bars."""
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    returns = np.zeros(n)
    noise = rng.normal(0, 0.012, n)
    # Mild autocorrelation provides a controlled, imperfect signal.
    for i in range(1, n):
        returns[i] = 0.35 * returns[i - 1] + noise[i]
    close = 100 * np.exp(np.cumsum(returns))
    opening = np.r_[close[0], close[:-1]]
    spread = rng.uniform(0.001, 0.01, n)
    return pd.DataFrame({
        "open": opening,
        "high": np.maximum(opening, close) * (1 + spread),
        "low": np.minimum(opening, close) * (1 - spread),
        "close": close,
        "volume": rng.integers(100, 10000, n),
    }, index=pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC"))


def add_features(bars):
    """Use current and past bars only; inputs are ordered, completed OHLCV bars."""
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ValueError("expected a DatetimeIndex")
    if not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError("bars must be strictly chronological")
    required = ["open", "high", "low", "close", "volume"]
    values = bars[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("OHLCV must be finite, with positive prices and nonnegative volume")
    if ((bars.high < bars[["open", "close"]].max(axis=1)) |
            (bars.low > bars[["open", "close"]].min(axis=1))).any():
        raise ValueError("inconsistent OHLC bounds")

    df = bars.copy()
    df["volatility"] = df.close.pct_change().rolling(10).std()
    delta = df.close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = (100 * gain / (gain + loss)).mask((gain + loss) == 0, 50)
    for window in (20, 50, 100):
        df[f"ma_{window}"] = df.close.rolling(window).mean()
    band = 2 * df.close.rolling(20).std()
    df["bollinger_upper"] = df.ma_20 + band
    df["bollinger_lower"] = df.ma_20 - band
    true_range = pd.concat([
        df.high - df.low, (df.high - df.close.shift()).abs(),
        (df.low - df.close.shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"] = true_range.rolling(14).mean()
    df["log_volume"] = np.log1p(df.volume)
    df["price_range"] = df.high - df.low
    for lag in (1, 2, 3):
        df[f"close_lag{lag}"] = df.close.shift(lag)
        df[f"vol_lag{lag}"] = df.volume.shift(lag)
    return df


def label_data(df, threshold=0.02, forward=3):
    """Label before dropping warm-up rows so horizons refer to original bars."""
    if not isinstance(forward, int) or forward < 1 or not 0 < threshold < 1:
        raise ValueError("forward must be a positive integer and threshold in (0, 1)")
    future_close = df.close.shift(-forward)
    result = df.copy()
    result["target"] = np.select(
        [future_close < df.close * (1 - threshold),
         future_close > df.close * (1 + threshold)], [0, 2], default=1
    )
    result["label_end"] = df.index.to_series().shift(-forward)
    return result.dropna(subset=FEATURES + ["label_end"])


def chronological_split(data):
    """60/20/20 chronological split; purge labels crossing either next boundary."""
    if not data.index.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError("data must be chronological and unique")
    first = int(len(data) * 0.6)
    second = int(len(data) * 0.8)
    if not 0 < first < second < len(data):
        raise ValueError("insufficient observations for three splits")
    train = data.iloc[:first]
    validation = data.iloc[first:second]
    test = data.iloc[second:]
    train = train[train.label_end < validation.index[0]]
    validation = validation[validation.label_end < test.index[0]]
    if any(part.empty for part in (train, validation, test)):
        raise ValueError("insufficient observations after purging label overlap")
    return train, validation, test


def score(model, fold):
    prediction = model.predict(fold[FEATURES])
    target = fold.target
    return {
        "accuracy": float(accuracy_score(target, prediction)),
        "macro_f1": float(f1_score(target, prediction, labels=LABELS,
                                  average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(target, prediction, labels=LABELS).tolist(),
    }


def evaluate(n=2400, seed=42):
    data = label_data(add_features(synthetic_ohlcv(n, seed)))
    train, validation, test = chronological_split(data)
    # Both models are fixed in advance. No validation/test fitting or resampling.
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }
    metrics = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train.target)
        metrics[name] = {"validation": score(model, validation), "test": score(model, test)}
    return {
        "seed": seed, "generated_bars": n, "eligible_rows": len(data),
        "purged_rows": len(data) - len(train) - len(validation) - len(test),
        "splits": {
            name: {
                "rows": len(part), "start": part.index[0].isoformat(),
                "end": part.index[-1].isoformat(),
                "last_label_end": part.label_end.max().isoformat(),
                "class_counts": [int((part.target == label).sum()) for label in LABELS],
            } for name, part in zip(("train", "validation", "test"), (train, validation, test))
        },
        "label_order": ["sell", "hold", "buy"],
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.bars, args.seed), indent=2))
