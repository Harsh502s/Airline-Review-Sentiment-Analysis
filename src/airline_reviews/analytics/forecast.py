"""Monthly positive-share forecasts with a rolling-origin backtest against naive.

Usage: python -m airline_reviews.analytics.forecast
"""

import logging
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..models.common import load_clean, write_json
from .monthly import monthly

HORIZON = 3


def naive(y: pd.Series, h: int) -> np.ndarray:
    """Repeat the last observed month."""
    return np.repeat(y.dropna().iloc[-1], h)


def mean12(y: pd.Series, h: int) -> np.ndarray:
    """Mean of the last 12 observed months."""
    return np.repeat(y.dropna().iloc[-12:].mean(), h)


def arima(y: pd.Series, h: int) -> np.ndarray:
    """ARIMA(0,1,1), i.e. exponential smoothing; gaps are handled by the Kalman filter."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(y.to_numpy(), order=(0, 1, 1)).fit(disp=False)
    return np.clip(fit.forecast(h), 0, 1)


def prophet(y: pd.Series, h: int) -> np.ndarray:
    """Prophet with yearly seasonality."""
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)
    model = Prophet(weekly_seasonality=False, daily_seasonality=False)
    model.fit(pd.DataFrame({"ds": y.index.to_timestamp(), "y": y.to_numpy()}))
    future = pd.DataFrame({"ds": pd.period_range(y.index[-1] + 1, periods=h, freq="M").to_timestamp()})
    return np.clip(model.predict(future)["yhat"].to_numpy(), 0, 1)


MODELS = {"naive": naive, "mean12": mean12, "arima_011": arima, "prophet": prophet}


def backtest(y: pd.Series, models: dict = MODELS, folds: int = 12, h: int = HORIZON,
             step: int = 1) -> pd.DataFrame:
    """Absolute errors per model, fold and horizon. Each fit sees only months before its origin."""
    rows = []
    for fold in range(folds):
        cut = len(y) - h - fold * step
        train, actual = y.iloc[:cut], y.iloc[cut:cut + h].to_numpy()
        for name, fn in models.items():
            for k, err in enumerate(np.abs(fn(train, h) - actual)):
                if not np.isnan(err):
                    rows.append({"model": name, "fold": fold, "h": k + 1, "abs_error": float(err)})
    return pd.DataFrame(rows)


def eligible(series: pd.DataFrame, months: int = 60, coverage: float = 0.9) -> list[str]:
    """Airlines whose last `months` months are at least `coverage` observed."""
    end = series["month"].max()
    out = []
    for airline, g in series.groupby("airline"):
        tail = g[g["month"] > end - months]["positive_share"]
        if len(tail) == months and tail.notna().mean() >= coverage:
            out.append(airline)
    return out


def main() -> None:
    """Backtest on source A and write 3-month forecasts from the best model per airline."""
    df = load_clean()
    series = monthly(df[df["source"] == "A"])
    airlines = eligible(series)
    errors, shares = [], {}
    for airline in airlines:
        y = series[series["airline"] == airline].set_index("month")["positive_share"]
        shares[airline] = y
        errors.append(backtest(y).assign(airline=airline))
    errors = pd.concat(errors)
    overall = errors.groupby("model")["abs_error"].mean()
    # paired over airlines: does the model beat naive?
    by_airline = errors.groupby(["airline", "model"])["abs_error"].mean().unstack()
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(by_airline), (2000, len(by_airline)))
    vs_naive = {}
    for name in MODELS:
        if name != "naive":
            d = (by_airline[name] - by_airline["naive"]).to_numpy()
            vs_naive[name] = {"mae_minus_naive": float(d.mean()),
                              "ci95": [float(v) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])],
                              "airlines_better_than_naive": int((d < 0).sum())}
    best = overall.idxmin()  # one model for all airlines, so no per-airline cherry-picking
    forecasts = {a: {str(y.index[-1] + k + 1): float(v) for k, v in enumerate(MODELS[best](y, HORIZON))}
                 for a, y in shares.items()}
    write_json("forecast.json", {
        "target": "monthly share of positive reviews (source A, months with >=5 reviews)",
        "airlines": len(airlines), "folds": 12, "horizon_months": HORIZON,
        "mae": overall.to_dict(),
        "mae_by_horizon": errors.groupby(["model", "h"])["abs_error"].mean().unstack().to_dict("index"),
        "vs_naive": vs_naive, "best_model": best,
        "mae_by_airline": by_airline.to_dict("index"), "forecasts": forecasts})
    print(len(airlines), "airlines", overall.round(4).to_dict(), vs_naive)


if __name__ == "__main__":
    main()
