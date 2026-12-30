"""Run the price forecasting steps together."""

import pandas as pd

from time_series_forecast.data import load_prices
from time_series_forecast.diagnostics import check_stationarity
from time_series_forecast.evaluation import (
    mean_absolute_error,
    root_mean_squared_error,
    train_test_split,
)
from time_series_forecast.models.arima import ARIMA
from time_series_forecast.plotting import plot_acf_pacf, plot_forecast
from time_series_forecast.preprocessing import stationarize


def run_pipeline(ticker, period="1y", test_size=5):
    """Forecast the latest prices and compare them with held-out prices."""
    prices = load_prices(ticker, period)

    if test_size <= 0 or test_size >= len(prices):
        raise ValueError("test_size must be between 1 and the number of price rows")

    train, test = train_test_split(prices, test_size)
    returns = stationarize(train)
    check_stationarity(returns[ticker])
    plot_acf_pacf(returns[ticker])

    p = int(input("Choose the AR order p: "))
    q = int(input("Choose the MA order q: "))

    forecast_values, bias, ar_weights, ma_weights, _ = ARIMA(
        train, p=p, q=q, steps=len(test), target=ticker
    )

    actual = test[ticker]
    forecast = pd.Series(forecast_values, index=test.index, name="Forecast")

    mae = mean_absolute_error(actual, forecast)
    rmse = root_mean_squared_error(actual, forecast)

    print(f"ARIMA bias: {bias}")
    print(f"AR weights: {ar_weights}")
    print(f"MA weights: {ma_weights}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    plot_forecast(test.index, actual, forecast, ticker)

    return {
        "actual": actual,
        "forecast": forecast,
        "mae": mae,
        "rmse": rmse,
    }
