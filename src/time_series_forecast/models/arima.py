"""ARIMA model for forecasting price levels."""

import numpy as np

from time_series_forecast.models.arma import ARMA


def ARIMA(prices, p, q, steps, target):
    """Fit ARIMA(p, 1, q) to one price column and forecast future prices."""
    log_prices = np.log(prices[target].values)
    log_returns = np.diff(log_prices)

    bias, ar_weights, ma_weights, innovations, result = ARMA(
        log_returns, p, q
    )

    all_returns = list(log_returns)
    all_innovations = list(innovations)
    forecast_returns = []

    for _ in range(steps):
        t = len(all_returns)
        next_return = bias

        for i in range(1, min(p, t) + 1):
            next_return += ar_weights[i - 1] * all_returns[t - i]

        for j in range(1, min(q, t) + 1):
            next_return += ma_weights[j - 1] * all_innovations[t - j]

        forecast_returns.append(next_return)
        all_returns.append(next_return)
        all_innovations.append(0)

    forecast_log_prices = log_prices[-1] + np.cumsum(forecast_returns)
    forecast_prices = np.exp(forecast_log_prices)
    return forecast_prices, bias, ar_weights, ma_weights, result
