"""Prepare price data for time-series models."""

import numpy as np


def stationarize(prices):
    """Convert prices to log returns."""
    return np.log(prices).diff().dropna()


def lag_generator(prices, lag, target):
    """Add previous target values as columns named Lag1, Lag2, and so on."""
    lagged_prices = prices.copy()

    for number in range(1, lag + 1):
        lagged_prices[f"Lag{number}"] = prices[target].shift(number)

    return lagged_prices.dropna()


def separate_features_labels(data, lag, target):
    """Return current target values and their lag columns as arrays."""
    labels = data[target].values
    features = data[[f"Lag{i}" for i in range(1, lag + 1)]].values
    return labels, features
