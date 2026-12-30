"""Split data and measure forecast errors."""

import numpy as np


def train_test_split(prices, test_size):
    """Split prices by date, keeping the latest rows for testing."""
    split_at = len(prices) - test_size
    return prices.iloc[:split_at], prices.iloc[split_at:]


def mean_absolute_error(actual, forecast):
    """Return the average absolute forecast error."""
    return np.mean(np.abs(np.asarray(actual) - np.asarray(forecast)))


def root_mean_squared_error(actual, forecast):
    """Return the square root of the average squared forecast error."""
    errors = np.asarray(actual) - np.asarray(forecast)
    return np.sqrt(np.mean(errors ** 2))
