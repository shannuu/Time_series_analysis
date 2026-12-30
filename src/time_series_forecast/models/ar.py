"""Autoregressive model fitted with gradient descent."""

import numpy as np

from time_series_forecast.preprocessing import lag_generator, separate_features_labels


def gradient_descent(weights, bias, learning_rate, labels, features):
    """Update AR weights and bias once using gradient descent."""
    count = len(labels)
    errors = labels - (features @ weights + bias)

    weight_gradient = (-2 / count) * (features.T @ errors)
    bias_gradient = (-2 / count) * errors.sum()

    weights = weights - learning_rate * weight_gradient
    bias = bias - learning_rate * bias_gradient
    return weights, bias


def AR(prices, lag, target, learning_rate=0.5, epochs=20000):
    """Fit an AR model and return its weights, bias, data, and residuals."""
    data = lag_generator(prices, lag, target)
    labels, features = separate_features_labels(data, lag, target)

    weights = np.zeros(lag)
    bias = 0

    for _ in range(epochs):
        weights, bias = gradient_descent(
            weights, bias, learning_rate, labels, features
        )

    residuals = labels - (features @ weights + bias)
    return weights, bias, data, residuals
