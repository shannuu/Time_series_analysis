import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

stocks = ["GOOGL"]
period = 1

data = yf.download(
    tickers=stocks,
    period=f"{period}y",
    auto_adjust=True,
    progress=False
)

prices = data["Close"].copy()


def data_extender(prices, lag, stock):
    for i in range(lag):
        prices[f"Lag{i+1}"] = prices[stock].shift(i+1)

    return prices


def auto_regression(prices, lag, stock, weights, bias, rate):
    prices = data_extender(prices.copy(), lag, stock)
    prices = prices.dropna()

    labels = prices[stock].to_numpy()

    features = prices[
        [f"Lag{i+1}" for i in range(lag)]
    ].to_numpy()

    for i in range(100):
        weights, bias = gradient_descent(
            weights, bias, rate, labels, features
        )

    return weights, bias


def gradient_descent(weights, bias, rate, labels, features):
    n = len(labels)

    predictions = features @ weights + bias
    error = labels - predictions

    gradient_weights = (-2/n) * (features.T @ error)
    gradient_bias = (-2/n) * np.sum(error)

    weights = weights - rate * gradient_weights
    bias = bias - rate * gradient_bias

    return weights, bias


weights, bias = auto_regression(
    prices,
    2,
    "GOOGL",
    np.zeros(2),
    0,
    1e-10
)

print("Weights:", weights)
print("Bias:", bias)