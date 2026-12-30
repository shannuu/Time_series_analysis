"""Plot actual prices and forecast prices."""

import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


def plot_acf_pacf(series, lags=20):
    """Show ACF and PACF plots for a time series."""
    figure, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_acf(series, lags=lags, ax=axes[0])
    plot_pacf(series, lags=lags, method="ywm", ax=axes[1])
    axes[0].set_title("ACF")
    axes[1].set_title("PACF")
    figure.tight_layout()
    plt.show()


def plot_forecast(dates, actual, forecast, ticker):
    """Show a plot comparing actual prices with forecast prices."""
    plt.figure(figsize=(10, 5))
    plt.plot(dates, actual, label="Actual")
    plt.plot(dates, forecast, label="Forecast")
    plt.title(f"{ticker} price forecast")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.show()
