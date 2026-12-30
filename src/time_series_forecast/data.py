"""Load historical closing prices."""

import pandas as pd
import yfinance as yf


def load_prices(ticker, period="1y"):
    """Download closing prices for one ticker."""
    data = yf.download(ticker, period=period, auto_adjust=True, progress=False)

    if data.empty:
        raise ValueError(f"No price data found for {ticker}.")

    prices = data["Close"]

    # yfinance may return a one-column DataFrame or a Series for one ticker.
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=ticker)

    prices = prices.dropna()
    prices.index.name = "Date"
    return prices
