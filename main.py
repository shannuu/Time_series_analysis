"""Start the price forecasting pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from time_series_forecast.pipeline import run_pipeline


TICKER = "AAPL"


if __name__ == "__main__":
    run_pipeline(TICKER)
