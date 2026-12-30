"""Checks for time-series properties."""

import warnings

from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss


def check_stationarity(series, significance_level=0.05):
    """Run ADF and KPSS tests and return whether both support stationarity."""
    adf_result = adfuller(series, result_object=True)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InterpolationWarning)
        kpss_result = kpss(
            series, regression="c", nlags="auto", result_object=True
        )

    adf_p_value = adf_result.pvalue
    kpss_p_value = kpss_result.pvalue

    print(f"ADF p-value: {adf_p_value:.4f}")
    if kpss_result.statistic < kpss_result.critical_values["10%"]:
        print("KPSS p-value: > 0.1000")
    elif kpss_result.statistic > kpss_result.critical_values["1%"]:
        print("KPSS p-value: < 0.0100")
    else:
        print(f"KPSS p-value: {kpss_p_value:.4f}")

    is_stationary = (
        adf_p_value < significance_level
        and kpss_p_value > significance_level
    )

    if is_stationary:
        print("The tests support treating this series as stationary.")
    else:
        print("The tests do not both support stationarity.")

    return is_stationary
