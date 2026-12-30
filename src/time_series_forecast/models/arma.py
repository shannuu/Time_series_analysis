"""Autoregressive moving average model."""

import numpy as np
from scipy.optimize import least_squares


def ARMA(values, p, q):
    """Fit an ARMA(p, q) model and return its parameters and innovations."""
    values = np.asarray(values)

    def get_innovations(parameters):
        bias = parameters[0]
        ar_weights = parameters[1:p + 1]
        ma_weights = parameters[p + 1:p + q + 1]
        innovations = np.zeros(len(values))

        for t in range(len(values)):
            prediction = bias

            for i in range(1, min(p, t) + 1):
                prediction += ar_weights[i - 1] * values[t - i]

            for j in range(1, min(q, t) + 1):
                prediction += ma_weights[j - 1] * innovations[t - j]

            innovations[t] = values[t] - prediction

        return innovations

    starting_parameters = np.zeros(1 + p + q)
    result = least_squares(
        get_innovations, starting_parameters, max_nfev=10000
    )

    bias = result.x[0]
    ar_weights = result.x[1:p + 1]
    ma_weights = result.x[p + 1:p + q + 1]
    innovations = get_innovations(result.x)
    return bias, ar_weights, ma_weights, innovations, result
