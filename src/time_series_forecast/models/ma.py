"""Moving average model fitted to AR residuals."""

import numpy as np
from scipy.optimize import minimize


def MA(residuals, q):
    """Fit an MA(q) model and return its mean, weights, and innovations."""
    values = np.asarray(residuals)

    def get_innovations(parameters):
        mean = parameters[0]
        weights = parameters[1:]
        innovations = np.zeros(len(values))

        for t in range(len(values)):
            innovations[t] = values[t] - mean

            for j in range(1, min(q, t) + 1):
                innovations[t] -= weights[j - 1] * innovations[t - j]

        return innovations

    def loss_function(parameters):
        innovations = get_innovations(parameters)
        return np.sum(innovations ** 2)

    starting_parameters = np.zeros(q + 1)
    result = minimize(loss_function, starting_parameters, method="BFGS")

    mean = result.x[0]
    weights = result.x[1:]
    innovations = get_innovations(result.x)
    return mean, weights, innovations, result
