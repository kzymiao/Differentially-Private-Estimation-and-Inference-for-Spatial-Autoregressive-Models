"""Wang and Song (2024) least squares and a Gaussian noise variant."""

import numpy as np


def lse_estimate(X, Y, W):
    """Return the unperturbed coefficients in (rho, beta) order."""
    design = np.column_stack((W.dot(Y), X))
    theta = np.linalg.inv(design.T.dot(design)).dot(design.T).dot(Y)
    return theta, None


def _budgets(epsilon, p, q):
    return p * epsilon, (1 - p) * epsilon, (1 - p) * (1 - q) * epsilon


def _functional_estimate(X, Y, W, draw, scales):
    """Perturb five statistics in the original draw order. Return (beta, rho)."""
    d = X.shape[1]
    WY = W.dot(Y)
    s_rr, s_r, s_br, s_b, s_bb = scales
    rr = WY.T.dot(WY) + draw(0, s_rr)
    r = Y.T.dot(WY) + draw(0, s_r)
    br = X.T.dot(WY).reshape(d, 1) + draw(0, s_br, size=(d, 1))
    b = X.T.dot(Y).reshape(d, 1) + draw(0, s_b, size=(d, 1))
    noise = draw(0, s_bb, size=(d, d))
    bb = X.T.dot(X) + (noise + noise.T) / 2
    matrix = np.block([[bb, br], [br.T, rr]])
    return np.linalg.solve(matrix, np.vstack((b, r))), None, None


def lse_dp_estimate(X, Y, W, epsilon=1.0, c3=1.0, p=0.5, q=0.7):
    """Functional mechanism with Laplace noise."""
    d = X.shape[1]
    eps1, eps2, eps3 = _budgets(epsilon, p, q)
    scales = (
        (4 * c3 + 2) / eps1,
        (4 + 2 * c3) / eps1,
        (4 + 2 * c3) * d / eps2,
        2 * d / eps3,
        2 * (d**2) / eps3,
    )
    return _functional_estimate(X, Y, W, np.random.laplace, scales)


def lse_dp_gaussian_estimate(X, Y, W, epsilon=1.0, delta=1e-5, c3=1.0, p=0.5, q=0.7):
    """Gaussian variant using the supplied per-entry sensitivity bounds."""
    eps1, eps2, eps3 = _budgets(epsilon, p, q)

    def scale(sensitivity, eps):
        if eps <= 1e-10:
            return 1e10
        return sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / eps

    scales = (
        scale(4 * c3 + 2, eps1),
        scale(4 + 2 * c3, eps1),
        scale(4 + 2 * c3, eps2),
        scale(2.0, eps3),
        scale(2.0, eps3),
    )
    return _functional_estimate(X, Y, W, np.random.normal, scales)
