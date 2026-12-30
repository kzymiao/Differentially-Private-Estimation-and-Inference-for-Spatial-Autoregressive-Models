"""Projected QMLE updates with paired parameter and variance noise."""

import numpy as np


def standard_normals(c, replicate):
    """Draw the initial variance noise, then alternate parameter and variance draws."""
    rng = np.random.default_rng(np.random.SeedSequence([c["seed"], replicate, 30]))
    z_theta = np.empty((c["T"], c["p"] + 1))
    z_sigma = np.empty(c["T"] + 1)
    z_sigma[0] = rng.normal()
    for t in range(c["T"]):
        z_theta[t] = rng.normal(size=c["p"] + 1)
        z_sigma[t + 1] = rng.normal()
    return z_theta, z_sigma


def state_bounds(theta, c):
    """Compute node sensitivities on the average-gradient scale."""
    r = abs(theta[-1])
    b = np.linalg.norm(theta[:-1])
    R, cx, K, n = c["cy"], c["cx"], c["K"], c["N"]
    F = R + cx * b
    Ce = F + r * R
    beta_without_variance = (2 * cx * R + cx * cx * b + r * (2 + 4 * K) * cx * R) / n
    rho_data_without_variance = ((2 + 4 * K) * R * F + r * (1 + 8 * K) * R * R) / n
    rho_trace = (1 + 2 * K) * (1 / (1 - r) ** 2 - 1) / n
    variance = min((Ce * Ce + 8 * K * r * Ce * R) / n, c["sigma2_upper"] - c["sigma2_lower"])
    return beta_without_variance, rho_data_without_variance, rho_trace, variance


def project_corrected(theta, c):
    out = np.asarray(theta, dtype=float).copy()
    norm = np.linalg.norm(out[:-1])
    if norm > c["cb"]:
        out[:-1] *= c["cb"] / norm
    out[-1] = np.clip(out[-1], -c["cr"], c["cr"])
    return out


def prepare_quadratic(X, y_clipped, W):
    y = np.asarray(y_clipped, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    Wy = np.asarray(W @ y).ravel()
    Z = np.column_stack((X, Wy))
    return dict(
        G=np.einsum("ni,nj->ij", Z, Z, optimize=False),
        h=np.einsum("ni,n->i", Z, y, optimize=False),
        yy=float(np.einsum("n,n->", y, y, optimize=False)),
        n=len(y),
    )


def raw_variance_and_data_score(theta, private_variance, stats):
    theta = np.asarray(theta, dtype=float)
    product = np.einsum("ij,j->i", stats["G"], theta, optimize=False)
    raw_variance = (
        stats["yy"] - 2 * float(np.sum(theta * stats["h"])) + float(np.sum(theta * product))
    ) / stats["n"]
    # Tiny negative roundoff can arise only at essentially zero residual.
    raw_variance = max(0.0, raw_variance)
    data_score = (stats["h"] - product) / private_variance
    return float(raw_variance), data_score


def trace_neumann6(rho, moments):
    """Evaluate the fixed six-moment trace approximation."""
    rho = float(rho)
    if abs(rho) >= 1:
        raise ValueError("Require |rho|<1.")
    return float(rho * np.polynomial.polynomial.polyval(rho, np.asarray(moments)[2:7]))


def average_trace_error_bound(rho, moments):
    """Rigorous absolute error bound for trace_neumann6/N (roundoff excluded)."""
    r = abs(float(rho))
    if r >= 1:
        raise ValueError("Require |rho|<1.")
    return float(r**6 / (1 - r) * moments[6] / moments[0])


def estimate_corrected_large(
    stats, moments, c, z_theta, z_sigma, trace_error=average_trace_error_bound
):
    """Update beta, rho and the clipped residual variance using six trace moments."""
    p, T = c["p"], c["T"]
    tolerance = c.get("convergence_tol")
    stable = 0
    if tolerance is not None:
        if not tolerance > 0 or c["convergence_patience"] < 1:
            raise ValueError("Stopping tolerance and patience must be positive.")
        if np.any(z_theta) or np.any(z_sigma):
            raise ValueError("Early stopping is restricted to noiseless fits.")
    theta = np.r_[c["beta_initial"], c["rho_initial"]].astype(float)
    eta = np.r_[np.repeat(c["eta_beta"], p), c["eta_rho"]]
    mu_beta, mu_rho, mu_sigma = c["mu_steps"]
    mu_vec = np.r_[np.repeat(mu_beta, p), mu_rho]
    paths = [theta.copy()]
    gradients, noise_sd, candidates, sensitivities = [], [], [], []
    sigmas, raw_sigmas, sigma_sd, trace_bounds, trace_values = [], [], [], [], []
    for t in range(T + 1):
        db, dr, dt, dv = state_bounds(theta, c)
        raw, data_score_without_variance = raw_variance_and_data_score(theta, 1.0, stats)
        s_sd = dv / mu_sigma
        private_s = float(
            np.clip(
                np.clip(raw, c["sigma2_lower"], c["sigma2_upper"]) + s_sd * z_sigma[t],
                c["sigma2_lower"],
                c["sigma2_upper"],
            )
        )
        sigmas.append(private_s)
        raw_sigmas.append(raw)
        sigma_sd.append(s_sd)
        if t == T:
            break
        trace = trace_neumann6(theta[-1], moments)
        trace_bound = trace_error(theta[-1], moments)
        score = data_score_without_variance / private_s
        score[-1] -= trace
        g = -score / c["N"]
        if tolerance is not None and t > 0:
            last_change = float(np.max(abs(paths[-1] - paths[-2])))
            stable = stable + 1 if np.max(abs(g)) < tolerance and last_change < tolerance else 0
            if stable >= c["convergence_patience"]:
                break
        ds = np.r_[np.repeat(db / private_s, p), dt + dr / private_s]
        sd = ds / mu_vec
        candidate = theta - eta * g + eta * sd * z_theta[t]
        theta = project_corrected(candidate, c)
        if not np.isfinite(theta).all():
            raise FloatingPointError("Nonfinite QMLE iterate.")
        gradients.append(g)
        noise_sd.append(sd)
        candidates.append(candidate)
        sensitivities.append(ds)
        paths.append(theta.copy())
        trace_bounds.append(trace_bound)
        trace_values.append(trace / c["N"])
    last_score = data_score_without_variance / private_s
    last_score[-1] -= trace_neumann6(theta[-1], moments)
    final_gradient = -last_score / c["N"]
    return dict(
        estimates=theta,
        paths=np.array(paths),
        gradients=np.array(gradients),
        gradient_noise_sd=np.array(noise_sd),
        candidates=np.array(candidates),
        private_variances=np.array(sigmas),
        raw_variances=np.array(raw_sigmas),
        variance_noise_sd=np.array(sigma_sd),
        sensitivities=np.array(sensitivities),
        average_trace_error_bounds=np.array(trace_bounds),
        average_trace_values=np.array(trace_values),
        actual_updates=len(gradients),
        final_gradient=final_gradient,
    )


def fit_with_noise_switch(
    stats, moments, c, z_theta, z_sigma, mode, trace_error=average_trace_error_bound
):
    """Use identical iterations for both modes and zero both noise streams for NoNoise."""
    if mode not in {"DP", "NoNoise"}:
        raise ValueError("mode must be DP or NoNoise.")
    noisy = mode == "DP"
    fit = estimate_corrected_large(
        stats,
        moments,
        c,
        z_theta if noisy else np.zeros_like(z_theta),
        z_sigma if noisy else np.zeros_like(z_sigma),
        trace_error,
    )
    # Preserve nominal scales separately from the noise applied to the fit.
    fit["nominal_gradient_noise_sd"] = fit["gradient_noise_sd"].copy()
    fit["nominal_variance_noise_sd"] = fit["variance_noise_sd"].copy()
    if not noisy:
        fit["gradient_noise_sd"][:] = 0.0
        fit["variance_noise_sd"][:] = 0.0
    return fit
