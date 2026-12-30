"""Resolve sample-size-dependent constants and Gaussian noise scales."""

import copy
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr


def gdp_delta(epsilon, mu):
    if mu == 0:
        return 0.0
    log_first = float(log_ndtr(mu / 2.0 - epsilon / mu))
    log_second = epsilon + float(log_ndtr(-mu / 2.0 - epsilon / mu))
    return float(np.exp(log_first) * -np.expm1(min(0.0, log_second - log_first)))


def epsilon_delta_to_mu(epsilon, delta):
    lo, hi = 0.0, 1.0
    while gdp_delta(epsilon, hi) < delta:
        hi *= 2.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if gdp_delta(epsilon, mid) <= delta:
            lo = mid
        else:
            hi = mid
    return lo


def resolve_cfg(config):
    """Validate the model and compute clipping bounds, step counts and noise weights."""
    d, t, run = config["setting"], config["tuning"], config["run"]
    method = config["estimator"]
    if method not in {"corrected", "original"}:
        raise ValueError("The estimator must be 'corrected' or 'original'.")
    n, p, blocks = int(d["N"]), int(d["p"]), int(d["blocks"])
    reps, seed = int(run["replicates"]), int(run["seed"])
    if n < 2 or p < 1 or blocks < 1 or n % blocks or reps < 1 or seed < 0:
        raise ValueError(
            "Check N, p, block count, replicates and seed. N must be divisible by the block count."
        )
    beta_true = np.asarray(d["beta_true"], dtype=float)
    if beta_true.shape != (p,) or not np.isfinite(beta_true).all():
        raise ValueError("beta_true must have p finite entries.")
    rho_true, sigma2_true = float(d["rho_true"]), float(d["sigma2_true"])
    if not abs(rho_true) < 1 or not sigma2_true > 0:
        raise ValueError("Require abs(rho_true) < 1 and sigma2_true > 0.")
    cy = 0.5 * np.sqrt(2 * np.log(n)) if t["cy"] is None else float(t["cy"])
    cx = 0.5 * np.sqrt(p) if t["cx"] is None else float(t["cx"])
    cb = 0.8 * np.sqrt(p) if t["cb"] is None else float(t["cb"])
    cr, K = float(t["cr"]), float(t["K"])
    K_original = 0.1 * np.log(n) if t["K_original"] is None else float(t["K_original"])
    lower, upper = float(t["sigma2_lower"]), float(t["sigma2_upper"])
    eta_beta, eta_rho = float(t["eta_beta"]), float(t["eta_rho"])
    T = (
        int(np.floor(0.2 * np.log(n) ** 2)) + 1
        if t["num_updates"] is None
        else int(t["num_updates"])
    )
    if min(cy, cx, cb, eta_beta, eta_rho, lower, K_original) <= 0:
        raise ValueError(
            "Clipping radii, step sizes, the lower variance bound and K_original must be positive."
        )
    if not 0 < cr < 1 or K < 1 or upper <= lower or T < 1:
        raise ValueError(
            "Require 0 < cr < 1, K >= 1, ordered variance bounds and at least one update."
        )
    beta_initial = np.asarray(t["beta_initial"], dtype=float)
    if beta_initial.ndim == 0:
        beta_initial = np.full(p, float(beta_initial))
    rho_initial = float(t["rho_initial"])
    if (
        beta_initial.shape != (p,)
        or not np.isfinite(beta_initial).all()
        or np.linalg.norm(beta_initial) > cb
        or abs(rho_initial) > cr
    ):
        raise ValueError("Check the initial parameter dimensions and projection bounds.")
    epsilon_total = float(t["epsilon_total"])
    delta_total = 10 / n**1.1 if t["delta_total"] is None else float(t["delta_total"])
    fraction = float(t["estimation_fraction"])
    delta_fraction = float(t.get("estimation_delta_fraction", fraction))
    allocation = np.asarray(t["privacy_allocation"], dtype=float)
    if (
        not epsilon_total > 0
        or not 0 < delta_total < 1
        or not 0 < fraction <= 1
        or not 0 < delta_fraction <= 1
    ):
        raise ValueError("Check epsilon, delta and the stage fractions.")
    if (
        allocation.shape != (3,)
        or np.any(allocation <= 0)
        or not np.isclose(allocation.sum(), 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError("The three positive estimation weights must sum to one.")
    dist = d["X_distribution"]
    if dist not in {"uniform_l2_ball", "truncated_normal", "normal"}:
        raise ValueError("Use uniform_l2_ball, truncated_normal or normal for X_distribution.")
    if method == "corrected" and (dist == "normal" or not d["screen_W"]):
        raise ValueError(
            "The corrected estimator requires bounded covariates and network screening."
        )
    within, between = float(d["sbm_within_coefficient"]), float(d["sbm_between_coefficient"])
    if min(within, between) < 0 or max(within, between) / n > 1:
        raise ValueError("The SBM coefficients divided by N must be probabilities.")
    normal_sd = float(d["X_normal_sd"])
    if not normal_sd > 0:
        raise ValueError("X_normal_sd must be positive.")
    max_network = int(run["max_network_attempts"])
    max_x = int(run["max_X_sampling_rounds"])
    if min(max_network, max_x) < 1:
        raise ValueError("Sampling limits must be positive.")
    c = dict(
        N=n,
        p=p,
        blocks=blocks,
        replicates=reps,
        seed=seed,
        estimator=method,
        beta_true=beta_true,
        rho_true=rho_true,
        sigma2_true=sigma2_true,
        X_distribution=dist,
        X_normal_sd=normal_sd,
        within_coefficient=within,
        between_coefficient=between,
        screen_W=bool(d["screen_W"]),
        cy=float(cy),
        cx=float(cx),
        cb=float(cb),
        cr=cr,
        K=K,
        K_original=float(K_original),
        sigma2_lower=lower,
        sigma2_upper=upper,
        eta_beta=eta_beta,
        eta_rho=eta_rho,
        T=T,
        beta_initial=beta_initial,
        rho_initial=rho_initial,
        epsilon_total=epsilon_total,
        delta_total=delta_total,
        estimation_fraction=fraction,
        epsilon_est=epsilon_total * fraction,
        delta_est=delta_total * delta_fraction,
        estimation_delta_fraction=delta_fraction,
        allocation=allocation,
        report_dir=Path(run["report_dir"]).expanduser().resolve(),
        use_report_data=bool(run["use_report_data"]),
        use_cache=bool(run["use_cache"]),
        cache_dir=run["cache_dir"],
        output_dir=run["output_dir"],
        save_results=bool(run["save_results"]),
        progress=bool(run["progress"]),
        max_network_attempts=max_network,
        max_X_sampling_rounds=max_x,
    )
    c["truth"] = np.r_[beta_true, rho_true]
    c["names"] = [f"beta{j+1}" for j in range(p)] + ["rho"]
    c["mu"] = (
        epsilon_delta_to_mu(c["epsilon_est"], c["delta_est"]) if method == "corrected" else None
    )
    c["mu_steps"] = (
        c["mu"] * np.sqrt(allocation / np.array([T, T, T + 1])) if c["mu"] is not None else None
    )
    return c


def resolve_large_cfg(config):
    config = copy.deepcopy(config)
    if config["estimator"] != "corrected":
        raise ValueError("This experiment requires the corrected estimator.")
    n = int(config["setting"]["N"])
    coefficient = float(config["tuning"]["K_log_coefficient"])
    if not np.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("K_log_coefficient must be finite and positive.")
    if config["tuning"]["K"] is None:
        config["tuning"]["K"] = coefficient * np.log(n)
    c = resolve_cfg(config)
    if int(config["computing"]["trace_order"]) != 6:
        raise ValueError("The sparse trace approximation requires trace_order=6.")
    terms = int(config["computing"]["y_neumann_terms"])
    if terms < 1:
        raise ValueError("y_neumann_terms must be positive.")
    c.update(
        K_log_coefficient=coefficient,
        trace_order=6,
        y_neumann_terms=terms,
        N_values=[int(v) for v in config["run"]["N_values"]],
    )
    c["convergence_tol"] = config["computing"].get("convergence_tol")
    c["convergence_patience"] = int(config["computing"].get("convergence_patience", 3))
    return c
