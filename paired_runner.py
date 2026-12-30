"""Paired SAR experiments on a common network, covariates and response."""

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_config import cfg as BASE_CONFIG
from inference_core import (
    assemble_sandwich,
    inference_sensitivities,
    prepare_inference_polynomial,
    raw_inference_queries,
)
from privacy_config import SUITE, configure_privacy
from source import estimation, generation, reporting, settings
from source.reporting import write_json

ROOT = Path(__file__).resolve().parent


def load_shared():
    """Expose the same simulation hooks used by the separate network sweeps."""
    functions = (
        settings.resolve_large_cfg,
        settings.gdp_delta,
        settings.epsilon_delta_to_mu,
        generation.screen_reference_sbm_fast,
        generation._generate_samples,
        generation.fixed_neumann_response,
        estimation.prepare_quadratic,
        estimation.standard_normals,
        estimation.fit_with_noise_switch,
        estimation.average_trace_error_bound,
    )
    return {function.__name__: function for function in functions}


def default_config():
    """Copy the editable settings before adding the inference design."""
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["run"].update(replicates=100, report_dir=str(ROOT), reuse_saved_results=True)
    cfg["inference"] = dict(
        epsilon_fraction=0.5,
        delta_fraction=0.5,
        squared_mu_query_shares=[1 / 6, 1 / 6, 1 / 6, 1 / 4, 1 / 4],
        query_names=[
            "H_beta_beta",
            "H_beta_rho",
            "H_rho_rho",
            "residual_fourth_moment",
            "mean_diagonal_G_squared",
        ],
        eigenvalue_floor=1e-4,
        H_projection=False,
        J_projection=True,
        correction="last_update_variance_beta_5_rho_1.5",
        G_approximation="fixed_cubic_Chebyshev",
        confidence_level=0.95,
    )
    cfg["log_degree"] = dict(kappa=0.5, blocks=20, within_between_ratio=10.0)
    configure_privacy(cfg)
    return cfg


def log_degree_probabilities(n, kappa=0.5, blocks=20, ratio=10.0):
    """Match the expected degree to kappa * log(n) by bisection."""
    m = n // blocks
    target = kappa * np.log(n)

    def expected(out):
        qi = -np.expm1((m * (m + 1) // 2) * np.log1p(-2 * ratio * out / (m * m)))
        qo = -np.expm1((m * m) * np.log1p(-out / (m * m)))
        return (m - 1) * qi + (n - m) * qo

    lo, hi = 0.0, 1 / ratio
    for _ in range(100):
        mid = (lo + hi) / 2
        if expected(mid) < target:
            lo = mid
        else:
            hi = mid
    out = (lo + hi) / 2
    return n * ratio * out, n * out, float(target)


def scenario_plan(cfg, network, n):
    """Build the privacy scenarios for a single network size."""
    base_updates = int(np.floor(0.2 * np.log(n) ** 2)) + 1
    return [
        dict(
            suite=SUITE,
            N=n,
            rho=0.2,
            cr=0.5,
            epsilon_total=epsilon,
            terms=cfg["computing"]["y_neumann_terms"],
            beta_initial=[0.01, 0.01],
            base_updates=base_updates,
            T_multiplier=1.8,
            updates=int(np.ceil(base_updates * 1.8)),
        )
        for epsilon in cfg["epsilon_total_values"]
    ]


def effective_config(cfg, scene, network, ns):
    """Resolve the graph, clipping bounds and the two stage budgets."""
    group = copy.deepcopy(cfg)
    group["setting"].update(N=scene["N"], rho_true=scene["rho"])
    group["tuning"]["epsilon_total"] = scene["epsilon_total"]
    group["tuning"]["cr"] = scene["cr"]
    group["tuning"]["beta_initial"] = scene["beta_initial"]
    group["tuning"]["rho_initial"] = 0.01
    group["tuning"]["num_updates"] = scene["updates"]
    group["computing"]["convergence_tol"] = None
    group["computing"]["y_neumann_terms"] = scene["terms"]
    if network == "log_degree":
        design = cfg["log_degree"]
        inside, outside, _ = log_degree_probabilities(
            scene["N"], design["kappa"], design["blocks"], design["within_between_ratio"]
        )
        group["setting"].update(sbm_within_coefficient=inside, sbm_between_coefficient=outside)
    coefficient = group["tuning"].get("cy_log_coefficient")
    if coefficient is not None:
        group["tuning"]["cy"] = float(coefficient) * np.sqrt(2 * np.log(scene["N"]))
    c = ns["resolve_large_cfg"](group)
    epsinf = c["epsilon_total"] * cfg["inference"]["epsilon_fraction"]
    deltainf = c["delta_total"] * cfg["inference"]["delta_fraction"]
    muinf = ns["epsilon_delta_to_mu"](epsinf, deltainf)
    shares = np.asarray(cfg["inference"]["squared_mu_query_shares"])
    assert shares.shape == (5,) and np.isclose(shares.sum(), 1.0) and (shares > 0).all()
    c.update(
        epsilon_inference=epsinf,
        delta_inference=deltainf,
        mu_inference=muinf,
        mu_inference_queries=muinf * np.sqrt(shares),
    )
    c["mu_joint"] = float(np.hypot(c["mu"], muinf))
    c["joint_delta_at_total_epsilon"] = ns["gdp_delta"](c["epsilon_total"], c["mu_joint"])
    assert c["epsilon_est"] + epsinf <= c["epsilon_total"] + 1e-12
    assert c["delta_est"] + deltainf <= c["delta_total"] * (1 + 1e-12)
    assert c["joint_delta_at_total_epsilon"] <= c["delta_total"] * (1 + 1e-9)
    return c


def evaluate_inference(prepared, fit, c, cfg, rep, scene_number, mode):
    """Use a separate inference draw and the last applied update variance."""
    theta = fit["estimates"]
    s = float(fit["private_variances"][-1])
    query = raw_inference_queries(prepared, theta, s)
    sens, bounds = inference_sensitivities(theta, s, c["N"], c["cy"], c["cx"], c["K"])
    query.update(
        n=c["N"], m4_upper=bounds["residual_fourth_upper"], d_upper=bounds["diag_square_upper"]
    )
    sd = sens / c["mu_inference_queries"] if mode == "DP" else np.zeros(5)
    seed = np.random.SeedSequence([c["seed"], rep, 60, scene_number])
    p = c["p"]
    z = np.random.default_rng(seed).normal(size=p * (p + 1) // 2 + p + 3)
    eta = np.r_[np.repeat(c["eta_beta"], c["p"]), c["eta_rho"]]
    last_variance = (eta * fit["gradient_noise_sd"][-1]) ** 2
    out = assemble_sandwich(
        query, theta, s, sd, z, last_variance, c["cr"], cfg["inference"]["eigenvalue_floor"]
    )
    out.update(
        sensitivities=sens,
        query_noise_sd=sd,
        last_update_variance=last_variance,
        raw_H_rr=query["rr"],
        raw_H_br=query["br"],
        raw_m4=query["m4"],
        raw_d=query["d"],
    )
    return out


def _replicate_data(c, rep, shared):
    """Prepare each network once for every scenario and both noise modes."""
    n = c["N"]
    rng = np.random.default_rng(np.random.SeedSequence([c["seed"], rep, 10]))
    W, graph = shared["screen_reference_sbm_fast"](
        n,
        c["K"],
        c["blocks"],
        c["within_coefficient"],
        c["between_coefficient"],
        rng,
        c["max_network_attempts"],
    )
    X, errors = shared["_generate_samples"](c, rep)
    prepared = prepare_inference_polynomial(W, X, np.zeros(n))
    rhs = np.einsum("ni,i->n", X, c["beta_true"], optimize=False) + errors
    return prepared, graph, rhs


def _response(prepared, c, rhs, shared):
    raw, bound = shared["fixed_neumann_response"](
        prepared["W"], c["rho_true"], rhs, c["y_neumann_terms"]
    )
    y = np.clip(raw, -c["cy"], c["cy"])
    stats = shared["prepare_quadratic"](prepared["X"], y, prepared["W"])
    return y, stats, bound, float(np.mean(abs(raw) > c["cy"]))


def _run_group(cfg, network, n, shared, output, totals, started):
    """Fit one group and checkpoint its trajectories before the next group."""
    sweeps = cfg["sweeps"]
    modes = sweeps.get("modes_to_run", ["DP", "NoNoise"])
    scenes = scenario_plan(cfg, network, n)
    configs = [effective_config(cfg, scene, network, shared) for scene in scenes]
    collected = [{mode: [] for mode in modes} for _ in scenes]
    seed_index = sweeps.get("seed_n_values", sweeps["n_values"]).index(n)
    scene_number = (0 if network == "original" else 1000) + 10 * seed_index
    repeats = cfg["run"]["replicates"]
    rows, intervals, domains = [], [], []
    print(f"Network={network}, N={n:,}, scenarios={len(scenes)}, replicates={repeats}", flush=True)
    for rep in range(1, repeats + 1):
        prepared, graph, rhs = _replicate_data(configs[0], rep, shared)
        responses = {}
        for scene, c, runs in zip(scenes, configs, collected):
            key = (c["rho_true"], c["y_neumann_terms"], c["cy"])
            if key not in responses:
                responses[key] = _response(prepared, c, rhs, shared)
            prepared["y"], stats, error_bound, fraction = responses[key]
            domains.append(
                dict(
                    suite=scene["suite"],
                    N=n,
                    rho_true=scene["rho"],
                    replicate=rep,
                    mean_degree=graph["mean_degree"],
                    maximum_degree=int(np.diff(prepared["W"].indptr).max()),
                    actual_W_column_bound=graph["max_column_sum"],
                    K=c["K"],
                    isolated_fraction=graph["isolated_rows"] / n,
                    network_attempts=graph["network_attempts"],
                    Y_clipping_fraction=fraction,
                    y_series_error_bound=error_bound,
                    W2_nnz=prepared["W2_nnz"],
                    W3_nnz=prepared["W3_nnz"],
                )
            )
            z_theta, z_sigma = shared["standard_normals"](c, rep)
            for mode in modes:
                fit = shared["fit_with_noise_switch"](
                    stats,
                    prepared["moments"],
                    c,
                    z_theta,
                    z_sigma,
                    mode,
                    trace_error=shared["average_trace_error_bound"],
                )
                infer = evaluate_inference(prepared, fit, c, cfg, rep, scene_number, mode)
                runs[mode].append((fit, infer))
                records, interval = reporting.fit_records(scene, c, mode, rep, fit, infer)
                rows.extend(records)
                intervals.append(interval)

        totals["done"] += 1
        if rep % 10 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"  {rep}/{repeats}  networks {totals['done']}/{totals['count']}  elapsed {elapsed:.1f}s",
                flush=True,
            )
            write_json(
                output / "progress.json",
                dict(
                    network=network,
                    N=n,
                    replicate=rep,
                    networks_done=totals["done"],
                    elapsed_seconds=elapsed,
                ),
            )

    calibrations = []
    for scene, c, runs in zip(scenes, configs, collected):
        folder = reporting.scenario_folder(output, scene["suite"], n, scene["rho"])
        reporting.save_fits(folder, runs, c)
        calibrations.append(reporting.calibration_record(scene, c))
    return rows, intervals, domains, calibrations


def summarize(records):
    return reporting.summarize(records, ROOT / "results")


def run_experiments(cfg):
    """Run all configured groups and return the aggregate tables and output path."""
    started = time.perf_counter()
    shared = load_shared()
    output = ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "cfg.json", cfg)
    sweeps = cfg["sweeps"]
    families = sweeps.get("network_families", ["original", "log_degree"])
    repeats = cfg["run"]["replicates"]
    totals = dict(done=0, count=len(families) * len(sweeps["n_values"]) * repeats)
    tables = {"replicate_inference": [], "rho_intervals": [], "domain_checks": []}
    calibrations = []
    for network in families:
        for n in sweeps["n_values"]:
            rows, intervals, domains, budgets = _run_group(
                cfg, network, n, shared, output, totals, started
            )
            calibrations.extend(budgets)
            for name, records in zip(tables, (rows, intervals, domains)):
                tables[name].extend(records)
                pd.DataFrame(tables[name]).to_csv(
                    output / f"{name}.csv", index=False, encoding="utf-8-sig"
                )

    summary = summarize(pd.DataFrame(tables["replicate_inference"]))
    diagnostics = reporting.rho_diagnostics(pd.DataFrame(tables["rho_intervals"]))
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    diagnostics.to_csv(output / "rho_diagnostics.csv", index=False, encoding="utf-8-sig")
    write_json(output / "privacy_calibration.json", calibrations)
    done = dict(
        status="completed",
        replicates=repeats,
        datasets=len(tables["domain_checks"]),
        fits=len(tables["rho_intervals"]),
        elapsed_seconds=time.perf_counter() - started,
        parameter_summary_rows=len(summary),
        all_intervals_unclipped=True,
        all_private_scales_use_exact_GDP=True,
    )
    write_json(output / "completion.json", done)
    return dict(summary=summary, rho_diagnostics=diagnostics, output_directory=output)


if __name__ == "__main__":
    run_experiments(default_config())
