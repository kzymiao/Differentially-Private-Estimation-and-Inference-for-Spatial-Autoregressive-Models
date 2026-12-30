"""Run paired SBM simulations in parallel across sample sizes."""

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from time import perf_counter

# Set the thread limits before loading numerical libraries in each process.
for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"

import pandas as pd

import paired_runner as runner
from privacy_config import EPSILON_TOTAL, EST_EPS_FRACTION, INF_EPS_FRACTION, configure_privacy

NSIZES = [100_000, 200_000, 500_000]
REPLICATES = 500
WORKERS = 2
OUTPUT = Path(__file__).resolve().parent / "output"
TABLES = ("summary", "rho_diagnostics", "replicate_inference", "rho_intervals", "domain_checks")


def experiment_config(n_values, replicates):
    """Build the active sweep and preserve the seed order across subsets."""
    cfg = runner.default_config()
    cfg["tuning"].update(
        beta_initial=[0.01, 0.01], rho_initial=0.01, cy_log_coefficient=0.70, num_updates=None
    )
    configure_privacy(cfg)
    cfg["computing"]["convergence_tol"] = None
    cfg["run"].update(replicates=replicates, reuse_saved_results=False, N_values=list(n_values))
    cfg["sweeps"].update(
        n_values=list(n_values),
        seed_n_values=NSIZES,
        network_families=["log_degree"],
        modes_to_run=["DP", "NoNoise"],
    )
    cfg.update(T_multipliers=[1.8], Y_threshold_multiplier=1.4)
    return cfg


def run_one_n(n, cfg, output):
    """Recompute the privacy budget for one sample size in its own worker."""
    cfg = deepcopy(cfg)
    cfg["sweeps"]["n_values"] = [n]
    cfg["setting"]["N"] = n
    configure_privacy(cfg)
    runner.ROOT = output / f"N_{n}"
    runner.ROOT.mkdir(parents=True, exist_ok=True)
    cfg["run"]["report_dir"] = str(runner.ROOT)
    return runner.run_experiments(cfg)["output_directory"]


def combine_results(paths, results):
    """Merge each table in a deterministic order and label the summary."""
    results.mkdir(exist_ok=True)
    for name in TABLES:
        frames = [pd.read_csv(path / f"{name}.csv") for path in paths]
        frame = pd.concat(frames, ignore_index=True)
        keys = [key for key in ("N", "mode", "parameter", "replicate") if key in frame]
        frame.sort_values(keys).to_csv(results / f"{name}.csv", index=False, encoding="utf-8-sig")

    # Retain the original CSV round trip before appending the design columns.
    summary = pd.read_csv(results / "summary.csv")
    summary["epsilon_total"] = EPSILON_TOTAL
    summary["delta_total"] = 10.0 / summary["N"].astype(float).pow(1.1)
    summary["T_multiplier"] = 1.8
    summary["Y_threshold_multiplier"] = 1.4
    summary["estimation_fraction"] = EST_EPS_FRACTION
    summary["inference_fraction"] = INF_EPS_FRACTION
    summary.to_csv(results / "summary.csv", index=False, encoding="utf-8-sig")
    return summary


def main(n_values=NSIZES, replicates=REPLICATES, workers=WORKERS, output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    cfg = experiment_config(n_values, replicates)
    (output / "cfg.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    paths = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_one_n, n, cfg, output): n for n in sorted(n_values, reverse=True)}
        for job in as_completed(jobs):
            paths.append(Path(job.result()))
            print(f"Completed N={jobs[job]:,} in {perf_counter() - started:.1f}s", flush=True)

    summary = combine_results(paths, output / "results")
    columns = [
        "N",
        "mode",
        "parameter",
        "mean_estimate",
        "bias",
        "mean_se",
        "sd",
        "rmse",
        "cp95",
        "median_gradient_noise_ratio",
    ]
    print(summary[columns].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
