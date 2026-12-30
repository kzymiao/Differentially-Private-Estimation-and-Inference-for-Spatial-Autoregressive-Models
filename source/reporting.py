"""Replicate records, simulation summaries and diagnostic files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference_reference import Z95

GROUP = ["suite", "N", "rho_true", "rho_radius", "mode"]
FIT_FIELDS = (
    "estimates",
    "paths",
    "gradients",
    "gradient_noise_sd",
    "candidates",
    "private_variances",
    "raw_variances",
    "variance_noise_sd",
    "actual_updates",
    "final_gradient",
)
INFERENCE_FIELDS = (
    "se",
    "se_uncorrected",
    "lower",
    "upper",
    "H",
    "J",
    "H_projected",
    "J_projected",
    "H_eigenvalues",
    "J_eigenvalues",
    "sensitivities",
    "query_noise_sd",
    "last_update_variance",
    "private_m4",
    "private_d",
)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=_jsonable), encoding="utf-8")


def scenario_folder(output, suite, n, rho):
    return output / suite / f"N_{n}_rho_{rho:.1f}".replace(".", "p")


def stack_variable_length(values):
    """Pad a stopped trajectory only after its final update."""
    values = [np.asarray(v) for v in values]
    if len({v.shape for v in values}) == 1:
        return np.asarray(values)
    result = np.full((len(values), max(map(len, values))) + values[0].shape[1:], np.nan)
    for i, value in enumerate(values):
        result[i, : len(value)] = value
    return result


def save_fits(folder, collected, config):
    folder.mkdir(parents=True, exist_ok=True)
    for mode, items in collected.items():
        arrays = {key: stack_variable_length([fit[key] for fit, _ in items]) for key in FIT_FIELDS}
        arrays.update(
            {
                "inference_" + key: np.array([infer[key] for _, infer in items])
                for key in INFERENCE_FIELDS
            }
        )
        np.savez_compressed(folder / f"{mode}.npz", **arrays)
    write_json(folder / "effective_cfg.json", config)


def calibration_record(scene, c):
    keys = [
        "updates",
        "epsilon_est",
        "delta_est",
        "mu_est",
        "epsilon_inference",
        "delta_inference",
        "mu_inference",
        "mu_inference_queries",
        "mu_joint",
        "joint_delta_at_total_epsilon",
        "delta_total",
    ]
    values = dict(c, updates=c["T"], mu_est=c["mu"])
    return dict(
        suite=scene["suite"],
        N=c["N"],
        rho_true=scene["rho"],
        rho_radius=c["cr"],
        **{key: values[key] for key in keys},
    )


def fit_records(scene, c, mode, rep, fit, infer):
    """Return one record per coefficient and a separate rho interval record."""
    labels = dict(
        suite=scene["suite"],
        N=c["N"],
        rho_true=scene["rho"],
        rho_radius=c["cr"],
        mode=mode,
        replicate=rep,
    )
    estimate = fit["estimates"]
    lower, upper = infer["lower"], infer["upper"]
    covered = (lower <= c["truth"]) & (upper >= c["truth"])
    uncorrected = abs(estimate - c["truth"]) <= Z95 * infer["se_uncorrected"]
    rows = []
    for j, param in enumerate(c["names"]):
        ratio = np.nan
        if mode == "DP":
            ratio = float(np.median(abs(fit["gradients"][:, j]) / fit["gradient_noise_sd"][:, j]))
        rows.append(
            dict(
                **labels,
                parameter=param,
                truth=c["truth"][j],
                estimate=estimate[j],
                se=infer["se"][j],
                se_uncorrected=infer["se_uncorrected"][j],
                lower=lower[j],
                upper=upper[j],
                interval_length=infer["width"][j],
                covered=bool(covered[j]),
                covered_uncorrected=bool(uncorrected[j]),
                gradient_noise_ratio=ratio,
                last_update_variance=infer["last_update_variance"][j],
            )
        )
    interval = dict(
        **labels,
        estimate=estimate[-1],
        se=infer["se"][-1],
        lower=lower[-1],
        upper=upper[-1],
        length=infer["width"][-1],
        H_projection=bool(infer["H_projection"]),
        J_projection=bool(infer["J_projection"]),
        H_min_eigenvalue=float(infer["H_eigenvalues"].min()),
        J_min_eigenvalue=float(infer["J_eigenvalues"].min()),
        **{k: v for k, v in infer.items() if k.startswith("rho_")},
    )
    return rows, interval


def summarize(records, output):
    """Pool gradient ratios over both updates and replicates for each parameter."""
    rows = []
    ratios = {}
    keys = GROUP + ["parameter"]
    for key, frame in records.groupby(keys, sort=False):
        r = dict(zip(keys, key))
        truth = float(frame.truth.iloc[0])
        estimate = frame.estimate.to_numpy()
        ratio = np.nan
        if r["mode"] == "DP" and frame.gradient_noise_ratio.notna().any():
            folder = scenario_folder(output, r["suite"], int(r["N"]), r["rho_true"])
            if folder not in ratios:
                with np.load(folder / "DP.npz") as saved:
                    pooled = abs(saved["gradients"]) / saved["gradient_noise_sd"]
                    ratios[folder] = np.median(pooled, axis=(0, 1))
            index = -1 if r["parameter"] == "rho" else int(r["parameter"][4:]) - 1
            ratio = float(ratios[folder][index])
        r.update(
            replicates=len(frame),
            truth=truth,
            mean_estimate=float(estimate.mean()),
            bias=float(estimate.mean() - truth),
            sd=float(estimate.std(ddof=1)),
            rmse=float(np.sqrt(np.mean((estimate - truth) ** 2))),
            mean_se=float(frame.se.mean()),
            median_se=float(frame.se.median()),
            max_se=float(frame.se.max()),
            mean_se_uncorrected=float(frame.se_uncorrected.mean()),
            cp95=float(frame.covered.mean()),
            cp95_uncorrected=float(frame.covered_uncorrected.mean()),
            mean_interval_length=float(frame.interval_length.mean()),
            median_interval_length=float(frame.interval_length.median()),
            median_gradient_noise_ratio=ratio,
        )
        rows.append(r)
    return pd.DataFrame(rows)


def rho_diagnostics(intervals):
    metrics = [
        "rho_width_gt_parameter_range",
        "rho_contains_parameter_range",
        "rho_exits_parameter_range",
        "rho_width_gt_two",
        "rho_contains_minus1_plus1",
        "rho_exits_minus1_plus1",
        "H_projection",
        "J_projection",
    ]
    groups = intervals.groupby(GROUP)
    diagnostics = groups[metrics].mean()
    diagnostics["mean_length"] = groups.length.agg(lambda values: values.mean())
    diagnostics["median_length"] = groups.length.median()
    diagnostics["maximum_length"] = groups.length.max()
    return diagnostics.reset_index()
