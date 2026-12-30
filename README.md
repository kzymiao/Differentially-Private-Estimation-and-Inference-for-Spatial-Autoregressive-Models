# Differentially Private Estimation and Inference for Spatial Autoregressive Models

> Kong, Z., Tao, Y., Huang, D., and Cai, Z. (2025). Differentially Private Estimation and Inference for Spatial Autoregressive Models.

## Overview

Python implementation of DP-QMLE for spatial autoregressive models, including parameter estimation (Algorithm 1) and 95% confidence intervals (Algorithm 2).

## Run

```bash
python -m pip install -r requirements.txt
python run_experiment.py
```

The default experiment runs 500 replications at each of 100,000, 200,000 and 500,000 nodes. Each replication fits DP and NoNoise on the same stochastic block model sample with the same number of updates.

See `output/results/summary.csv` for signed bias, RMSE, standard errors and coverage.

## Repository structure

| File | Purpose |
| --- | --- |
| `run_experiment.py` | Set sample sizes, replications and workers. Run simulations and merge results. |
| `baseline_config.py`, `privacy_config.py` | Set model defaults and split the privacy budget. |
| `paired_runner.py` | Pair estimation and inference across noise settings. |
| `source/` | Generate data, resolve settings, fit DP-QMLE and summarize results. |
| `inference_core.py`, `inference_reference.py` | Compute sparse network statistics, sensitivities and confidence intervals. |
| `function_wangsong.py` | Standalone Wang and Song (2024) Laplace baseline and Gaussian variant. |
