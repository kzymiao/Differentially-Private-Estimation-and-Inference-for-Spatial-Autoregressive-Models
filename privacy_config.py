"""Split the privacy budget between estimation and inference."""

EPSILON_TOTAL = 1.0
EST_EPS_FRACTION = 0.8
EPSILON_EST = EPSILON_TOTAL * EST_EPS_FRACTION
EPSILON_INF = EPSILON_TOTAL - EPSILON_EST
INF_EPS_FRACTION = EPSILON_INF / EPSILON_TOTAL
SUITE = "eps1_delta10n1p1_T1p8"


def configure_privacy(cfg):
    n = cfg["setting"]["N"]
    delta_total = 10.0 / n**1.1
    delta_est = delta_inf = delta_total / 2
    cfg["tuning"].update(
        epsilon_total=EPSILON_TOTAL,
        delta_total=delta_total,
        estimation_fraction=EST_EPS_FRACTION,
        estimation_delta_fraction=0.5,
    )
    cfg["inference"].update(epsilon_fraction=INF_EPS_FRACTION, delta_fraction=0.5)
    cfg["epsilon_total_values"] = [EPSILON_TOTAL]
    cfg["stage_privacy"] = dict(
        epsilon_est=EPSILON_EST, epsilon_inf=EPSILON_INF, delta_est=delta_est, delta_inf=delta_inf
    )
