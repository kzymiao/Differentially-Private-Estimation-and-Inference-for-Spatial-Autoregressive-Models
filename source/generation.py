"""Generate a screened sparse SBM and synthetic SAR observations."""

import time

import numpy as np
from scipy import sparse


def generate_reference_sbm_fast(
    n, blocks=20, within_coefficient=40.0, between_coefficient=4.0, rng=None
):
    """Sample block pairs with replacement, then drop self-loops and duplicate edges."""
    if int(n) != n or int(blocks) != blocks or n < 2 or blocks < 1 or n % blocks:
        raise ValueError("n must be >=2 and divisible by the positive block count")
    n, blocks = int(n), int(blocks)
    within, between = float(within_coefficient) / n, float(between_coefficient) / n
    if not 0 <= within <= 1 or not 0 <= between <= 1:
        raise ValueError("Within/between coefficients divided by n must be in [0,1]")
    rng = np.random.default_rng(rng)
    started = time.perf_counter()
    m = n // blocks
    rows, cols = [], []
    sampled_edges = 0
    for i in range(blocks):
        for j in range(i, blocks):
            trials = m * (m + 1) // 2 if i == j else m * m
            count = int(rng.binomial(trials, within if i == j else between))
            if count == 0:
                continue
            sampled_edges += count
            edge_ids = rng.integers(0, m * m, size=count, dtype=np.int64)
            u = i * m + edge_ids // m
            v = j * m + edge_ids % m
            if i == j:
                keep = u != v
                u, v = u[keep], v[keep]
            rows.extend((u, v))
            cols.extend((v, u))
    if rows:
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        W = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
        W.sum_duplicates()
        W.data.fill(1.0)
    else:
        W = sparse.csr_matrix((n, n), dtype=float)
    degree = np.diff(W.indptr)
    inv_degree = np.divide(1.0, degree, out=np.zeros(n), where=degree > 0)
    W.data *= np.repeat(inv_degree, degree)
    actual_K = float(np.asarray(W.sum(axis=0)).max())
    metadata = dict(
        generator="reference_equal_block_SBM_vectorized_same_distribution",
        n=n,
        blocks=blocks,
        within_coefficient=float(within_coefficient),
        between_coefficient=float(between_coefficient),
        mean_degree=float(degree.mean()),
        max_column_sum=actual_K,
        isolated_rows=int(np.sum(degree == 0)),
        undirected_edges=W.nnz // 2,
        sampled_pairs_before_loop_and_duplicate_removal=sampled_edges,
        graph_generation_seconds=time.perf_counter() - started,
    )
    return W, metadata


def screen_reference_sbm_fast(
    n, K, blocks=20, within_coefficient=40.0, between_coefficient=4.0, rng=None, max_attempts=2000
):
    rng = np.random.default_rng(rng)
    started = time.perf_counter()
    rejected_bounds = []
    for attempt in range(1, int(max_attempts) + 1):
        W, metadata = generate_reference_sbm_fast(
            n, blocks, within_coefficient, between_coefficient, rng
        )
        if metadata["max_column_sum"] <= K:
            metadata.update(
                K=float(K),
                network_attempts=attempt,
                rejected_column_sums=rejected_bounds,
                screened_graph_generation_seconds=time.perf_counter() - started,
            )
            return W, metadata
        rejected_bounds.append(metadata["max_column_sum"])
    raise RuntimeError(f"No network passed max column sum <= {K} in {max_attempts} attempts")


def _generate_samples(c, replicate):
    rng = np.random.default_rng(np.random.SeedSequence([c["seed"], replicate, 20]))
    n, p = c["N"], c["p"]
    if c["X_distribution"] == "normal":
        X = rng.normal(0.0, c["X_normal_sd"], size=(n, p))
    else:
        # These draws set the error stream even when uniform X replaces the proposals.
        X = np.empty((n, p))
        pending = np.arange(n)
        for _ in range(c["max_X_sampling_rounds"]):
            if not len(pending):
                break
            proposal = rng.normal(0.0, c["X_normal_sd"], size=(len(pending), p))
            good = np.linalg.norm(proposal, axis=1) <= c["cx"]
            X[pending[good]] = proposal[good]
            pending = pending[~good]
        if len(pending):
            raise RuntimeError("Bounded Gaussian sampling failed. Check cx and X_normal_sd.")
    E = rng.normal(0.0, np.sqrt(c["sigma2_true"]), size=n)
    if c["X_distribution"] == "uniform_l2_ball":
        ur = np.random.default_rng(np.random.SeedSequence([c["seed"], replicate, 40]))
        direction = ur.normal(size=(n, p))
        length = np.linalg.norm(direction, axis=1)
        while np.any(length == 0):
            bad = length == 0
            direction[bad] = ur.normal(size=(bad.sum(), p))
            length = np.linalg.norm(direction, axis=1)
        radius = c["cx"] * ur.random(n) ** (1 / p)
        X = direction / length[:, None] * radius[:, None]
    return X, E


def fixed_neumann_response(W, rho_true, rhs, terms=25):
    """Compute the truncated SAR response and its geometric remainder bound."""
    rho = float(rho_true)
    if not abs(rho) < 1 or int(terms) < 1:
        raise ValueError("Require |rho_true|<1 and a positive fixed term count.")
    rhs = np.asarray(rhs, dtype=float).ravel()
    term = rhs.copy()
    response = rhs.copy()
    for _ in range(1, int(terms)):
        term = rho * (W @ term)
        response += term
    error_bound = float(np.max(abs(rhs)) * abs(rho) ** int(terms) / (1 - abs(rho)))
    return response, error_bound
