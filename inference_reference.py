"""Sparse SAR inference, sensitivity bounds and sandwich confidence intervals."""

import numpy as np
from scipy import sparse

Z95 = 1.959963984540054
BETA_VARIANCE_MULTIPLIER = 5
RHO_VARIANCE_MULTIPLIER = 1.5


def _pack_statistics(W, X, y, moments, gram, diag2, diag3, w2_nnz, w3_nnz):
    """Attach the covariate powers shared by the full and blockwise methods."""
    powers = [X]
    for _ in range(3):
        powers.append(W @ powers[-1])
    return dict(
        n=int(moments[0]),
        X=X,
        y=y,
        W=W,
        xpowers=np.asarray(powers),
        moments=moments,
        frobenius_gram=gram,
        diag2=diag2,
        diag3=diag3,
        xtx=np.einsum("ni,nj->ij", X, X, optimize=False),
        W2_nnz=w2_nnz,
        W3_nnz=w3_nnz,
    )


def chebyshev_g3(rho):
    """Fixed cubic Chebyshev approximation to x/(1-rho*x) on [-1,1]."""
    rho = float(rho)
    if abs(rho) < 1e-7:
        # These are the stable leading terms of the same Chebyshev series.
        return np.array([-(rho**3) / 8, 1.0, rho, rho * rho])
    a = np.sqrt(1 - rho * rho)
    q = rho / (1 + a)
    c = np.array(
        [(1 / a - 1) / rho, 2 * q / (a * rho), 2 * q * q / (a * rho), 2 * q**3 / (a * rho)]
    )
    return np.polynomial.chebyshev.cheb2poly(c)


def prepare_inference_polynomial(W, X, y):
    """Exact sparse moments/Gram data through W^3, never an n by n dense inverse."""
    W = sparse.csr_matrix(W)
    W2 = (W @ W).tocsr()
    W3 = (W2 @ W).tocsr()
    powers = [None, W, W2, W3]
    n = len(y)
    moments = np.array(
        [
            n,
            0.0,
            float(W2.diagonal().sum()),
            float(W3.diagonal().sum()),
            float(W2.multiply(W2.T).sum()),
            float(W2.multiply(W3.T).sum()),
            float(W3.multiply(W3.T).sum()),
        ]
    )
    gram = np.empty((4, 4))
    gram[0, 0] = n
    for k in range(1, 4):
        gram[0, k] = gram[k, 0] = moments[k]
    for i in range(1, 4):
        for j in range(i, 4):
            gram[i, j] = gram[j, i] = float(powers[i].multiply(powers[j]).sum())
    return _pack_statistics(W, X, y, moments, gram, W2.diagonal(), W3.diagonal(), W2.nnz, W3.nnz)


def raw_inference_queries(prepared, theta, sigma2):
    """Compute the three information blocks and two residual corrections."""
    n = prepared["n"]
    X = prepared["X"]
    y = prepared["y"]
    rho = float(theta[-1])
    beta = theta[:-1]
    coeff = chebyshev_g3(rho)
    gx = np.einsum("k,kni->ni", coeff, prepared["xpowers"], optimize=False)
    v = np.einsum("ni,i->n", gx, beta, optimize=False)
    bb = prepared["xtx"] / (sigma2 * n)
    br = np.einsum("ni,n->i", X, v, optimize=False) / (sigma2 * n)
    squared = np.convolve(coeff, coeff)
    t2 = float(np.sum(squared * prepared["moments"])) / n
    tf = float(np.einsum("i,ij,j->", coeff, prepared["frobenius_gram"], coeff, optimize=False)) / n
    rr = float(np.einsum("i,i->", v, v, optimize=False)) / (sigma2 * n) + t2 + tf
    diag = coeff[0] + coeff[2] * prepared["diag2"] + coeff[3] * prepared["diag3"]
    d = float(np.einsum("i,i->", diag, diag, optimize=False)) / n
    xb = np.einsum("ni,i->n", X, beta, optimize=False)
    residual = y - rho * (prepared["W"] @ y) - xb
    m4 = float(np.mean(residual**4))
    return dict(bb=bb, br=br, rr=rr, d=d, m4=m4, coeff=coeff, t2=t2, tf=tf)


def inference_sensitivities(theta, sigma2, n, R, cx, K):
    """Return five L2 bounds on the normalized query scale.

    For a row-substochastic W, K bounds its column sums and K**k bounds
    those of W**k. The matrix and vector blocks are joint queries.
    """
    coeff = chebyshev_g3(theta[-1])
    a = abs(coeff)
    r = abs(float(theta[-1]))
    B = cx * np.linalg.norm(theta[:-1])
    C = 1 + 2 * K
    L = 2 * C
    m = np.array([1.0, K, K * K, K**3])
    A = float(a.sum())
    col = float(np.sum(a * m))
    D = float(sum(a[k] * sum(m[:k]) for k in range(1, 4)))
    dv = B * (L * D + 2 * col)
    dbb = 2 * cx * cx / (sigma2 * n)
    dbr = (cx * dv + 2 * cx * A * B) / (sigma2 * n)
    dv2 = 2 * A * B * dv / (sigma2 * n)
    squared = np.convolve(coeff, coeff)
    trace2 = C * sum(k * abs(squared[k]) for k in range(2, 7)) / n
    tf = 0.0
    for i in range(4):
        for j in range(4):
            if i == j == 0:
                continue
            if i == 0 or j == 0:
                degree = max(i, j)
                bound = 0.0 if degree == 1 else C * degree
            else:
                first = sum(1.0 if z == 0 else min(m[z], m[j]) for z in range(i))
                second = sum(1.0 if z == 0 else min(m[z], m[i]) for z in range(j))
                bound = C * (first + second)
            tf += a[i] * a[j] * bound / n
    drr = dv2 + trace2 + tf
    diagmax = float(a[0] + a[2] + a[3])
    dd = min(2 * diagmax * L * (2 * a[2] + 3 * a[3]) / n, diagmax**2)
    F = (1 + r) * R + B
    dm4 = min((F**4 + 16 * r * K * R * F**3) / n, F**4)
    return np.array([dbb, dbr, drr, dm4, dd]) * (1 + 1e-9), dict(
        residual_fourth_upper=F**4, diag_square_upper=diagmax**2
    )


def positive_projection(matrix, floor=1e-7):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * np.maximum(values, floor)) @ vectors.T, values


def _noisy_blocks(queries, p, noise_sd, z):
    """Use a single draw for each upper-triangular entry of the beta block."""
    bb = queries["bb"].copy()
    ix = np.triu_indices(p)
    cursor = len(ix[0])
    bb[ix] += noise_sd[0] * z[:cursor]
    bb = bb + np.triu(bb, 1).T - np.tril(bb, -1)
    br = queries["br"] + noise_sd[1] * z[cursor : cursor + p]
    cursor += p
    rr = queries["rr"] + noise_sd[2] * z[cursor]

    def bounded_query(key, noise):
        upper = queries[key + "_upper"]
        value = np.clip(queries[key], 0, upper)
        return np.clip(value + noise, 0, upper)

    H = np.block([[bb, br[:, None]], [br[None, :], np.array([[rr]])]])
    m4 = bounded_query("m4", noise_sd[3] * z[cursor + 1])
    d = bounded_query("d", noise_sd[4] * z[cursor + 2])
    return H, m4, d


def assemble_sandwich(queries, theta, sigma2, noise_sd, z, update_variance, cr, floor=1e-4):
    """Form the sandwich SEs and untruncated 95% Wald intervals."""
    p = len(theta) - 1
    H, m4, d = _noisy_blocks(queries, p, noise_sd, z)
    J = H.copy()
    J[-1, -1] += (m4 / (sigma2 * sigma2) - 3) * d
    # Only the middle covariance matrix J is projected. The outer H is
    # directly solved, retaining any negative or small positive eigenvalues.
    Hp = H.copy()
    eH = np.linalg.eigvalsh((H + H.T) / 2)
    Jp, eJ = positive_projection(J, floor)
    lj, uj = np.linalg.eigh(Jp)
    rootj = uj * np.sqrt(np.maximum(lj, floor))
    factor = np.linalg.solve(Hp, rootj)
    diag = np.einsum("ij,ij->i", factor, factor, optimize=False) / queries["n"]

    correction = np.r_[np.full(p, BETA_VARIANCE_MULTIPLIER), RHO_VARIANCE_MULTIPLIER]
    se = np.sqrt(diag + correction * np.asarray(update_variance))

    lo = theta - Z95 * se
    hi = theta + Z95 * se
    return dict(
        se=se,
        se_uncorrected=np.sqrt(diag),
        lower=lo,
        upper=hi,
        H=H,
        J=J,
        H_projected=Hp,
        J_projected=Jp,
        H_eigenvalues=eH,
        J_eigenvalues=eJ,
        H_projection=False,
        J_projection=eJ.min() < floor,
        private_m4=m4,
        private_d=d,
        width=hi - lo,
        rho_width_gt_parameter_range=bool(hi[-1] - lo[-1] > 2 * cr),
        rho_contains_parameter_range=bool(lo[-1] <= -cr and hi[-1] >= cr),
        rho_exits_parameter_range=bool(lo[-1] < -cr or hi[-1] > cr),
        rho_width_gt_two=bool(hi[-1] - lo[-1] > 2),
        rho_contains_minus1_plus1=bool(lo[-1] <= -1 and hi[-1] >= 1),
        rho_exits_minus1_plus1=bool(lo[-1] < -1 or hi[-1] > 1),
    )
