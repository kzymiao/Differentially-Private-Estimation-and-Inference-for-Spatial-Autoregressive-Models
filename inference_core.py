"""Blockwise moments for reversible networks, with a general sparse fallback."""

import numpy as np
from scipy import sparse

from inference_reference import (
    _pack_statistics,
    assemble_sandwich,
    chebyshev_g3,
    inference_sensitivities,
    positive_projection,
    prepare_inference_polynomial as _full_prepare,
    raw_inference_queries,
)

__all__ = [
    "assemble_sandwich",
    "chebyshev_g3",
    "inference_sensitivities",
    "positive_projection",
    "prepare_inference_polynomial",
    "raw_inference_queries",
]

BLOCK_SIZE = 8192


def prepare_inference_polynomial(W, X, y):
    """Compute trace and Gram statistics without storing the full cube of W."""
    W = sparse.csr_matrix(W)
    n = W.shape[0]
    degree = np.diff(W.indptr).astype(float)
    balance = W.multiply(degree[:, None]).tocsr()
    error = balance - balance.T
    if error.nnz and abs(error.data).max() > 1e-10:
        return _full_prepare(W, X, y)
    del balance, error

    # Reversibility gives (W^k)[j,i] = degree[i] / degree[j] * (W^k)[i,j].
    inverse = np.divide(1.0, degree, out=np.zeros(n), where=degree > 0)

    def weighted_sum(matrix, row_degree):
        weights = np.repeat(row_degree, np.diff(matrix.indptr))
        return float(np.sum(matrix.data * weights * inverse[matrix.indices]))

    W2 = (W @ W).tocsr()
    diag2, diag3 = W2.diagonal(), np.zeros(n)
    moments = np.zeros(7)
    gram = np.zeros((4, 4))
    gram[0, 0] = moments[0] = n
    w3_nnz = 0

    for start in range(0, n, BLOCK_SIZE):
        end = min(start + BLOCK_SIZE, n)
        w1, w2 = W[start:end], W2[start:end]
        w3 = (w2 @ W).tocsr()
        w3_nnz += w3.nnz
        diag3[start:end] = w3.diagonal(k=start)
        cross = w2.multiply(w3).tocsr()
        gram[1, 1] += float(np.sum(w1.data * w1.data))
        gram[1, 2] += float(w1.multiply(w2).sum())
        gram[1, 3] += float(w1.multiply(w3).sum())
        gram[2, 2] += float(np.sum(w2.data * w2.data))
        gram[2, 3] += float(cross.sum())
        gram[3, 3] += float(np.sum(w3.data * w3.data))

        d = degree[start:end]
        moments[4] += weighted_sum(w2.multiply(w2).tocsr(), d)
        moments[5] += weighted_sum(cross, d)
        moments[6] += weighted_sum(w3.multiply(w3).tocsr(), d)

    moments[2], moments[3] = diag2.sum(), diag3.sum()
    for i in range(1, 4):
        gram[0, i] = gram[i, 0] = moments[i]
        for j in range(i + 1, 4):
            gram[j, i] = gram[i, j]
    return _pack_statistics(W, X, y, moments, gram, diag2, diag3, W2.nnz, w3_nnz)
