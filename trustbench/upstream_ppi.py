"""Fixed-lambda mean branch of ppi_py; source and MIT notice in THIRD_PARTY_PPI.md.

The unweighted, fixed lambda=1 route is used solely to verify finite-pool point
estimate parity, not to import the author's iid confidence interval assumptions.
"""
import numpy as np


def reshape_to_2d(x):
    """Reshapes a 1D array to a 2D array."""
    return x.reshape(-1, 1) if len(x.shape) == 1 else x.copy()


def construct_weight_vector(n_obs, existing_weight, vectorized=False):
    res = (
        np.ones(n_obs)
        if existing_weight is None
        else existing_weight / existing_weight.sum() * n_obs
    )
    if vectorized and (len(res.shape) == 1):
        res = res[:, None]
    return res


def ppi_mean_fixed_lambda(Y, Yhat, Yhat_unlabeled, lam=1., w=None, w_unlabeled=None):
    # Upstream ppi_mean_pointestimate fixed-lambda branch; omit adaptive branch.
    Y = reshape_to_2d(Y)
    Yhat = reshape_to_2d(Yhat)
    Yhat_unlabeled = reshape_to_2d(Yhat_unlabeled)
    n = Y.shape[0]
    N = Yhat_unlabeled.shape[0]
    w = construct_weight_vector(n, w, vectorized=True)
    w_unlabeled = construct_weight_vector(N, w_unlabeled, vectorized=True)
    return (w_unlabeled * lam * Yhat_unlabeled).mean(axis=0) + (
        w * (Y - lam * Yhat)
    ).mean(axis=0).squeeze()
