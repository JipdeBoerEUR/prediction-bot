"""Slow, simple versions of the two graph calculations, for the tests only.

wfbt/signals.py does the same maths for many days at once. The tests check that
both give the same numbers. These functions come from the old bot's
statarb/sim_engine.py (git tag live-bot-archive), without its sector option.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.linalg as la


def build_adjacency_from_returns(window_returns: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Correlation graph W: link two stocks when their correlation >= threshold."""
    corr = window_returns.corr()
    values = corr.to_numpy(copy=True)
    np.fill_diagonal(values, 0.0)                 # no link from a stock to itself
    corr = pd.DataFrame(values, index=corr.index, columns=corr.columns)
    W = corr.where(corr >= threshold, 0.0)
    W = (W + W.T) / 2.0                           # remove rounding differences
    return W.clip(lower=0.0)


def solve_diffusion_residual(x: np.ndarray, W: np.ndarray, alpha: float,
                             regularization: float = 1e-6) -> np.ndarray:
    """Solve (I + alpha*L + reg*I) h = x for one day and return x - h."""
    n = len(x)
    L = np.diag(W.sum(axis=1)) - W                # graph Laplacian
    A = np.eye(n) + alpha * L + regularization * np.eye(n)
    return x - la.solve(A, x)
