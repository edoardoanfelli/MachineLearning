"""Two-state Gaussian hidden Markov model with a forward (filtering-only) pass.

The regime ``S_d`` is a hidden Markov chain with transition matrix ``A``; given ``S_d = k`` the
observation ``x_d`` (here standardised log VIX and vol-of-vol) is Gaussian with mean ``mu_k`` and
full covariance ``Sigma_k``. Parameters are estimated by Baum-Welch (EM) on the training window.

Only *filtered* probabilities ``P(S_d = k | x_1, ..., x_d)`` are ever returned: they use the data up
to day ``d`` and nothing after it. The smoothed probabilities of the E-step, which also use the
days after ``d``, stay inside the estimation and never label or score a day.

Written in plain numpy, with no extra dependency, so that the absence of smoothing is explicit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-300
_RIDGE = 1e-6  # added to the covariance diagonals to keep them invertible


def _log_gauss(x: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Log density of N(mu, cov) at each row of x."""
    d = x.shape[1]
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, (x - mu).T)
    return -0.5 * (z**2).sum(axis=0) - np.log(np.diag(chol)).sum() - 0.5 * d * np.log(2 * np.pi)


@dataclass
class GaussianHMM:
    """Two-state (or K-state) Gaussian HMM with full covariances."""

    pi: np.ndarray      # initial state probabilities, shape (K,)
    A: np.ndarray       # transition matrix, A[i, j] = P(S_{d+1} = j | S_d = i)
    mu: np.ndarray      # state means, shape (K, D)
    cov: np.ndarray     # state covariances, shape (K, D, D)
    log_lik: float = np.nan
    n_iter: int = 0

    # --- inference ---------------------------------------------------------------

    def emission(self, x: np.ndarray) -> np.ndarray:
        """Emission likelihoods b[d, k] = p(x_d | S_d = k), rescaled per day for stability."""
        logb = np.column_stack([_log_gauss(x, self.mu[k], self.cov[k]) for k in range(len(self.pi))])
        logb -= logb.max(axis=1, keepdims=True)
        return np.exp(logb)

    def filter(self, x: np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
        """Filtered probabilities P(S_d = k | x_1..x_d), one row per day (forward pass only)."""
        b = self.emission(x)
        alpha = np.empty_like(b)
        a = (self.pi if prior is None else prior) * b[0]
        alpha[0] = a / max(a.sum(), _EPS)
        for d in range(1, len(x)):
            a = (alpha[d - 1] @ self.A) * b[d]
            alpha[d] = a / max(a.sum(), _EPS)
        return alpha

    def predict_ahead(self, filtered: np.ndarray, h: int) -> np.ndarray:
        """P(S_{d+h} = k | x_1..x_d) = filtered_d @ A^h."""
        return filtered @ np.linalg.matrix_power(self.A, h)

    # --- estimation ----------------------------------------------------------------

    @classmethod
    def fit(cls, x: np.ndarray, init_state: np.ndarray, n_iter: int = 200, tol: float = 1e-6) -> GaussianHMM:
        """Baum-Welch from an initial hard assignment of the days to the states."""
        k_states = int(init_state.max()) + 1
        resp = np.eye(k_states)[init_state]
        model = cls(pi=np.full(k_states, 1.0 / k_states), A=np.full((k_states, k_states), 0.05), mu=None, cov=None)  # type: ignore[arg-type]
        np.fill_diagonal(model.A, 1.0)
        model.A /= model.A.sum(axis=1, keepdims=True)
        model._m_step(x, resp, xi_sum=None)

        previous = -np.inf
        for it in range(1, n_iter + 1):
            resp, xi_sum, log_lik = model._e_step(x)
            model._m_step(x, resp, xi_sum)
            model.log_lik, model.n_iter = log_lik, it
            if abs(log_lik - previous) < tol * max(1.0, abs(log_lik)):
                break
            previous = log_lik
        return model

    def _e_step(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Scaled forward-backward: smoothed state and transition probabilities (estimation only)."""
        logb = np.column_stack([_log_gauss(x, self.mu[k], self.cov[k]) for k in range(len(self.pi))])
        shift = logb.max(axis=1, keepdims=True)
        b = np.exp(logb - shift)
        n, k_states = b.shape
        alpha, beta, c = np.empty_like(b), np.empty_like(b), np.empty(n)
        a = self.pi * b[0]
        c[0] = max(a.sum(), _EPS)
        alpha[0] = a / c[0]
        for t in range(1, n):
            a = (alpha[t - 1] @ self.A) * b[t]
            c[t] = max(a.sum(), _EPS)
            alpha[t] = a / c[t]
        beta[-1] = 1.0
        for t in range(n - 2, -1, -1):
            beta[t] = (self.A @ (b[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi_sum = np.zeros((k_states, k_states))
        for t in range(n - 1):
            xi = alpha[t][:, None] * self.A * (b[t + 1] * beta[t + 1])[None, :] / c[t + 1]
            xi_sum += xi
        log_lik = float(np.log(c).sum() + shift.sum())
        return gamma, xi_sum, log_lik

    def _m_step(self, x: np.ndarray, resp: np.ndarray, xi_sum: np.ndarray | None) -> None:
        weight = resp.sum(axis=0) + 1e-12
        self.pi = resp[0] / resp[0].sum()
        if xi_sum is not None:
            self.A = xi_sum / xi_sum.sum(axis=1, keepdims=True)
        self.mu = (resp.T @ x) / weight[:, None]
        covs = []
        for k in range(resp.shape[1]):
            dx = x - self.mu[k]
            covs.append((resp[:, k, None] * dx).T @ dx / weight[k] + _RIDGE * np.eye(x.shape[1]))
        self.cov = np.array(covs)
