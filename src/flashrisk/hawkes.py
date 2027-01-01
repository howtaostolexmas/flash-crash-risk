"""Hawkes processes: events that make further events more likely.

Intensity of event type d:

    lambda_d(t) = mu_d + sum_e sum_k alpha[d, e, k] * beta_k * sum_{t_j < t, type e} exp(-beta_k (t - t_j))

alpha[d, e, k] is the average number of type-d events directly caused by one type-e
event through time scale k. The spectral radius of alpha summed over k is the branching
ratio: the share of events that are reactions to earlier events. At 1 the process
becomes unstable. Several time scales are allowed because one exponential is usually
too short-sighted for market data.
"""  # noqa: E501

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.stats import kstest


@njit(cache=True)
def _loglik(t, d, end, mu, alpha, beta):
    """Log-likelihood and its gradient in one O(n) pass."""
    dims, scales = len(mu), len(beta)
    s = np.zeros((dims, scales))  # sum of exp(-beta * age) for each source and scale
    u = np.zeros((dims, scales))  # the same sum weighted by age, for the beta gradient
    g_mu, g_alpha, g_beta = np.zeros(dims), np.zeros_like(alpha), np.zeros(scales)
    count = np.zeros(dims)
    ll, last = 0.0, 0.0
    for i in range(len(t) + 1):
        now = t[i] if i < len(t) else end
        dt = now - last
        for k in range(scales):
            decay = np.exp(-beta[k] * dt)
            for e in range(dims):
                u[e, k] = decay * (u[e, k] + dt * s[e, k])
                s[e, k] *= decay
        last = now
        if i == len(t):
            break
        target = d[i]
        lam = mu[target]
        for e in range(dims):
            for k in range(scales):
                lam += alpha[target, e, k] * beta[k] * s[e, k]
        ll += np.log(lam)
        g_mu[target] += 1 / lam
        for e in range(dims):
            for k in range(scales):
                g_alpha[target, e, k] += beta[k] * s[e, k] / lam
                g_beta[k] += alpha[target, e, k] * (s[e, k] - beta[k] * u[e, k]) / lam
        for k in range(scales):
            s[target, k] += 1
        count[target] += 1
    for x in range(dims):
        ll -= mu[x] * end
        g_mu[x] -= end
        for e in range(dims):
            for k in range(scales):
                ll -= alpha[x, e, k] * (count[e] - s[e, k])
                g_alpha[x, e, k] -= count[e] - s[e, k]
                g_beta[k] -= alpha[x, e, k] * u[e, k]
    return ll, g_mu, g_alpha, g_beta


@njit(cache=True)
def _residuals(t, d, mu, alpha, beta):
    """Integrated intensity between successive events of the same type."""
    dims, scales = len(mu), len(beta)
    s = np.zeros((dims, scales))
    acc = np.zeros(dims)
    out = np.empty(len(t))
    last = 0.0
    for i in range(len(t)):
        dt = t[i] - last
        for x in range(dims):
            acc[x] += mu[x] * dt
        for k in range(scales):
            decay = np.exp(-beta[k] * dt)
            for e in range(dims):
                for x in range(dims):
                    acc[x] += alpha[x, e, k] * s[e, k] * (1 - decay)
                s[e, k] *= decay
        last = t[i]
        out[i] = acc[d[i]]
        acc[d[i]] = 0.0
        for k in range(scales):
            s[d[i], k] += 1
    return out


@njit(cache=True)
def _simulate(mu, alpha, beta, end, seed, cap):
    """Ogata's thinning: propose from an upper bound, keep with the right probability."""
    np.random.seed(seed)
    dims, scales = len(mu), len(beta)
    s = np.zeros((dims, scales))
    lam = np.empty(dims)
    times, types = np.empty(cap), np.empty(cap, dtype=np.int64)
    n, now = 0, 0.0
    bound = mu.sum()
    while n < cap:
        dt = -np.log(1 - np.random.random()) / bound
        now += dt
        if now >= end:
            break
        for k in range(scales):
            s[:, k] *= np.exp(-beta[k] * dt)
        total = 0.0
        for x in range(dims):
            lam[x] = mu[x]
            for e in range(dims):
                for k in range(scales):
                    lam[x] += alpha[x, e, k] * beta[k] * s[e, k]
            total += lam[x]
        pick = np.random.random() * bound
        if pick < total:
            x = 0
            while pick > lam[x]:
                pick -= lam[x]
                x += 1
            times[n], types[n] = now, x
            n += 1
            s[x, :] += 1
            for y in range(dims):
                for k in range(scales):
                    total += alpha[y, x, k] * beta[k]
        bound = total
    return times[:n], types[:n]


@njit(cache=True)
def _states(grid, t, d, dims, beta):
    """Excitation state at each grid time, counting events at or before it."""
    scales = len(beta)
    s = np.zeros((dims, scales))
    out = np.empty((len(grid), dims, scales))
    last, j = 0.0, 0
    for i in range(len(grid)):
        while j < len(t) and t[j] <= grid[i]:
            for k in range(scales):
                s[:, k] *= np.exp(-beta[k] * (t[j] - last))
                s[d[j], k] += 1
            last = t[j]
            j += 1
        for k in range(scales):
            s[:, k] *= np.exp(-beta[k] * (grid[i] - last))
        last = grid[i]
        out[i] = s
    return out


@dataclass(frozen=True)
class Hawkes:
    """Parameters of a Hawkes process with exponential kernels and shared decay rates."""

    mu: np.ndarray  # (dims,)
    alpha: np.ndarray  # (dims, dims, scales)
    beta: np.ndarray  # (scales,)

    @property
    def branching(self) -> float:
        return float(np.abs(np.linalg.eigvals(self.alpha.sum(axis=2))).max())

    @property
    def mean_intensity(self) -> np.ndarray:
        """Long-run event rate. Only exists when the branching ratio is below 1."""
        if self.branching >= 1:
            raise ValueError("branching ratio is 1 or more: no long-run rate exists")
        return np.linalg.solve(np.eye(len(self.mu)) - self.alpha.sum(axis=2), self.mu)

    def loglik(self, t, d, end) -> float:
        return float(_loglik(*_events(t, d), float(end), self.mu, self.alpha, self.beta)[0])

    def residuals(self, t, d) -> np.ndarray:
        """Should look like independent Exp(1) draws if the model is right."""
        return _residuals(*_events(t, d), self.mu, self.alpha, self.beta)

    def simulate(self, end, seed=0, cap=5_000_000):
        t, d = _simulate(self.mu, self.alpha, self.beta, float(end), seed, cap)
        if len(t) == cap:
            raise RuntimeError("event cap reached")
        return t, d

    def states(self, grid, t, d) -> np.ndarray:
        t, d = _events(t, d)
        return _states(np.asarray(grid, float), t, d, len(self.mu), self.beta)

    def intensity(self, states) -> np.ndarray:
        """Intensity of each type just after the given states."""
        return self.mu + np.einsum("dek,k,...ek->...d", self.alpha, self.beta, states)

    def quiet_integral(self, states, horizon) -> np.ndarray:
        """Integrated intensity over the horizon if nothing new happens."""
        reach = 1 - np.exp(-self.beta * horizon)
        return self.mu * horizon + np.einsum("dek,k,...ek->...d", self.alpha, reach, states)

    def prob_event(self, states, horizon, kind=None) -> np.ndarray:
        """Exact chance of at least one event (of any type) within the horizon.

        No simulation is needed: until the first event arrives the intensity only
        decays, so its integral is known in advance. For one type in a process with
        several, this ignores indirect excitation through the other types.
        """
        total = self.quiet_integral(states, horizon)
        return 1 - np.exp(-(total.sum(-1) if kind is None else total[..., kind]))


def _events(t, d):
    t = np.ascontiguousarray(t, dtype=np.float64)
    d = np.zeros(len(t), np.int64) if d is None else np.ascontiguousarray(d, dtype=np.int64)
    if len(t) and (np.any(np.diff(t) < 0) or t[0] < 0):
        raise ValueError("event times must be sorted and start at or after 0")
    return t, d


def fit(t, d=None, end=None, start_beta=(1.0,), dims=None, beta_bounds=(1e-6, 1e6)) -> Hawkes:
    """Maximum likelihood fit, with one decay rate per entry of `start_beta`."""
    t, d = _events(t, d)
    end = float(t[-1] if end is None else end)
    dims = int(dims or d.max() + 1)
    beta0 = np.asarray(start_beta, float)
    scales = len(beta0)
    count = np.bincount(d, minlength=dims)
    if count.min() < 5:
        raise ValueError("need at least 5 events of every type")

    def unpack(x):
        p = np.exp(x)
        return p[:dims], p[dims : dims + dims * dims * scales].reshape(dims, dims, scales), (
            p[dims + dims * dims * scales :]
        )  # fmt: skip

    def objective(x):
        mu, alpha, beta = unpack(x)
        ll, gm, ga, gb = _loglik(t, d, end, mu, alpha, beta)
        grad = np.concatenate([gm * mu, (ga * alpha).ravel(), gb * beta])
        return -ll / len(t), -grad / len(t)

    start = np.log(
        np.concatenate(
            [0.5 * count / end, np.full(dims * dims * scales, 0.5 / dims / scales), beta0]
        )
    )
    bounds = [(np.log(c / end) - 15, np.log(c / end) + 1) for c in count]
    bounds += [(-14.0, np.log(3.0))] * (dims * dims * scales)
    bounds += [tuple(np.log(beta_bounds))] * scales
    best = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                    options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7})  # fmt: skip
    mu, alpha, beta = unpack(best.x)
    order = np.argsort(-beta)
    return Hawkes(mu.copy(), np.ascontiguousarray(alpha[:, :, order]), beta[order].copy())


def activity_time(t, end, width) -> np.ndarray:
    """Stretch time so that every `width` seconds holds events at the same average pace.

    A burst of trading looks like self-excitation even when no order reacts to another.
    In activity time the changing pace is gone, so a Hawkes fit only sees reactions that
    are faster than `width`. Slower reactions are removed too, which makes the resulting
    branching ratio a lower bound.
    """
    edges = np.append(np.arange(0, end, width), end)
    count = np.histogram(t, edges)[0]
    clock = np.concatenate([[0], np.cumsum(count)]) * (end / max(count.sum(), 1))
    return np.interp(t, edges, clock)


def poisson_loglik(t, d=None, end=None) -> float:
    """Log-likelihood of the best constant-rate model, the natural benchmark."""
    t, d = _events(t, d)
    end = float(t[-1] if end is None else end)
    count = np.bincount(d)
    count = count[count > 0]
    return float((count * np.log(count / end)).sum() - count.sum())


def ks_statistic(model: Hawkes, t, d=None) -> float:
    """Distance between the residuals and Exp(1). 0 is a perfect fit."""
    return float(kstest(model.residuals(t, d), "expon").statistic)
