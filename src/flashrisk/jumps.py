"""Volatility, jump detection and jump-diffusion models for one-minute returns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.special import gammaln, log_ndtr, logsumexp
from scipy.stats import norm

HALF_LIVES = np.array([5.0, 30.0, 240.0, 1440.0])  # minutes
WARMUP = 2 * 1440


# --- volatility --------------------------------------------------------------------


@njit(cache=True)
def ewma(x, half_lives):
    """Averages of x up to and including each row, one column per half-life."""
    keep = 0.5 ** (1 / half_lives)
    out = np.empty((len(x), len(half_lives)))
    state = np.full(len(half_lives), np.nanmean(x[:1440]))
    for i in range(len(x)):
        if not np.isnan(x[i]):
            state = keep * state + (1 - keep) * x[i]
        out[i] = state
    return out


@dataclass(frozen=True)
class Volatility:
    """Forecast of next-minute volatility: a time-of-day pattern times recent activity.

    The variance is a weighted sum of four moving averages of squared returns, from
    5 minutes to 1 day. Weights are fitted with a Student-t likelihood, so a handful of
    extreme minutes cannot dominate.
    """

    season: np.ndarray  # (2, 96): weekday or weekend, by quarter hour
    weights: np.ndarray  # (4,)
    floor: float

    @staticmethod
    def slot(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        """Season cell of the minute that starts at each time."""
        return (index.day_of_week >= 5).astype(int), (
            index.hour * 4 + index.minute // 15
        ).to_numpy()

    def factor(self, index: pd.DatetimeIndex) -> np.ndarray:
        return self.season[self.slot(index)]

    def averages(self, r: pd.Series) -> np.ndarray:
        """Moving averages known at each time. r is labelled by the end of its minute."""
        start = r.index - pd.Timedelta("1min")
        return ewma((r.to_numpy() / self.factor(start)) ** 2, HALF_LIVES)

    def forecast(self, r: pd.Series) -> pd.Series:
        """Volatility forecast made at each time for the minute that follows."""
        variance = self.floor + self.averages(r) @ self.weights
        return pd.Series(self.factor(r.index) * np.sqrt(variance), r.index)

    def standardise(self, r: pd.Series) -> pd.Series:
        """Return divided by the forecast made one minute earlier."""
        return r / self.forecast(r).shift(1)


def fit_volatility(r: pd.Series) -> Volatility:
    start = r.index - pd.Timedelta("1min")
    day, quarter = Volatility.slot(start)
    size = r.abs().groupby([day, quarter]).mean().unstack().to_numpy()
    season = size / np.sqrt((size[day, quarter] ** 2).mean())
    x = r.to_numpy() / season[day, quarter]
    avg = ewma(x**2, HALF_LIVES)[:-1][WARMUP:]
    y2 = x[1:][WARMUP:] ** 2
    ok = np.isfinite(y2)
    avg, y2 = avg[ok], y2[ok]
    scale = y2.mean()

    def nll(p):
        w, floor, nu = np.exp(p[:4]), np.exp(p[4]) * scale, 2.01 + np.exp(p[5])
        v = floor + avg @ w
        u = y2 / (v * (nu - 2))
        ll = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2) * v)
        ll -= (nu + 1) / 2 * np.log1p(u)
        c = ((nu + 1) * u / (1 + u) - 1) / (2 * v)  # derivative of ll with respect to v
        g = np.concatenate([(c @ avg) * w, [c.sum() * floor]])
        return -ll.mean(), -g / len(v)

    def objective(p):
        value, g = nll(p)
        step = 1e-5
        up, down = p.copy(), p.copy()
        up[5] += step
        down[5] -= step
        return value, np.append(g, (nll(up)[0] - nll(down)[0]) / (2 * step))

    p0 = np.array([np.log(0.25)] * 4 + [np.log(0.01), np.log(2.0)])
    bounds = [(-12, 1)] * 4 + [(-12, 0), (-3, 4)]
    best = minimize(objective, p0, jac=True, method="L-BFGS-B", bounds=bounds)
    return Volatility(season, np.exp(best.x[:4]), float(np.exp(best.x[4]) * scale))


# --- jump detection ----------------------------------------------------------------


def core_scale(z: np.ndarray) -> float:
    """Spread of ordinary minutes, from the interquartile range, which ignores jumps."""
    q1, q3 = np.nanpercentile(z, [25, 75])
    return float((q3 - q1) / (2 * norm.ppf(0.75)))


def jump_threshold(false_per_day: float = 0.01, per_day: int = 1440) -> float:
    """Cut-off such that a day without jumps raises a false alarm this often."""
    return float(norm.isf((1 - (1 - false_per_day) ** (1 / per_day)) / 2))


# --- jump-diffusion densities ------------------------------------------------------


def normal_logpdf(x, mean, sd):
    return -0.5 * ((x - mean) / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)


def merton_logpdf(x, m, s, lam, jump_mean, jump_sd, terms=10):
    """Poisson number of normally distributed jumps on top of normal noise."""
    n = np.arange(terms)[:, None]
    weight = -lam + n * np.log(lam) - gammaln(n + 1)
    return logsumexp(
        weight + normal_logpdf(x[None, :], m + n * jump_mean, np.sqrt(s**2 + n * jump_sd**2)),
        axis=0,
    )


def kou_logpdf(x, m, s, lam, p_up, size_up, size_down):
    """At most one exponential jump per step, with separate sizes up and down."""
    y = x - m
    a, b = 1 / size_up, 1 / size_down
    up = np.log(a) + 0.5 * (s * a) ** 2 - a * y + log_ndtr(y / s - s * a)
    down = np.log(b) + 0.5 * (s * b) ** 2 + b * y + log_ndtr(-y / s - s * b)
    return logsumexp(
        np.stack([np.log1p(-lam) + normal_logpdf(x, m, s), np.log(lam * p_up) + up,
                  np.log(lam * (1 - p_up)) + down]), axis=0
    )  # fmt: skip


def merton_tail(k, m, s, lam, jump_mean, jump_sd, terms=10):
    """P(x < -k) under Merton."""
    n = np.arange(terms)[:, None]
    w = np.exp(-lam + n * np.log(lam) - gammaln(n + 1))
    return (w * norm.cdf((-k - m - n * jump_mean) / np.sqrt(s**2 + n * jump_sd**2))).sum(0)


def kou_tail(k, *params):
    """P(x < -k) under Kou, by integrating the density."""
    grid = np.linspace(-400, 0, 400_001)
    cdf = np.cumsum(np.exp(kou_logpdf(grid, *params))) * (grid[1] - grid[0])
    return np.interp(-np.asarray(k), grid, cdf)


def fit_jump_diffusions(z: np.ndarray, sample: int = 200_000, seed: int = 0) -> dict:
    """Fit normal, Merton and Kou to returns. Log-likelihoods are per observation."""
    x = z[np.isfinite(z)]
    if len(x) > sample:
        x = np.random.default_rng(seed).choice(x, sample, replace=False)
    s0 = core_scale(x)
    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    specs = {
        "merton": (merton_logpdf, [0, np.log(s0), np.log(0.1), 0, np.log(2 * s0)],
                   lambda p: (p[0], np.exp(p[1]), np.exp(p[2]), p[3], np.exp(p[4]))),
        "kou": (kou_logpdf, [0, np.log(s0), -2, 0, np.log(s0), np.log(s0)],
                lambda p: (p[0], np.exp(p[1]), sig(p[2]), sig(p[3]), np.exp(p[4]), np.exp(p[5]))),
    }  # fmt: skip
    m, s = x.mean(), x.std()
    out = {"normal": {"params": [m, s], "loglik": normal_logpdf(x, m, s).mean(), "k": 2}}
    for name, (logpdf, p0, unpack) in specs.items():
        best = minimize(
            lambda p, f=logpdf, u=unpack: -f(x, *u(p)).mean(), p0, method="Nelder-Mead",
            options={"maxfev": 4000, "xatol": 1e-4, "fatol": 1e-8, "adaptive": True},
        )  # fmt: skip
        out[name] = {"params": list(map(float, unpack(best.x))), "loglik": -best.fun, "k": len(p0)}
    return out
