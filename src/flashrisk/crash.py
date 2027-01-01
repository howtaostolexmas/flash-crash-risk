"""Chance that price falls through a barrier soon, by simulating a jump-diffusion.

Every minute the return is volatility times a shock. The shock is either an ordinary
one or a jump, drawn from shocks seen in the training years. Volatility and jump
intensity both react to what happens along each simulated path, so one bad minute makes
the next ones more dangerous.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.stats import norm

from .hawkes import Hawkes
from .hawkes import fit as fit_hawkes
from .jumps import HALF_LIVES, Volatility, core_scale, fit_volatility, jump_threshold

DOWN, UP = 0, 1


@njit(inline="always")
def _next(state):
    """One step of the splitmix64 generator. Fast, and seedable per row."""
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return state, (z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(parallel=True, cache=True)
def _crash_prob(avg, season, excite, weights, floor, keep, mu, alpha, beta, calm, down, up,
                core, barrier, paths, seed):  # fmt: skip
    rows, steps = season.shape
    scales = len(beta)
    fade = np.exp(-beta)
    out = np.empty(rows)
    for i in prange(rows):
        rng = np.uint64(seed) * np.uint64(0xD1342543DE82EF95) + np.uint64(i) * np.uint64(
            0x2545F4914F6CDD1D
        )
        e = np.empty(len(weights))
        s = np.empty((2, scales))
        hits = 0
        for _ in range(paths):
            e[:] = avg[i]
            s[:] = excite[i]
            x = 0.0
            for h in range(steps):
                var = floor
                for j in range(len(weights)):
                    var += weights[j] * e[j]
                sigma = season[i, h] * np.sqrt(var)
                # expected number of jumps in this minute if nothing else happens
                lam_d, lam_u = mu[0], mu[1]
                for k in range(scales):
                    reach = 1 - fade[k]
                    lam_d += reach * (alpha[0, 0, k] * s[0, k] + alpha[0, 1, k] * s[1, k])
                    lam_u += reach * (alpha[1, 0, k] * s[0, k] + alpha[1, 1, k] * s[1, k])
                rng, a = _next(rng)
                rng, b = _next(rng)
                rng, c = _next(rng)
                quiet = np.exp(-lam_d - lam_u)
                kind = -1
                if a < quiet:
                    z = calm[int(b * len(calm))]
                elif a < quiet + (1 - quiet) * lam_d / (lam_d + lam_u):
                    z, kind = down[int(b * len(down))], 0
                else:
                    z, kind = up[int(b * len(up))], 1
                r = sigma * z
                # lowest point inside the minute, given where the minute ends
                low = 0.5 * (r - np.sqrt(r * r - 2 * (core * sigma) ** 2 * np.log(1 - c)))
                if x + low <= barrier:
                    hits += 1
                    break
                x += r
                sq = var * z * z
                for j in range(len(weights)):
                    e[j] = keep[j] * e[j] + (1 - keep[j]) * sq
                for k in range(scales):
                    s[0, k] *= fade[k]
                    s[1, k] *= fade[k]
                    if kind >= 0:
                        s[kind, k] += 1
        out[i] = (hits + 0.5) / (paths + 1)
    return out


@dataclass(frozen=True)
class CrashModel:
    vol: Volatility
    hawkes: Hawkes
    core: float
    threshold: float
    calm: np.ndarray
    down: np.ndarray
    up: np.ndarray
    poisson: np.ndarray  # constant jump rates per minute, down and up
    sd: float

    def save(self, path: str | Path, points: int = 2001) -> None:
        """Store a small copy. Shock samples are replaced by their quantiles."""
        q = (np.arange(points) + 0.5) / points
        np.savez_compressed(
            path, season=self.vol.season, weights=self.vol.weights, floor=self.vol.floor,
            mu=self.hawkes.mu, alpha=self.hawkes.alpha, beta=self.hawkes.beta, core=self.core,
            threshold=self.threshold, poisson=self.poisson, sd=self.sd,
            **{k: np.quantile(getattr(self, k), q) for k in ("calm", "down", "up")},
        )  # fmt: skip

    @classmethod
    def load(cls, path: str | Path) -> CrashModel:
        with np.load(path) as f:
            p = {k: f[k] for k in f.files}
        return cls(
            Volatility(p["season"], p["weights"], float(p["floor"])),
            Hawkes(p["mu"], p["alpha"], p["beta"]), float(p["core"]), float(p["threshold"]),
            p["calm"], p["down"], p["up"], p["poisson"], float(p["sd"]),
        )  # fmt: skip

    def jumps(self, r: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Times in minutes since the start of r, and types, of every jump."""
        z = self.vol.standardise(r).to_numpy()
        return find_jumps(z, self.threshold)

    def states(self, r: pd.Series) -> np.ndarray:
        """Jump excitation known at each time in r."""
        t, d = self.jumps(r)
        return self.hawkes.states(np.arange(len(r)), t, d)

    def probability(self, r, when, drop=0.01, horizon=10, kind="hawkes", paths=2000, seed=1):
        """P(price trades `drop` below its level at each time within `horizon` minutes)."""
        rows = r.index.get_indexer(when)
        ahead = when.to_numpy()[:, None] + np.arange(horizon) * np.timedelta64(1, "m")
        flat = pd.DatetimeIndex(ahead.ravel())
        season = self.vol.factor(flat).reshape(ahead.shape)
        avg = self.vol.averages(r)[rows]
        h = self.hawkes
        mu, alpha, beta = h.mu, h.alpha, h.beta
        calm = self.calm
        if kind == "hawkes":
            excite = self.states(r)[rows]
        else:
            excite = np.zeros((len(rows), 2, len(beta)))
            alpha = np.zeros_like(alpha)
            mu = self.poisson
            if kind == "gaussian":
                mu = np.zeros(2)
                calm = self.sd * norm.ppf((np.arange(65536) + 0.5) / 65536)
            elif kind != "poisson":
                raise ValueError(kind)
        return _crash_prob(avg, season, excite, self.vol.weights, self.vol.floor,
                           0.5 ** (1 / HALF_LIVES), mu, alpha, beta, calm, self.down, self.up,
                           self.core, np.log1p(-drop), paths, seed)  # fmt: skip


def find_jumps(z: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.flatnonzero(np.abs(z) > threshold)
    return t.astype(float), np.where(z[t] < 0, DOWN, UP)


def fit_crash_model(r: pd.Series, start_beta=(0.5, 0.02)) -> CrashModel:
    """Fit every part on the given returns, which should be the training years only."""
    vol = fit_volatility(r)
    z = vol.standardise(r).to_numpy()
    core = core_scale(z)
    threshold = core * jump_threshold()
    t, d = find_jumps(z, threshold)
    # Events sit on whole minutes, so decay faster than once a minute cannot be seen.
    hawkes = fit_hawkes(t, d, len(z), start_beta, dims=2, beta_bounds=(1e-5, 2.0))
    ok = np.isfinite(z)
    return CrashModel(
        vol, hawkes, core, threshold,
        calm=z[ok & (np.abs(z) <= threshold)], down=z[ok & (z < -threshold)],
        up=z[ok & (z > threshold)], poisson=np.bincount(d, minlength=2) / ok.sum(),
        sd=float(np.nanstd(z)),
    )  # fmt: skip
