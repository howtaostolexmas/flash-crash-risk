"""Flash crash simulator: selling moves the price, and the price move feeds back.

One step is one minute:

    return = kappa * sign(u) * |u|^0.75 + volatility * noise,   u = net flow / depth it hits
    depth  = drifts back to normal, and reacts to the move that just happened
    flow   = noise that grows with volatility, plus a reaction to the last move
    volatility = moving averages of past squared returns

All numbers are estimated on the training years. The three noise terms are drawn together
from the same historical minute, so that bad things still happen at the same time.

Depth and volatility are kept inside the range seen in training. Without that limit the
feedback loop runs away to a 100% loss in scenarios the data knows nothing about.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit, prange

from .crash import _next
from .jumps import HALF_LIVES, Volatility

GAMMA = 0.75
WEEK = 7 * 1440
BIG_MOVE = 0.005


def signed_power(u, gamma=GAMMA):
    return np.sign(u) * np.abs(u) ** gamma


def pressure(panel: pd.DataFrame) -> pd.Series:
    """Net flow over the depth it runs into: bids for selling, asks for buying."""
    depth = np.where(panel.flow < 0, panel.b1.shift(1), panel.a1.shift(1))
    return panel.flow / depth


@dataclass(frozen=True)
class Market:
    vol: Volatility
    kappa: float  # return when one full "1% depth" is bought or sold in a minute
    depth_beta: np.ndarray  # own side: constant, phi, move against, extra if big, move away
    flow_beta: np.ndarray  # constant, last flow, last down move, last up move
    vol_power: float  # how flow noise scales with volatility
    normal_vol: float
    depth_range: tuple[float, float]  # log relative depth seen in training
    max_vol: float  # highest volatility forecast seen in training
    max_pressure: float  # largest |u| seen in training, to flag extrapolation
    noise: np.ndarray  # (minutes, 4): flow, return, bid depth, ask depth


def _lstsq(y, x):
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    beta = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
    return beta, y - x @ beta


def relative_depth(panel: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Log depth against its median over the past week."""
    usual = panel[["b1", "a1"]].rolling(WEEK, min_periods=1440).median()
    return np.log(panel.b1 / usual.b1), np.log(panel.a1 / usual.a1)


def fit_market(panel: pd.DataFrame, vol: Volatility) -> Market:
    r = np.log(panel.close).diff()
    sigma = vol.forecast(r).shift(1)
    normal = float(sigma.median())
    usual = panel[["b1", "a1"]].rolling(WEEK, min_periods=1440).median().mean(axis=1)
    down, up = (-r).clip(lower=0), r.clip(lower=0)

    x = signed_power(pressure(panel))
    ok = np.isfinite(x) & np.isfinite(r)
    kappa = float((x[ok] * r[ok]).sum() / (x[ok] ** 2).sum())
    e_ret = (r - kappa * x) / sigma

    flow = panel.flow / usual
    size = np.log(flow.abs().clip(lower=1e-6))
    vol_power = float(_lstsq(size.to_numpy(), np.c_[np.ones(len(r)), np.log(sigma / normal)])[0][1])
    scale = (sigma / normal) ** vol_power
    flow_x = np.c_[np.ones(len(r)), flow.shift(1), down.shift(1), up.shift(1)]
    flow_beta, _ = _lstsq((flow / scale).to_numpy(), flow_x / scale.to_numpy()[:, None])
    e_flow = (flow - flow_x @ flow_beta) / scale

    # Both sides of the book share one set of coefficients, mirrored.
    bid, ask = relative_depth(panel)
    design = []
    for side, against, away in ((bid, down, up), (ask, up, down)):
        big = (against - BIG_MOVE).clip(lower=0)
        design.append(np.c_[np.ones(len(r)), side.shift(1), against, big, away])
    depth_beta, _ = _lstsq(np.r_[bid, ask], np.r_[design[0], design[1]])
    e_bid, e_ask = bid - design[0] @ depth_beta, ask - design[1] @ depth_beta

    noise = np.c_[e_flow, e_ret, e_bid, e_ask]
    noise = noise[np.isfinite(noise).all(1)]
    both = np.r_[bid, ask]
    limits = tuple(float(x) for x in np.nanpercentile(both, [0.01, 99.99]))
    return Market(
        vol, kappa, depth_beta, flow_beta, vol_power, normal, limits,
        float(sigma.max()), float(pressure(panel).abs().max()), noise,
    )  # fmt: skip


@njit(parallel=True, cache=True)
def _run(avg, season, bid0, ask0, shock, feedback, kappa, gamma, depth_beta, flow_beta, vol_power,
         normal_vol, weights, floor, keep, limits, max_vol, noise, paths, seed):  # fmt: skip
    rows, steps = len(avg), shock.shape[1]
    worst = np.empty((rows, paths))
    final = np.empty((rows, paths))
    for job in prange(rows * paths):
        i, j = job // paths, job % paths
        rng = np.uint64(seed) * np.uint64(0xD1342543DE82EF95) + np.uint64(job) * np.uint64(
            0x2545F4914F6CDD1D
        )
        e = avg[i].copy()
        var0 = floor + (weights * e).sum()
        bid, ask, x, low, last_r, last_flow = bid0[i], ask0[i], 0.0, 0.0, 0.0, 0.0
        for h in range(steps):
            var = floor + (weights * e).sum() if feedback else var0
            sigma = min(season[i] * np.sqrt(var), max_vol)
            rng, a = _next(rng)
            n = noise[int(a * len(noise))]
            flow = flow_beta[0] + n[0] * (sigma / normal_vol) ** vol_power + shock[i, h]
            if feedback:
                flow += flow_beta[1] * last_flow
                flow += flow_beta[2] * max(-last_r, 0) + flow_beta[3] * max(last_r, 0)
            u = flow / np.exp(bid if flow < 0 else ask)
            r = kappa * np.sign(u) * abs(u) ** gamma + sigma * n[1]
            x += r
            low = min(low, x)
            if feedback:
                down, up = max(-r, 0), max(r, 0)
                b = depth_beta
                bid = (
                    b[0]
                    + b[1] * bid
                    + b[2] * down
                    + b[3] * max(down - BIG_MOVE, 0)
                    + b[4] * up
                    + n[2]
                )
                ask = (
                    b[0]
                    + b[1] * ask
                    + b[2] * up
                    + b[3] * max(up - BIG_MOVE, 0)
                    + b[4] * down
                    + n[3]
                )
                bid = min(max(bid, limits[0]), limits[1])
                ask = min(max(ask, limits[0]), limits[1])
                sq = (r / season[i]) ** 2
                for k in range(len(weights)):
                    e[k] = keep[k] * e[k] + (1 - keep[k]) * sq
            last_r, last_flow = r, flow
        worst[i, j], final[i, j] = np.exp(low) - 1, np.exp(x) - 1
    return worst, final


def simulate(market: Market, avg, season, bid, ask, shock, feedback=True, paths=20_000, seed=1):
    """Worst and final return of each path, one row per scenario.

    `bid` and `ask` are log depth relative to normal. `shock` is extra net flow per minute
    in units of normal one-sided depth within 1%, negative for forced selling.
    """
    v = market.vol
    return _run(np.atleast_2d(np.asarray(avg, float)), np.atleast_1d(np.asarray(season, float)),
                np.atleast_1d(np.asarray(bid, float)), np.atleast_1d(np.asarray(ask, float)),
                np.atleast_2d(np.asarray(shock, float)), feedback, market.kappa, GAMMA,
                market.depth_beta, market.flow_beta, market.vol_power, market.normal_vol,
                v.weights, v.floor, 0.5 ** (1 / HALF_LIVES), market.depth_range, market.max_vol,
                market.noise, paths, seed)  # fmt: skip


def forced_sale(market: Market, size, depth, minutes=5, horizon=10, **kw):
    """Worst price move when `size` (in normal depths) is dumped evenly over some minutes.

    `depth` is the share of normal depth present at the start, on both sides.
    """
    if np.log(depth) < market.depth_range[0]:
        raise ValueError("starting depth is below anything seen in training")
    variance = (market.normal_vol**2 - market.vol.floor) / market.vol.weights.sum()
    shock = np.zeros(horizon)
    shock[:minutes] = -size / minutes
    avg = np.full(len(HALF_LIVES), variance)
    return simulate(market, avg, 1.0, np.log(depth), np.log(depth), shock, **kw)[0][0]
