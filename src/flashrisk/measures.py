"""Liquidity measures from quotes, trades and depth."""

from __future__ import annotations

import numpy as np
import pandas as pd

BP = 1e4


def imbalance(bid_size, ask_size):
    """+1 when all visible size is on the bid, -1 when it is all on the ask."""
    return (bid_size - ask_size) / (bid_size + ask_size)


def order_flow_imbalance(bid, bid_qty, ask, ask_qty) -> np.ndarray:
    """Net change in size at the best quotes (Cont, Kukanov and Stoikov, 2014).

    Positive when buyers add size or lift offers, negative when they pull or sellers hit.
    """
    bid, bid_qty, ask, ask_qty = map(np.asarray, (bid, bid_qty, ask, ask_qty))
    out = np.zeros(len(bid))
    out[1:] = (
        np.where(bid[1:] >= bid[:-1], bid_qty[1:], 0)
        - np.where(bid[1:] <= bid[:-1], bid_qty[:-1], 0)
        - np.where(ask[1:] <= ask[:-1], ask_qty[1:], 0)
        + np.where(ask[1:] >= ask[:-1], ask_qty[:-1], 0)
    )
    return out


def quote_bars(quotes: pd.DataFrame, freq_ms: int = 1000) -> pd.DataFrame:
    """Time-weighted spread and imbalance, closing mid and summed OFI per bar.

    Each quote counts for as long as it was the live quote. A quote that lasts past the
    end of its bar is cut there and carried into the next one.
    """
    ms = quotes.ms.to_numpy()
    edges = np.arange(ms[0] // freq_ms * freq_ms, ms[-1] + freq_ms, freq_ms)
    cuts = np.union1d(ms, edges[1:-1])
    live = np.searchsorted(ms, cuts, side="right") - 1  # last quote at or before each cut
    width = np.diff(np.append(cuts, edges[-1]))
    bar = (cuts - edges[0]) // freq_ms
    bid, ask = quotes.bid.to_numpy(), quotes.ask.to_numpy()
    mid = (bid + ask) / 2
    spread = (ask - bid) / mid * BP
    obi = imbalance(quotes.bid_qty.to_numpy(), quotes.ask_qty.to_numpy())
    n = len(edges) - 1
    total = np.bincount(bar, width, n)
    with np.errstate(invalid="ignore"):
        out = pd.DataFrame(
            {
                "spread_bp": np.bincount(bar, width * spread[live], n) / total,
                "obi": np.bincount(bar, width * obi[live], n) / total,
            },
            index=pd.to_datetime(edges[1:], unit="ms"),
        )
    out["mid"] = mid[np.searchsorted(ms, edges[1:], side="left") - 1]
    ofi = order_flow_imbalance(quotes.bid, quotes.bid_qty, quotes.ask, quotes.ask_qty)
    out["ofi"] = np.bincount((ms - edges[0]) // freq_ms, ofi, n)
    spread_max = pd.Series(spread[live]).groupby(bar).max()
    out["spread_max_bp"] = spread_max.reindex(range(n)).to_numpy()
    return out


def trade_costs(trades: pd.DataFrame, quotes: pd.DataFrame, horizon_ms: int = 5000) -> pd.DataFrame:
    """Split what each aggressive trade paid into market-maker profit and price impact.

    effective spread = realised spread + price impact, all in basis points of the mid
    just before the trade. The realised part is what is left for the market maker once
    the price has had `horizon_ms` to move.
    """
    qms = quotes.ms.to_numpy()
    mid = ((quotes.bid + quotes.ask) / 2).to_numpy()
    t = trades.ms.to_numpy()
    before = np.searchsorted(qms, t, side="left") - 1  # strictly earlier quote
    after = np.searchsorted(qms, t + horizon_ms, side="right") - 1
    ok = (before >= 0) & (t + horizon_ms <= qms[-1])
    m0, m1 = mid[before[ok]], mid[after[ok]]
    side, price = trades.side.to_numpy()[ok], trades.price.to_numpy()[ok]
    return pd.DataFrame(
        {
            "ms": t[ok],
            "usd": price * trades.qty.to_numpy()[ok],
            "effective": 2 * side * (price - m0) / m0 * BP,
            "realised": 2 * side * (price - m1) / m0 * BP,
            "impact": 2 * side * (m1 - m0) / m0 * BP,
        }
    )


def trade_bars(trades: pd.DataFrame, freq_ms: int = 1000) -> pd.DataFrame:
    """Traded dollars, signed dollars, closing price and a spread proxy per bar.

    `bounce_bp` is the gap between the last buyer-led and the last seller-led trade price.
    It needs no quotes, so it also works for periods where no quote ticks exist.
    """
    usd = trades.price * trades.qty
    bar = pd.Index(trades.ms // freq_ms, name="bar")
    g = pd.DataFrame({"usd": usd.to_numpy(), "signed": (usd * trades.side).to_numpy()}, bar)
    out = g.groupby(level=0).sum()
    price = pd.Series(trades.price.to_numpy(), bar)
    out["price"] = price.groupby(level=0).last()
    out["low"] = price.groupby(level=0).min()
    buys = (trades.side > 0).to_numpy()
    last_buy = price[buys].groupby(level=0).last()
    last_sell = price[~buys].groupby(level=0).last()
    out["bounce_bp"] = (last_buy - last_sell) / out.price * BP
    full = pd.RangeIndex(out.index[0], out.index[-1] + 1)
    out = out.reindex(full)
    out[["usd", "signed"]] = out[["usd", "signed"]].fillna(0)
    out["price"] = out.price.ffill()
    out["low"] = out.low.fillna(out.price)
    out.index = pd.to_datetime((full + 1) * freq_ms, unit="ms")
    return out


def sweep_cost_bp(size_usd, d1, d2, d5):
    """Average slippage in basis points of selling `size_usd` straight into the book.

    The snapshots give the dollars resting within 1%, 2% and 5% of mid. Liquidity is
    assumed to be spread evenly inside each band. NaN when the order would eat through
    the full 5%, because the data says nothing about what lies beyond.
    """
    size = np.asarray(size_usd, float)
    cost, left, edge_low, seen = 0.0, size, 0.0, 0.0
    for edge, depth in ((100.0, d1), (200.0, d2), (500.0, d5)):
        band = np.asarray(depth, float) - seen
        take = np.minimum(left, band)
        reach = np.divide(take, band, out=np.zeros_like(take * band), where=band > 0)
        cost = cost + take * (edge_low + reach * (edge - edge_low) / 2)
        left, seen, edge_low = left - take, np.asarray(depth, float), edge
    return np.where(left > 1e-6, np.nan, cost / size)


def market_orders(trades: pd.DataFrame, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Arrival times in seconds and types (0 sell, 1 buy) of aggressive orders.

    One large order fills at many prices and shows up as many trades. Trades on the same
    side in the same millisecond are treated as one order. Clocks tick in milliseconds, so
    each order gets a random position inside its own millisecond to break ties.
    """
    buy = (trades.side.to_numpy() > 0).astype(np.int64)
    key = np.unique(trades.ms.to_numpy() * 2 + buy)
    t = key // 2 + np.random.default_rng(seed).random(len(key))
    order = np.argsort(t)
    return t[order] / 1000, key[order] % 2
