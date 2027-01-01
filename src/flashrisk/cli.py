"""`flashrisk live`: liquidity and crash risk right now, from Binance's public API."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from importlib.resources import files

import numpy as np
import pandas as pd

from .crash import CrashModel
from .measures import BP, imbalance

API = "https://fapi.binance.com/fapi/v1"
MINUTE = 60_000


def get(path: str):
    request = urllib.request.Request(f"{API}/{path}", headers={"User-Agent": "flashrisk"})
    with urllib.request.urlopen(request, timeout=15) as r:
        return json.load(r)


def recent_returns(symbol: str, pages: int = 4) -> pd.Series:
    """One-minute log returns for the last few days, finished minutes only."""
    now = get("time")["serverTime"]
    rows, end = [], now // MINUTE * MINUTE - 1
    for _ in range(pages):
        page = get(f"klines?symbol={symbol}&interval=1m&limit=1500&endTime={end}")
        rows = page + rows
        end = page[0][0] - 1
    index = pd.to_datetime([r[0] + MINUTE for r in rows], unit="ms").as_unit("ns")
    close = pd.Series([float(r[4]) for r in rows], index)
    return np.log(close).diff().fillna(0.0)


def walk_book(levels: np.ndarray, usd: float) -> float:
    """Average slippage in basis points of a market order, against the best price.

    NaN when the order is larger than all the levels given.
    """
    price, value = levels[:, 0], levels[:, 0] * levels[:, 1]
    before = np.concatenate([[0], np.cumsum(value)[:-1]])
    take = np.clip(usd - before, 0, value)
    if take.sum() < usd * (1 - 1e-9):
        return float("nan")
    coins = (take / price).sum()
    return abs(usd / coins / price[0] - 1) * BP


def snapshot(symbol: str, model: CrashModel) -> str:
    book = get(f"depth?symbol={symbol}&limit=1000")
    bids, asks = (np.array(book[k], float) for k in ("bids", "asks"))
    mid = (bids[0, 0] + asks[0, 0]) / 2
    reach = min(1 - bids[-1, 0] / mid, asks[-1, 0] / mid - 1)
    near_bid = bids[bids[:, 0] >= mid * (1 - reach)].prod(axis=1).sum()
    near_ask = asks[asks[:, 0] <= mid * (1 + reach)].prod(axis=1).sum()
    r = recent_returns(symbol)
    chance = {d: model.probability(r, r.index[-1:], drop=d, paths=200_000)[0] for d in (0.01, 0.02)}
    lines = [
        f"{symbol}  {r.index[-1]:%Y-%m-%d %H:%M} UTC  mid {mid:,.2f}",
        f"  spread              {(asks[0, 0] - bids[0, 0]) / mid * BP:.3f} bp",
        f"  book within {reach * BP:3.0f} bp   ${near_bid / 1e6:,.1f}M bid, "
        f"${near_ask / 1e6:,.1f}M ask (imbalance {imbalance(near_bid, near_ask):+.2f})",
    ]
    for size in (1, 5, 10):
        cost = walk_book(bids, size * 1e6)
        text = "more than the visible book" if np.isnan(cost) else f"{cost:.2f} bp"
        lines.append(f"  sell ${size}M at once    {text}")
    for d, p in chance.items():
        lines.append(f"  chance of a {d:.0%} drop within 10 minutes: {p:.3%}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="flashrisk", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    live = sub.add_parser("live", help="spread, depth, selling cost and crash risk right now")
    live.add_argument("--symbol", default="BTCUSDT", choices=["BTCUSDT", "ETHUSDT"])
    live.add_argument("--every", type=int, metavar="SECONDS", help="repeat until stopped")
    args = parser.parse_args()
    model = CrashModel.load(str(files("flashrisk") / "params" / f"{args.symbol}.npz"))
    while True:
        print(snapshot(args.symbol, model), flush=True)
        if not args.every:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
