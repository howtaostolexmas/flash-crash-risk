"""Turn raw Binance files into clean, causal tables.

Time convention used everywhere: a row labelled `t` holds only what was known at
time `t`. A candle that covers 12:00:00 to 12:00:59 is therefore labelled 12:01.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

LEVELS = (1, 2, 5)  # percent from the mid price
STALE_AFTER = pd.Timedelta("3min")


def read_zip(path: Path, names: list[str]) -> pd.DataFrame:
    """Read a one-file archive zip. Older files have no header row, newer ones do."""
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            has_header = not f.readline()[:1].isdigit()
        with z.open(name) as f:
            table = pacsv.read_csv(
                pa.PythonFile(f),
                read_options=pacsv.ReadOptions(
                    column_names=names, skip_rows=int(has_header), block_size=1 << 24
                ),
            )
    return table.to_pandas()


# --- one-minute candles ------------------------------------------------------------

KLINE = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote",
         "trades", "taker_base", "taker_quote", "ignore"]  # fmt: skip


def load_candles(files: list[Path]) -> pd.DataFrame:
    """Candles on a complete one-minute grid, labelled by the end of the minute.

    `flow` is signed taker volume in dollars: buys minus sells.
    """
    df = pd.concat([read_zip(f, KLINE) for f in sorted(files)], ignore_index=True)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.open_time, unit="ms")).as_unit("ns")
    df.index += pd.Timedelta("1min")
    df = df[~df.index.duplicated()].sort_index()
    df["flow"] = 2 * df.taker_quote - df.quote
    df = df[["open", "high", "low", "close", "quote", "trades", "flow"]].astype(float)
    full = pd.date_range(df.index[0], df.index[-1], freq="1min", name="time", unit="ns")
    return df.reindex(full)


# --- order book depth snapshots ----------------------------------------------------


def load_depth_day(path: Path) -> pd.DataFrame:
    """One day of snapshots. Columns b1..b5 and a1..a5: dollars within x% of mid.

    vb1 and va1 are the average prices of that liquidity, kept for quality control.
    """
    raw = read_zip(path, ["time", "pct", "base", "notional"])
    raw["time"] = pd.to_datetime(raw.time).dt.as_unit("ns")
    raw = raw.drop_duplicates(["time", "pct"])
    wide = raw.pivot(index="time", columns="pct", values=["base", "notional"])
    out = {}
    for side, sign in (("b", -1), ("a", 1)):
        for level in LEVELS:
            out[f"{side}{level}"] = wide["notional"].get(float(sign * level))
        out[f"v{side}1"] = out[f"{side}1"] / wide["base"].get(float(sign))
    return pd.DataFrame(out)


def flag_bad_depth(depth: pd.DataFrame, low: np.ndarray, high: np.ndarray) -> pd.Series:
    """True where the book cannot be right, given the prices traded in that minute.

    Liquidity counted "within 1% below mid" must have an average price inside that
    band. When Binance's own copy of the book keeps a dead order far above the market,
    the mid it measures from is wrong and every depth number in the row is wrong with
    it. The average price gives this away.
    """
    tol = 0.001
    bid_ok = depth.vb1.between(low * (0.99 - tol), high * (1 + tol))
    ask_ok = depth.va1.between(low * (1 - tol), high * (1.01 + tol))
    ordered = (depth.b1 <= depth.b2) & (depth.b2 <= depth.b5)
    ordered &= (depth.a1 <= depth.a2) & (depth.a2 <= depth.a5)
    return ~(bid_ok & ask_ok & ordered)


def depth_panel(snapshots: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    """Last good snapshot known at the end of each minute, blank once it is too old."""
    containing = snapshots.index.floor("min") + pd.Timedelta("1min")
    bars = candles[["low", "high"]].reindex(containing)
    bad = flag_bad_depth(snapshots, bars.low.to_numpy(), bars.high.to_numpy())
    good = snapshots.loc[~bad.to_numpy(), [f"{s}{x}" for s in "ba" for x in LEVELS]]
    panel = pd.merge_asof(
        pd.DataFrame(index=candles.index), good,
        left_index=True, right_index=True, tolerance=STALE_AFTER,
    )  # fmt: skip
    minutes = pd.Series(bad.to_numpy(), index=containing).groupby(level=0).max()
    panel["bad"] = minutes.reindex(panel.index)
    return panel


# --- tick data ---------------------------------------------------------------------

TRADE = ["id", "price", "qty", "first", "last", "ms", "maker_buy"]
QUOTE = ["id", "bid", "bid_qty", "ask", "ask_qty", "ms", "event_ms"]


def load_trades(path: Path) -> pd.DataFrame:
    """Trades with `side` = +1 when the buyer was the aggressor and -1 for the seller."""
    df = read_zip(path, TRADE)
    df["side"] = np.where(df.maker_buy.astype(str).str.lower() == "true", -1, 1)
    return df.sort_values("id")[["ms", "price", "qty", "side"]].reset_index(drop=True)


def load_quotes(path: Path) -> pd.DataFrame:
    """Every change of the best bid and ask, in exchange order."""
    df = read_zip(path, QUOTE).sort_values("id")
    df = df[(df.bid > 0) & (df.ask > df.bid)]
    return df[["ms", "bid", "bid_qty", "ask", "ask_qty"]].reset_index(drop=True)
