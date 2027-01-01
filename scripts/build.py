"""Build one clean minute table per symbol, and report on data quality."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from flashrisk.data import depth_panel, flag_bad_depth, load_candles, load_depth_day
from flashrisk.results import save

RAW, OUT = Path("data/raw"), Path("data/panel")


def build(symbol: str, pool: ProcessPoolExecutor) -> dict:
    candles = load_candles(list((RAW / f"monthly/klines/{symbol}/1m").glob("*.zip")))
    files = sorted((RAW / f"daily/bookDepth/{symbol}").glob("*.zip"))
    snapshots = pd.concat(pool.map(load_depth_day, files, chunksize=8)).sort_index()
    snapshots = snapshots[~snapshots.index.duplicated()]
    panel = candles.join(depth_panel(snapshots, candles))
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT / f"{symbol}.parquet")

    inside = snapshots[: candles.index[-1]]
    bars = candles.reindex(inside.index.floor("min") + pd.Timedelta("1min"))
    bad = flag_bad_depth(inside, bars.low.to_numpy(), bars.high.to_numpy())
    share = bad.groupby(bad.index.normalize()).mean()
    broken = share[share > 0.5].index
    # the one day everybody will want to look at
    naive = inside.b1["2025-10-10 21:00":"2025-10-10 21:30"]
    before = inside.b1["2025-10-09"]
    return {
        "minutes": len(panel["2023":]),
        "candles_missing": int(candles.close.isna().sum()),
        "depth_files": len(files),
        "snapshots": len(inside),
        "bad_snapshots": float(bad.mean()),
        "days_mostly_broken": len(broken),
        "broken_days": [str(d.date()) for d in broken],
        "minutes_without_good_depth": float(panel["2023":].b1.isna().mean()),
        "crash_2025": {
            "raw_bid_depth_musd": float(naive.median() / 1e6),
            "day_before_musd": float(before.median() / 1e6),
            "flagged": float(bad["2025-10-10 21:00":"2025-10-10 21:30"].mean()),
        },
    }


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        report = {s: build(s, pool) for s in ("BTCUSDT", "ETHUSDT")}
    save("results/data_quality.json", report)
    for symbol, r in report.items():
        print(symbol, {k: v for k, v in r.items() if k != "broken_days"})
