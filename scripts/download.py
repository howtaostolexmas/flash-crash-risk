"""Download all raw data used in the study (about 2.5 GB) into data/raw."""

from datetime import date
from pathlib import Path

from flashrisk.download import daily_path, days, fetch_all, kline_path, months

RAW = Path("data/raw")
START, END = date(2023, 1, 1), date(2026, 12, 31)
SYMBOLS = ("BTCUSDT", "ETHUSDT")

# Tick data, only around the two crashes that are studied second by second.
# Best bid/ask ticks stop in March 2024, so 2025 has trades but no quotes.
TRADES = days(date(2023, 8, 14), date(2023, 8, 18)) + days(date(2025, 10, 6), date(2025, 10, 11))
QUOTES = days(date(2023, 8, 14), date(2023, 8, 18))


def main() -> None:
    groups = {
        "1-minute candles": [
            kline_path(s, m) for s in SYMBOLS for m in months(date(2022, 12, 1), END)
        ],
        "order book depth": [
            daily_path("bookDepth", s, d) for s in SYMBOLS for d in days(START, END)
        ],
        "trades": [daily_path("aggTrades", "BTCUSDT", d) for d in TRADES],
        "best bid/ask ticks": [daily_path("bookTicker", "BTCUSDT", d) for d in QUOTES],
    }
    for name, paths in groups.items():
        print(f"{name}: {len(paths)} files")
        out = fetch_all(paths, RAW)
        for path in out["missing"]:
            print(f"  not in the archive: {path}")


if __name__ == "__main__":
    main()
