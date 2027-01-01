"""Download files from the public Binance archive (data.binance.vision).

Every zip is checked against the SHA-256 file published next to it, and written
under a temporary name first, so an interrupted run never leaves a bad file behind.
"""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

BASE = "https://data.binance.vision/data/futures/um"
CHUNK = 1 << 20


def days(start: date, end: date) -> list[date]:
    """All dates from start to end, both included."""
    return [start + timedelta(d) for d in range((end - start).days + 1)]


def months(start: date, end: date) -> list[str]:
    """All months from start to end as YYYY-MM, both included."""
    first, last = start.year * 12 + start.month - 1, end.year * 12 + end.month - 1
    return [f"{m // 12}-{m % 12 + 1:02d}" for m in range(first, last + 1)]


def daily_path(kind: str, symbol: str, day: date) -> str:
    return f"daily/{kind}/{symbol}/{symbol}-{kind}-{day}.zip"


def kline_path(symbol: str, month: str, interval: str = "1m") -> str:
    return f"monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"


def _open(url: str, timeout: float = 60):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "flashrisk"}), timeout=timeout
    )


def fetch(path: str, root: Path, retries: int = 6) -> str:
    """Fetch one archive file. Returns 'cached', 'ok' or 'missing'."""
    target = root / path
    if target.exists():
        return "cached"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    for attempt in range(retries):
        try:
            with _open(f"{BASE}/{path}.CHECKSUM") as r:
                expected = r.read().decode().split()[0]
            digest = hashlib.sha256()
            with _open(f"{BASE}/{path}") as r, partial.open("wb") as f:
                while chunk := r.read(CHUNK):
                    digest.update(chunk)
                    f.write(chunk)
            if digest.hexdigest() != expected:
                raise OSError("checksum mismatch")
            partial.replace(target)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "missing"
            error: Exception = e
        except OSError as e:
            error = e
        time.sleep(2**attempt)
    partial.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {path}: {error}")


def fetch_all(paths: Iterable[str], root: Path, workers: int = 12) -> dict[str, list[str]]:
    """Fetch many files in parallel and group the paths by outcome."""
    paths = list(paths)
    out: dict[str, list[str]] = {"ok": [], "cached": [], "missing": []}
    with ThreadPoolExecutor(workers) as pool:
        results = pool.map(lambda p: fetch(p, root), paths)
        for i, (path, status) in enumerate(zip(paths, results, strict=True), 1):
            out[status].append(path)
            if i % 100 == 0 or i == len(paths):
                print(f"  {i}/{len(paths)}", flush=True)
    return out
