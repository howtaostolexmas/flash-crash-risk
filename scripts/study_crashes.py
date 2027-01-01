"""Two crashes second by second: 17 August 2023 (with quotes) and 10 October 2025."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from flashrisk.data import load_quotes, load_trades
from flashrisk.hawkes import Hawkes, activity_time, fit, ks_statistic
from flashrisk.jumps import fit_volatility
from flashrisk.measures import market_orders, quote_bars, trade_bars, trade_costs
from flashrisk.results import save
from flashrisk.stress import fit_market, pressure, signed_power

RAW, OUT = Path("data/raw/daily"), Path("data/ticks")
CRASHES = {
    "2023-08-17": {"hours": ("18:00", "24:00"), "core": ("21:30", "22:00"),
                   "replay": ("21:30", "22:30"),
                   "calm": ["2023-08-14", "2023-08-15", "2023-08-16"]},
    "2025-10-10": {"hours": ("18:00", "24:00"), "core": ("21:05", "21:35"),
                   "replay": ("20:30", "22:30"),
                   "calm": ["2025-10-07", "2025-10-08", "2025-10-09"]},
}  # fmt: skip
WINDOW, STEP = 600, 300  # seconds


def path(kind: str, day: str) -> Path:
    return RAW / kind / "BTCUSDT" / f"BTCUSDT-{kind}-{day}.zip"


def span(day: str, hours: tuple[str, str]) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(day)
    return tuple(start + pd.Timedelta(f"{h}:00") for h in hours)


def reflexivity(job) -> dict:
    """Branching ratio of market orders in one window, next to a placebo.

    The placebo has the same number of orders in every 10 seconds but no memory at all:
    times inside each 10 seconds are drawn at random. Whatever branching ratio it gets is
    caused by the changing pace of trading, not by orders triggering orders.
    Both are then fitted again in activity time, where the changing pace is removed.
    """
    start, t = job
    rng = np.random.default_rng(0)
    placebo = np.sort(((t // 10) + rng.random(len(t))) * 10)
    options = {"start_beta": (30.0, 1.0), "beta_bounds": (0.05, 5000)}
    out = {"time": start, "orders": len(t)}
    for name, x in {"real": t, "placebo": placebo}.items():
        h = fit(x, None, WINDOW, **options)
        out[name] = h.branching
        paced = activity_time(x, WINDOW, 10.0)
        fast = fit(paced, None, WINDOW, **options)
        out[f"{name}_paced"] = fast.branching
        if name == "real":
            out["ks"] = ks_statistic(h, x)
            out["ks_poisson"] = ks_statistic(
                Hawkes(np.array([len(x) / WINDOW]), np.zeros((1, 1, 1)), np.ones(1)), x
            )
            out["ks_paced"] = ks_statistic(fast, paced)
    return out


def windows(trades: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> list:
    t, _ = market_orders(trades)
    jobs = []
    for start in pd.date_range(lo, hi - pd.Timedelta(WINDOW, "s"), freq=f"{STEP}s"):
        s = start.value / 1e9
        a, b = np.searchsorted(t, [s, s + WINDOW])
        jobs.append((start, t[a:b] - s))
    return jobs


def summary(costs: pd.DataFrame, bars: pd.DataFrame, lo, hi) -> dict:
    """Averages over a period. Trading costs are weighted by dollars traded."""
    ms = costs.ms.to_numpy()
    c = costs[(ms >= lo.value // 10**6) & (ms < hi.value // 10**6)]
    b = bars[lo:hi]
    out = {k: float(np.average(c[k], weights=c.usd)) for k in ("effective", "realised", "impact")}
    out |= {
        "quoted_mean": float(b.spread_bp.mean()), "quoted_median": float(b.spread_bp.median()),
        "quoted_max": float(b.spread_max_bp.max()), "obi": float(b.obi.mean()),
        "top_usd": float(b.top_usd.median()), "usd_per_minute": float(c.usd.sum())
        / ((hi - lo).total_seconds() / 60),
    }  # fmt: skip
    step = b.resample("10s").agg({"mid": "last", "ofi": "sum"})
    ret = np.log(step.mid).diff()
    out["ofi_r2"] = float(ret.corr(step.ofi) ** 2)
    return out


def replay(
    panel: pd.DataFrame, market, kappa_linear: float, day: str, hours: tuple[str, str]
) -> dict:
    """Would this much net selling normally have moved the price this far?

    `frozen` uses the depth seen before the crash. The gap to the real path shows how
    much thinner the book must have been than it looked an hour earlier.
    """
    lo, hi = span(day, hours)
    before = panel[lo - pd.Timedelta("24h") : lo][["b1", "a1"]].median()
    part = panel[lo:hi]
    r = np.log(part.close).diff().fillna(0)
    frozen = part.flow / np.where(part.flow < 0, before.b1, before.a1)
    predicted = (market.kappa * signed_power(frozen)).where(r.index > lo, 0)
    linear = (kappa_linear * frozen).where(r.index > lo, 0)
    seen = (market.kappa * signed_power(pressure(panel))[lo:hi]).where(r.index > lo, 0)
    low = int(np.argmin(part.close))
    peak = int(np.argmax(part.close.to_numpy()[: low + 1]))
    real, normal = r.iloc[peak + 1 : low + 1].sum(), predicted.iloc[peak + 1 : low + 1].sum()
    good = bool(seen.iloc[peak + 1 : low + 1].notna().all())
    return {
        "time": [str(t) for t in part.index], "close": part.close.tolist(),
        "flow_musd": (part.flow / 1e6).tolist(), "frozen_path": predicted.cumsum().tolist(),
        "peak": str(part.index[peak]), "trough": str(part.index[low]),
        "real_drop": float(np.expm1(real)), "explained_by_flow": float(np.expm1(normal)),
        "explained_by_flow_and_depth": float(
            np.expm1(seen.iloc[peak + 1 : low + 1].sum())) if good else None,
        "net_selling_musd": float(-part.flow.iloc[peak + 1 : low + 1].sum() / 1e6),
        "depth_before_musd": float(before.b1 / 1e6),
        "explained_by_flow_linear": float(np.expm1(linear.iloc[peak + 1 : low + 1].sum())),
        "depth_musd": (part.b1 / 1e6).tolist(),
    }  # fmt: skip


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet("data/panel/BTCUSDT.parquet")
    train = panel["2023-01-02":"2024-12-31"]
    market = fit_market(train, fit_volatility(np.log(train.close).diff().fillna(0)))
    # The same law without the bend, to see whether conclusions hang on the exponent.
    u, r = pressure(train), np.log(train.close).diff()
    kappa_linear = float((u * r).sum() / (u**2).sum())
    out = {}
    with ProcessPoolExecutor() as pool:
        for day, spec in CRASHES.items():
            res = {"replay": replay(panel, market, kappa_linear, day, spec["replay"])}
            lo, hi = span(day, spec["hours"])
            trades = {d: load_trades(path("aggTrades", d)) for d in [day, *spec["calm"]]}
            bars = {d: trade_bars(t) for d, t in trades.items()}
            fits = {}
            for d, t in trades.items():
                a, b = span(d, spec["hours"])
                fits[d] = list(pool.map(reflexivity, windows(t, a, b)))
            res["reflexivity"] = {
                d: [{**f, "time": str(f["time"])} for f in v] for d, v in fits.items()
            }
            a, b = span(day, spec["core"])
            res["bounce"] = {
                "crash": float(bars[day].bounce_bp[a:b].mean()),
                "calm": float(np.mean([
                    bars[d].bounce_bp[slice(*span(d, spec["core"]))].mean() for d in spec["calm"]
                ])),
            }  # fmt: skip
            if path("bookTicker", day).exists():
                periods = {}
                for d in [day, *spec["calm"]]:
                    quotes = load_quotes(path("bookTicker", d))
                    q = quote_bars(quotes)
                    top = (quotes.bid * quotes.bid_qty + quotes.ask * quotes.ask_qty) / 2
                    second = pd.to_datetime((quotes.ms // 1000 + 1) * 1000, unit="ms")
                    q["top_usd"] = top.groupby(second.to_numpy()).median().reindex(q.index).ffill()
                    costs = trade_costs(trades[d], quotes)
                    periods[d] = summary(costs, q, *span(d, spec["core"]))
                    if d == day:
                        both = q.join(bars[d][["usd", "signed", "bounce_bp", "price"]])
                        both[lo:hi].to_parquet(OUT / f"{day}.parquet")
                        m = both[lo:hi].resample("1min").mean()
                        res["bounce"]["correlation_with_quotes"] = float(
                            m.bounce_bp.corr(m.spread_bp, method="spearman")
                        )
                res["costs"] = {
                    "crash": periods[day],
                    "calm": pd.DataFrame([periods[d] for d in spec["calm"]]).mean().to_dict(),
                }
            else:
                bars[day][lo:hi].to_parquet(OUT / f"{day}.parquet")
            out[day] = res
            print(day, res["bounce"], res.get("costs"))
            print({k: v for k, v in res["replay"].items() if not isinstance(v, list)})
            for d, v in fits.items():
                f = pd.DataFrame(v).set_index("time")
                print(
                    d,
                    f[["orders", "real", "placebo", "real_paced", "placebo_paced", "ks"]]
                    .describe()
                    .loc[["min", "50%", "max"]],
                )
                if d == day:
                    cols = ["orders", "real", "placebo", "real_paced", "placebo_paced"]
                    print(f[cols].iloc[36:54].round(3).to_string())
    save("results/crashes.json", out)


if __name__ == "__main__":
    main()
