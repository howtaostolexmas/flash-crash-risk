"""Price impact law, simulator check on the test years, and the forced-sale stress table."""

import numpy as np
import pandas as pd

from flashrisk.forecast import worst_ahead
from flashrisk.jumps import fit_volatility
from flashrisk.measures import sweep_cost_bp
from flashrisk.results import save
from flashrisk.stress import (
    WEEK,
    fit_market,
    forced_sale,
    pressure,
    relative_depth,
    signed_power,
    simulate,
)  # fmt: skip

DROPS = (0.0025, 0.005, 0.01, 0.015, 0.02, 0.03)
SIZES = (0.5, 1, 2, 4)
DEPTHS = (1.0, 0.5, 0.3)


def r2(y: pd.Series, x: pd.Series) -> float:
    """Out-of-sample: x is already a prediction, so nothing is refitted here."""
    ok = y.notna() & x.notna()
    return float(1 - ((y - x)[ok] ** 2).sum() / (y[ok] ** 2).sum())


def elasticities(panel: pd.DataFrame, top: float) -> dict:
    """log|return| on log|flow| and log depth, in the minutes with the largest flow.

    Depth is split into its usual level over the past week and today's gap to that level.
    Intervals come from resampling whole months.
    """
    r = np.log(panel.close).diff()
    depth = (panel.flow / pressure(panel)).abs()
    usual = panel[["b1", "a1"]].rolling(WEEK, min_periods=1440).median()
    usual = pd.Series(np.where(panel.flow < 0, usual.b1, usual.a1), panel.index)
    size = panel.flow.abs()
    large = size > size.quantile(1 - top)
    big = large & (np.sign(r) == np.sign(panel.flow)) & depth.notna() & usual.notna()
    y = np.log(r.abs()[big]).to_numpy()
    x = np.c_[
        np.ones(big.sum()), np.log(size[big]), np.log(usual[big]), np.log((depth / usual)[big])
    ]  # fmt: skip
    month = np.unique(panel.index[big].to_period("M").astype(str), return_inverse=True)[1]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    parts = [(x[month == m].T @ x[month == m], x[month == m].T @ y[month == m])
             for m in range(month.max() + 1)]  # fmt: skip
    rng, draws = np.random.default_rng(0), []
    for _ in range(1000):
        pick = rng.integers(0, len(parts), len(parts))
        draws.append(
            np.linalg.solve(sum(parts[i][0] for i in pick), sum(parts[i][1] for i in pick))
        )
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    names = ("flow", "usual_depth", "depth_vs_usual")
    out = {n: [float(v[i + 1]) for v in (beta, lo, hi)] for i, n in enumerate(names)}
    agree = float((np.sign(r) == np.sign(panel.flow))[large].mean())
    return out | {"minutes": len(y), "moves_with_flow": agree}


def main() -> None:
    out = {}
    for symbol in ("BTCUSDT", "ETHUSDT"):
        panel = pd.read_parquet(f"data/panel/{symbol}.parquet")
        train, test = panel["2023-01-02":"2024-12-31"], panel["2024-12-24":"2026-11-30"]
        vol = fit_volatility(np.log(train.close).diff().fillna(0))
        market = fit_market(train, vol)
        r = np.log(test.close).diff().fillna(0)

        # 1. Does flow over depth explain price moves in years the law has not seen?
        x = signed_power(pressure(test))
        usual = test[["b1", "a1"]].rolling(WEEK, min_periods=1440).median().mean(axis=1)
        flat = signed_power(test.flow / usual)
        flat_train = signed_power(
            train.flow / train[["b1", "a1"]].rolling(WEEK, min_periods=1440).median().mean(axis=1)
        )
        rt = np.log(train.close).diff()
        k_flat = float((flat_train * rt).sum() / (flat_train**2)[rt.notna()].sum())
        both = x.notna() & flat.notna() & (test.index >= "2025")
        impact = {
            "kappa": market.kappa,
            "r2_flow_over_current_depth": r2(r[both], market.kappa * x[both]),
            "r2_flow_over_usual_depth": r2(r[both], k_flat * flat[both]),
            "elasticity_top_10pct": elasticities(test["2025":], 0.10),
            "elasticity_top_1pct": elasticities(test["2025":], 0.01),
        }
        u = pressure(test)["2025":]
        cells = pd.cut(
            u, np.r_[-np.inf, -np.geomspace(2, 0.01, 12), np.geomspace(0.01, 2, 12), np.inf]
        )
        curve = pd.DataFrame({"u": u, "r": r["2025":] * 1e4}).groupby(cells, observed=True).mean()
        impact["curve"] = curve.to_dict("list")

        # 2. Started from real conditions, does the simulator drop as often as the market?
        bid, ask = relative_depth(test)
        ahead = worst_ahead(test, 10)
        ok = (bid.notna() & ask.notna() & ahead.notna() & (test.index >= "2025")).to_numpy()
        rows = np.flatnonzero(ok)[::20]
        start = [
            vol.averages(r)[rows],
            vol.factor(test.index[rows]),
            bid.iloc[rows],
            ask.iloc[rows],
        ]
        none = np.zeros((len(rows), 10))
        worst = simulate(market, *start, none, paths=200)[0]
        calm = simulate(market, *start, none, feedback=False, paths=200)[0]
        # the simulator only sees one price per minute, so compare it with closing prices
        closes = (test.close[::-1].rolling(10).min()[::-1].shift(-1) / test.close - 1)[ok]
        check = [{"drop": d, "real": float((closes <= -d).mean()),
                  "real_with_lows": float((ahead[ok] <= -d).mean()),
                  "simulated": float((worst <= -d).mean()),
                  "simulated_no_feedback": float((calm <= -d).mean())} for d in DROPS]  # fmt: skip

        # 3. What if somebody has to sell a lot, quickly, into a thin book?
        recent = panel[["b1", "b2", "b5"]]["2026-06-01":].median()
        table = []
        for depth in DEPTHS:
            for size in SIZES:
                w = forced_sale(market, size, depth)
                n = forced_sale(market, size, depth, feedback=False)
                table.append({
                    "depth": depth, "size": size, "size_musd": size * recent.b1 / 1e6,
                    "median": np.median(w), "worst_1pct": np.percentile(w, 1),
                    "p_drop_5pct": (w <= -0.05).mean(),
                    "median_no_feedback": np.median(n),
                    "worst_1pct_no_feedback": np.percentile(n, 1),
                })  # fmt: skip
        sweep = {f"{m}": [float(sweep_cost_bp(m * 1e6, *(recent * d))) for d in DEPTHS]
                 for m in (1, 10, 50, 100)}  # fmt: skip
        out[symbol] = {
            "impact": impact, "simulator_check": check, "forced_sale": table,
            "sweep_cost_bp": sweep, "normal_depth_musd": (recent / 1e6).to_dict(),
            "market": {
                "depth_beta": market.depth_beta, "flow_beta": market.flow_beta,
                "vol_power": market.vol_power, "lowest_depth": np.exp(market.depth_range[0]),
                "max_pressure": market.max_pressure,
            },
        }  # fmt: skip
        print(symbol, {k: v for k, v in impact.items() if k != "curve"})
        print(pd.DataFrame(check).round(5).to_string())
        print((pd.DataFrame(table)).round(4).to_string())
        print(sweep, out[symbol]["normal_depth_musd"])
    save("results/stress.json", out)


if __name__ == "__main__":
    main()
