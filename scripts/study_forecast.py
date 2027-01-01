"""Can sharp drops be forecast, and does the order book help? Follows ANALYSIS_PLAN.md.

`--rehearse` trains on 2023 and scores 2024, so the code can be debugged without ever
touching the test years.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

from flashrisk.crash import fit_crash_model
from flashrisk.forecast import (
    book_features,
    boosting,
    bootstrap_skill,
    calibration,
    episodes,
    jump_features,
    logistic,
    price_features,
    score,
    week_of,
    worst_ahead,
)  # fmt: skip
from flashrisk.hawkes import Hawkes, ks_statistic, poisson_loglik
from flashrisk.hawkes import fit as fit_hawkes
from flashrisk.jumps import fit_jump_diffusions, kou_tail, merton_tail
from flashrisk.results import save

HORIZON = 10
FIT_START = "2023-01-09"  # a week of depth history is needed first
PAIRS = [("C", "B"), ("B", "A"), ("C", "A"), ("boost C", "boost A"), ("boost C", "C"),
         ("hawkes", "poisson"), ("poisson", "gaussian"), ("C", "hawkes")]  # fmt: skip


def describe_jumps(model, r: pd.Series) -> dict:
    """How well each shock model fits, and whether jumps cluster."""
    z = model.vol.standardise(r).to_numpy()
    z = z[np.isfinite(z)]
    fits = fit_jump_diffusions(z)
    tails = []
    for k in (3, 5, 8, 12):
        tails.append({
            "k": k, "observed": float((z < -k).mean()),
            "normal": float(norm.cdf(-k, *fits["normal"]["params"])),
            "merton": float(merton_tail(np.array([k]), *fits["merton"]["params"])[0]),
            "kou": float(kou_tail(k, *fits["kou"]["params"])),
        })  # fmt: skip
    t, d = model.jumps(r)
    n, end = len(t), len(r)
    flat = Hawkes(model.poisson, np.zeros((2, 2, 1)), np.ones(1))
    # The same test on raw returns, where quiet and busy periods have not been removed.
    raw = r.to_numpy()
    cut = np.nanquantile(np.abs(raw), 1 - n / len(raw))
    t2 = np.flatnonzero(np.abs(raw) > cut)
    d2 = (raw[t2] > 0).astype(int)
    naive = fit_hawkes(t2, d2, end, (0.5, 0.02), dims=2, beta_bounds=(1e-5, 2.0))

    def summary(h, t, d):
        by_scale = h.alpha.sum(axis=(0, 1)) / 2
        return {
            "events": len(t), "branching": h.branching,
            "half_life_minutes": np.log(2) / h.beta, "children_by_scale": by_scale,
            "gain_per_event": (h.loglik(t, d, end) - poisson_loglik(t, d, end)) / len(t),
            "ks": ks_statistic(h, t, d),
        }  # fmt: skip

    return {
        "shock_models": fits, "tails": tails, "jumps_per_day": n / end * 1440,
        "core": model.core, "threshold": model.threshold,
        "volatility_weights": model.vol.weights,
        "hawkes_raw_returns": summary(naive, t2, d2),
        "hawkes_after_volatility": summary(model.hawkes, t, d),
        "poisson_ks": ks_statistic(flat, t, d),
    }  # fmt: skip


def show(symbol: str, drop: float, res: dict) -> None:
    print(f"\n{symbol}, drop of {drop:.0%}")
    s, ci = res["scores"], res["intervals"]
    for k, v in s.items():
        print(
            f"  {k:9s} skill {v['skill']:.4f} {np.round(ci[k], 4)}  "
            f"AP {v['average_precision']:.3f}  AUC {v['roc_auc']:.3f}"
        )
    for a, b in PAIRS:
        gap = s[a]["skill"] - s[b]["skill"]
        print(f"  {a} - {b}: {gap:+.4f} {np.round(ci[f'{a} - {b}'], 4)}")
    print(" ", res["alarm"])


def run(symbol: str, rehearse: bool) -> None:
    panel = pd.read_parquet(f"data/panel/{symbol}.parquet")
    split, stop = ("2023-12-31", "2024-12-31") if rehearse else ("2024-12-31", "2026-11-30")
    panel = panel[:stop]
    r = np.log(panel.close).diff().fillna(0.0)
    model = fit_crash_model(r["2023-01-01":split])

    groups = {"A": price_features(panel, model), "B": jump_features(panel, model),
              "C": book_features(panel)}  # fmt: skip
    x = pd.concat(groups.values(), axis=1)
    columns = {"A": list(groups["A"]), "B": list(groups["A"]) + list(groups["B"]), "C": list(x)}
    ahead = worst_ahead(panel, HORIZON)
    usable = ahead.notna() & np.isfinite(x).all(axis=1)
    edge = pd.Timestamp(split) + pd.Timedelta("1D")
    train = usable & (x.index >= FIT_START) & (x.index <= edge - pd.Timedelta(HORIZON, "min"))
    in_test = ahead.notna() & (x.index > edge)
    test = usable & in_test
    when = x.index[test]
    out = {"symbol": symbol, "train_minutes": int(train.sum()), "test_minutes": int(test.sum())}
    out["jumps"] = describe_jumps(model, r["2023-01-01":split])

    store = {}
    for drop in (0.01, 0.02):
        y = ahead <= -drop
        base = float(y[train].mean())
        forecasts = {
            kind: model.probability(r, when, drop, HORIZON, kind)
            for kind in ("gaussian", "poisson", "hawkes")
        }
        fitted = {}
        for name, cols in columns.items():
            fitted[name] = logistic().fit(x.loc[train, cols], y[train])
            forecasts[name] = fitted[name].predict_proba(x.loc[test, cols])[:, 1]
        for name in ("A", "C"):
            boost = boosting().fit(x.loc[train, columns[name]], y[train])
            forecasts[f"boost {name}"] = boost.predict_proba(x.loc[test, columns[name]])[:, 1]

        yt = y[test]
        # An alarm that fires on 1% of training minutes, judged on whole episodes.
        cut = np.quantile(fitted["C"].predict_proba(x.loc[train])[:, 1], 0.99)
        alarm = forecasts["C"] > cut
        label = episodes(yt)
        caught = pd.Series(alarm[label >= 0]).groupby(label[label >= 0]).agg(["first", "max"])
        out[f"drop_{drop:.0%}"] = {
            "train_rate": base,
            "scores": {k: score(yt, p, base) for k, p in forecasts.items()},
            "intervals": bootstrap_skill(yt, forecasts, base, week_of(when), PAIRS),
            "calibration": {k: calibration(yt, forecasts[k]) for k in ("gaussian", "hawkes", "C")},
            "coefficients": dict(zip(columns["C"], fitted["C"][-1].coef_[0], strict=True)),
            "alarm": {
                "share_of_minutes": float(alarm.mean()), "precision": float(yt[alarm].mean()),
                "drop_minutes_caught": float(alarm[yt].mean()), "episodes": len(caught),
                "episodes_warned_at_first_minute": float(caught["first"].mean()),
                "episodes_warned_at_any_minute": float(caught["max"].mean()),
            },
            "drop_minutes_in_period": int(y[in_test].sum()),
            "drop_minutes_lost_to_bad_depth": float(1 - y[test].sum() / y[in_test].sum()),
            "minutes_lost_to_bad_depth": float(1 - test.sum() / in_test.sum()),
        }  # fmt: skip
        store[drop] = {"y": yt, "p": pd.DataFrame(forecasts, when), "fitted": fitted["C"]}
        s, ci = out[f"drop_{drop:.0%}"]["scores"], out[f"drop_{drop:.0%}"]["intervals"]
        show(symbol, drop, out[f"drop_{drop:.0%}"])

    tag = "rehearsal_" if rehearse else ""
    Path("data/model").mkdir(exist_ok=True)
    joblib.dump({"model": model, "columns": columns["C"], "store": store},
                f"data/model/{tag}{symbol}.joblib")  # fmt: skip
    save(f"{'data/model' if rehearse else 'results'}/{tag}forecast_{symbol}.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    args = parser.parse_args()
    for symbol in args.symbols:
        run(symbol, args.rehearse)
