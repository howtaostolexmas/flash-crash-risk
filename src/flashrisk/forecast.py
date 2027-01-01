"""Forecast sharp drops and score the forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .crash import CrashModel
from .measures import imbalance

WEEK = 7 * 1440


def worst_ahead(candles: pd.DataFrame, horizon: int) -> pd.Series:
    """Lowest price over the next `horizon` minutes, relative to the close now."""
    low = candles.low[::-1].rolling(horizon).min()[::-1].shift(-1)
    return low / candles.close - 1


def price_features(candles: pd.DataFrame, model: CrashModel) -> pd.DataFrame:
    r = np.log(candles.close).diff()
    f = pd.DataFrame(index=candles.index)
    avg = model.vol.averages(r)
    for j, name in enumerate(("5m", "30m", "4h", "1d")):
        f[f"vol_{name}"] = 0.5 * np.log(avg[:, j] + model.vol.floor)
    sigma = np.log(model.vol.forecast(r))
    f["vol_next"] = sigma
    f["vol_next_sq"] = (sigma - np.log(1e-3)) ** 2
    f["season"] = np.log(model.vol.factor(candles.index))
    span = np.log(candles.high / candles.low)
    for m in (1, 10, 60):
        f[f"range_{m}m"] = np.log(span.rolling(m).mean() + 1e-5)
    for m in (1, 10, 60, 1440):
        f[f"ret_{m}m"] = r.rolling(m).sum() / (np.exp(sigma) * np.sqrt(m))
    usual = candles.quote.rolling(WEEK, min_periods=1440).median()
    for m in (1, 10):
        f[f"volume_{m}m"] = np.log((candles.quote.rolling(m).mean() + 1) / usual)
    return f


def jump_features(candles: pd.DataFrame, model: CrashModel) -> pd.DataFrame:
    lam = model.hawkes.intensity(model.states(np.log(candles.close).diff()))
    return pd.DataFrame(np.log(lam), candles.index, ["jump_down", "jump_up"])


def book_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Order book inputs. Depth is compared with its own past week because it drifts."""
    f = pd.DataFrame(index=panel.index)
    for c in ("b1", "a1", "b5", "a5"):
        depth = np.log(panel[c])
        f[f"depth_{c}"] = depth - np.log(panel[c].rolling(WEEK, min_periods=1440).median())
    f["depth_change"] = np.log(panel.b1 / panel.b1.shift(10))
    f["near_share"] = np.log(panel.b1 / panel.b5)
    f["obi_1"] = imbalance(panel.b1, panel.a1)
    f["obi_5"] = imbalance(panel.b5, panel.a5)
    for m in (1, 10):
        flow = panel.flow.rolling(m).sum()
        pressure = flow / np.where(flow < 0, panel.b1, panel.a1)
        f[f"pressure_{m}m"] = np.sign(pressure) * np.abs(pressure) ** 0.75
        f[f"turnover_{m}m"] = np.log((panel.quote.rolling(m).sum() + 1) / (panel.b1 + panel.a1))
    return f


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def boosting(seed: int = 0):
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=2000,
        l2_regularization=10.0, early_stopping=False, random_state=seed,
    )  # fmt: skip


# --- scores ------------------------------------------------------------------------


def log_loss(y, p) -> np.ndarray:
    """Loss of each forecast, so that it can be summed by week."""
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return -np.where(np.asarray(y, bool), np.log(p), np.log1p(-p))


def score(y, p, base_rate) -> dict:
    ref = log_loss(y, np.full(len(y), base_rate)).mean()
    return {
        "skill": float(1 - log_loss(y, p).mean() / ref),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "mean_forecast": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }


def week_of(index: pd.DatetimeIndex) -> np.ndarray:
    return ((index - pd.Timestamp("2018-01-01")) // pd.Timedelta("7D")).to_numpy()


def bootstrap_skill(y, forecasts: dict, base_rate, weeks, pairs=(), reps=2000, seed=0) -> dict:
    """95% intervals for each skill score and for differences between pairs of models.

    Whole weeks are resampled, because sharp drops come in clusters and minutes inside a
    cluster are not separate pieces of evidence.
    """
    _, w = np.unique(weeks, return_inverse=True)
    n = w.max() + 1
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=reps)
    ref = draws @ np.bincount(w, log_loss(y, np.full(len(y), base_rate)))
    skill = {k: 1 - draws @ np.bincount(w, log_loss(y, p)) / ref for k, p in forecasts.items()}
    interval = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]  # noqa: E731
    out = {k: interval(v) for k, v in skill.items()}
    out.update({f"{a} - {b}": interval(skill[a] - skill[b]) for a, b in pairs})
    return out


def calibration(y, p, edges=(0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1)) -> list[dict]:
    cell = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    g = pd.DataFrame({"p": np.asarray(p), "y": np.asarray(y, float), "cell": cell}).groupby("cell")
    t = g.agg(forecast=("p", "mean"), observed=("y", "mean"), minutes=("y", "size"))
    return [{"from": edges[i], "to": edges[i + 1], **row} for i, row in t.to_dict("index").items()]


def episodes(hit: pd.Series, gap: int = 60) -> np.ndarray:
    """Number each drop. Crash minutes less than `gap` minutes apart are one episode.

    Minutes that are not followed by a drop get -1.
    """
    t = np.flatnonzero(hit.to_numpy())
    out = np.full(len(hit), -1)
    if len(t):
        minute = (hit.index[t] - hit.index[0]) // pd.Timedelta("1min")
        out[t] = np.concatenate([[0], np.cumsum(np.diff(minute) > gap)])
    return out
