import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from flashrisk.cli import walk_book
from flashrisk.crash import CrashModel, fit_crash_model
from flashrisk.forecast import (
    book_features,
    bootstrap_skill,
    calibration,
    episodes,
    log_loss,
    score,
    worst_ahead,
)  # fmt: skip
from flashrisk.hawkes import Hawkes
from flashrisk.jumps import (
    Volatility,
    core_scale,
    fit_jump_diffusions,
    fit_volatility,
    jump_threshold,
    kou_logpdf,
    kou_tail,
    merton_logpdf,
    merton_tail,
)  # fmt: skip
from flashrisk.stress import fit_market, forced_sale


def returns(n=60_000, sd=5e-4, seed=0, jumps=0.0):
    rng = np.random.default_rng(seed)
    r = sd * rng.standard_normal(n)
    hit = rng.random(n) < jumps
    r[hit] += rng.choice([-1, 1], hit.sum()) * sd * (8 + rng.exponential(2, hit.sum()))
    return pd.Series(r, pd.date_range("2024-01-01", periods=n, freq="1min", unit="ns"))


def fake_panel(n=40_000, seed=0):
    """A market that obeys the simulator's own price rule, with kappa = 0.005."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=n, freq="1min", unit="ns")
    bid = 1e8 * np.exp(0.2 * rng.standard_normal(n))
    ask = 1e8 * np.exp(0.2 * rng.standard_normal(n))
    flow = 5e6 * rng.standard_t(5, n)
    used = np.where(flow < 0, np.roll(bid, 1), np.roll(ask, 1))
    r = 0.005 * np.sign(flow) * np.abs(flow / used) ** 0.75 + 2e-4 * rng.standard_normal(n)
    close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame(
        {"close": close, "high": close, "low": close, "quote": np.abs(flow) * 3, "flow": flow,
         "b1": bid, "a1": ask, "b5": 4 * bid, "a5": 4 * ask}, index
    )  # fmt: skip


# --- volatility and jumps ---


def test_volatility_forecast_uses_only_the_past():
    r = returns(10_000)
    v = fit_volatility(r)
    changed = r.copy()
    changed.iloc[5000:] *= 50
    pd.testing.assert_series_equal(v.forecast(r).iloc[:5000], v.forecast(changed).iloc[:5000])
    assert v.forecast(changed).iloc[5000] > v.forecast(r).iloc[5000]


def test_constant_volatility_is_recovered():
    r = returns()
    z = fit_volatility(r).standardise(r)
    assert z.iloc[3000:].std() == pytest.approx(1, abs=0.03)


def test_jump_threshold_false_alarm_rate():
    p_day = 1 - (1 - 2 * norm.sf(jump_threshold(0.01))) ** 1440
    assert p_day == pytest.approx(0.01)


def test_core_scale_ignores_outliers():
    x = np.random.default_rng(0).standard_normal(100_000)
    x[:500] = 100
    assert core_scale(x) == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize(
    "logpdf,params",
    [(merton_logpdf, (0.1, 1, 0.2, -0.5, 2)), (kou_logpdf, (0.1, 1, 0.2, 0.4, 1.5, 2))],
)
def test_densities_integrate_to_one(logpdf, params):
    total = quad(lambda x: np.exp(logpdf(np.array([x]), *params))[0], -60, 60, limit=300)[0]
    assert total == pytest.approx(1, abs=1e-4)


def test_tails_match_simulation():
    rng = np.random.default_rng(0)
    n = 1_000_000
    kou = rng.standard_normal(n)
    hit = rng.random(n) < 0.2
    kou += hit * np.where(rng.random(n) < 0.4, rng.exponential(1.5, n), -rng.exponential(2, n))
    assert kou_tail(4, 0, 1, 0.2, 0.4, 1.5, 2) == pytest.approx((kou < -4).mean(), rel=0.03)
    count = rng.poisson(0.2, n)
    merton = rng.standard_normal(n) - 0.5 * count + 2 * np.sqrt(count) * rng.standard_normal(n)
    got = merton_tail(np.array([4.0]), 0, 1, 0.2, -0.5, 2)[0]
    assert got == pytest.approx((merton < -4).mean(), rel=0.03)


def test_jump_fit_recovers_merton():
    rng = np.random.default_rng(0)
    count = rng.poisson(0.05, 100_000)
    x = rng.standard_normal(100_000) + 4 * np.sqrt(count) * rng.standard_normal(100_000)
    out = fit_jump_diffusions(x)
    _, s, lam, _, size = out["merton"]["params"]
    assert (s, lam, size) == pytest.approx((1, 0.05, 4), rel=0.1)
    assert out["merton"]["loglik"] > out["kou"]["loglik"] > out["normal"]["loglik"]


# --- crash probability ---


def flat_model(**kw):
    """Constant volatility of 0.1% a minute and nothing else, unless told otherwise."""
    zero = np.zeros(4)
    base = {
        "vol": Volatility(np.ones((2, 96)), zero, 1e-6),
        "hawkes": Hawkes(np.zeros(2) + 1e-12, np.zeros((2, 2, 1)), np.ones(1)),
        "core": 1.0, "threshold": 4.5, "calm": norm.ppf((np.arange(65536) + 0.5) / 65536),
        "down": np.array([-10.0]), "up": np.array([10.0]), "poisson": np.zeros(2), "sd": 1.0,
    }  # fmt: skip
    return CrashModel(**(base | kw))


def test_crash_probability_matches_the_closed_form():
    r = returns(3000, sd=1e-3)
    p = flat_model().probability(r, r.index[-1:], drop=0.005, horizon=10, paths=400_000)
    exact = 2 * norm.cdf(np.log(0.995) / (1e-3 * np.sqrt(10)))  # reflection principle
    assert p[0] == pytest.approx(exact, rel=0.02)


def test_jumps_raise_crash_probability():
    r = returns(3000, sd=1e-3)
    m = flat_model(poisson=np.array([0.01, 0.0]))
    p = m.probability(r, r.index[-1:], drop=0.009, kind="poisson", paths=100_000)
    assert p[0] == pytest.approx(1 - 0.99**10, rel=0.15)


def test_probability_is_reproducible():
    r = returns(20_000, jumps=0.002)
    m = fit_crash_model(r)
    when = r.index[-50:]
    np.testing.assert_array_equal(m.probability(r, when), m.probability(r, when))


# --- forecasting ---


def test_worst_ahead_covers_exactly_the_next_minutes():
    index = pd.date_range("2024-01-01", periods=6, freq="1min")
    c = pd.DataFrame({"close": 100.0, "low": [50, 99, 98, 97, 60, 99.0]}, index)
    got = worst_ahead(c, 2)
    np.testing.assert_allclose(got.iloc[:4], [-0.02, -0.03, -0.40, -0.40])
    assert got.iloc[4:].isna().all()


def test_book_features_are_causal():
    panel = fake_panel(8000)
    changed = panel.copy()
    changed.iloc[6000:] *= 3
    pd.testing.assert_frame_equal(
        book_features(panel).iloc[:6000], book_features(changed).iloc[:6000]
    )


def test_scores():
    y = np.array([0, 0, 0, 1])
    assert log_loss(y, np.full(4, 0.25)).mean() == pytest.approx(
        -0.75 * np.log(0.75) - 0.25 * np.log(0.25)
    )
    assert score(y, np.full(4, 0.25), 0.25)["skill"] == pytest.approx(0)
    assert score(y, np.array([0.1, 0.1, 0.1, 0.9]), 0.25)["skill"] > 0.5


def test_bootstrap_contains_the_estimate():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 9, 20_000)
    y = rng.random(20_000) < p
    lo, hi = bootstrap_skill(y, {"m": p}, 0.1, np.arange(20_000) // 200, reps=500)["m"]
    assert lo < score(y, p, 0.1)["skill"] < hi


def test_calibration_table():
    t = calibration(np.array([0, 1, 1]), np.array([0.005, 0.5, 0.5]))
    assert [row["minutes"] for row in t] == [1, 2] and t[1]["observed"] == 1


def test_episodes():
    hit = pd.Series(False, pd.date_range("2024-01-01", periods=300, freq="1min"))
    hit.iloc[[10, 11, 60, 200]] = True
    label = episodes(hit)
    assert label[[10, 11, 60, 200]].tolist() == [0, 0, 0, 1] and (label >= 0).sum() == 4


# --- stress ---


@pytest.fixture(scope="module")
def market():
    panel = fake_panel()
    return fit_market(panel, fit_volatility(np.log(panel.close).diff().fillna(0)))


def test_market_recovers_price_impact(market):
    assert market.kappa == pytest.approx(0.005, rel=0.02)


def test_forced_sale_grows_with_size_and_thin_books(market):
    drop = lambda size, depth: np.median(forced_sale(market, size, depth, paths=4000))  # noqa: E731
    assert drop(2, 1) < drop(1, 1) < drop(0, 1) <= 0
    assert drop(1, 0.6) < drop(1, 1)


def test_stress_refuses_to_extrapolate(market):
    with pytest.raises(ValueError, match="below anything seen"):
        forced_sale(market, 1, 1e-3)


def test_model_survives_saving(tmp_path):
    r = returns(20_000, jumps=0.002)
    m = fit_crash_model(r)
    m.save(tmp_path / "m.npz")
    when = r.index[-20:]
    a = m.probability(r, when, drop=0.005, paths=20_000)
    b = CrashModel.load(tmp_path / "m.npz").probability(r, when, drop=0.005, paths=20_000)
    np.testing.assert_allclose(a, b, atol=0.02)


def test_walk_book():
    bids = np.array([[100.0, 1], [99, 1]])
    assert walk_book(bids, 50) == pytest.approx(0)
    assert walk_book(bids, 199) == pytest.approx((1 - 199 / 2 / 100) * 1e4)
    assert np.isnan(walk_book(bids, 500))
