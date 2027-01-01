import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import chi2

from flashrisk.hawkes import Hawkes, _loglik, activity_time, fit, ks_statistic, poisson_loglik

TRUE = Hawkes(
    np.array([0.3, 0.2]),
    np.array([[[0.3, 0.1], [0.1, 0.05]], [[0.05, 0.1], [0.4, 0.1]]]),
    np.array([5.0, 0.2]),
)


def brute_intensity(h, t, d, now):
    """The definition, written out with no shortcuts."""
    lam = h.mu.copy()
    for ti, di in zip(t, d, strict=True):
        if ti < now:
            lam += (h.alpha[:, di, :] * h.beta * np.exp(-h.beta * (now - ti))).sum(axis=1)
    return lam


def test_loglik_matches_definition():
    t, d = np.array([0.5, 1.0, 1.1, 3.0]), np.array([0, 1, 0, 1])
    points = [0.0, *t, 4.0]
    integral = sum(
        quad(lambda s: brute_intensity(TRUE, t, d, s).sum(), a, b)[0]
        for a, b in zip(points[:-1], points[1:], strict=True)
    )
    logs = sum(np.log(brute_intensity(TRUE, t, d, x)[k]) for x, k in zip(t, d, strict=True))
    assert TRUE.loglik(t, d, 4.0) == pytest.approx(logs - integral, rel=1e-7)


def test_gradient_matches_finite_differences():
    t, d = TRUE.simulate(200, seed=3)
    args = [TRUE.mu, TRUE.alpha, TRUE.beta]
    grads = _loglik(t, d, 200.0, *args)[1:]
    for which, grad in enumerate(grads):
        for idx in np.ndindex(grad.shape):
            step = 1e-6
            values = []
            for sign in (1, -1):
                moved = [a.copy() for a in args]
                moved[which][idx] += sign * step
                values.append(_loglik(t, d, 200.0, *moved)[0])
            assert grad[idx] == pytest.approx(
                (values[0] - values[1]) / (2 * step), rel=1e-4, abs=1e-3
            )


def test_fit_recovers_parameters():
    t, d = TRUE.simulate(40_000, seed=1)
    h = fit(t, d, 40_000, start_beta=(20.0, 0.05))
    assert h.branching == pytest.approx(TRUE.branching, abs=0.05)
    np.testing.assert_allclose(h.mu, TRUE.mu, atol=0.03)
    np.testing.assert_allclose(h.alpha.sum(axis=2), TRUE.alpha.sum(axis=2), atol=0.05)
    assert ks_statistic(h, t, d) < 0.01


def test_simulated_rate_matches_theory():
    t, d = TRUE.simulate(40_000, seed=2)
    np.testing.assert_allclose(np.bincount(d) / 40_000, TRUE.mean_intensity, rtol=0.04)


def test_no_memory_gives_no_branching():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 10_000, 10_000))
    h = fit(t, None, 10_000)
    gain = h.loglik(t, None, 10_000) - poisson_loglik(t, None, 10_000)
    assert 0 <= gain < chi2.ppf(0.999, 2) / 2  # two extra parameters, no real improvement
    assert h.branching < 0.15


def test_probability_of_next_event_matches_simulation():
    h = Hawkes(np.array([0.1]), np.array([[[0.5]]]), np.array([1.0]))
    state = np.array([[2.0]])
    horizon, hits, n = 3.0, 0, 40_000
    rng = np.random.default_rng(0)
    # thinning by hand, starting from an excited state
    for _ in range(n):
        now = 0.0
        while True:
            bound = 0.1 + 0.5 * 2.0 * np.exp(-now)
            now += rng.exponential(1 / bound)
            if now > horizon:
                break
            if rng.random() * bound < 0.1 + 0.5 * 2.0 * np.exp(-now):
                hits += 1
                break
    assert h.prob_event(state, horizon) == pytest.approx(hits / n, abs=0.01)


def test_states_include_only_the_past():
    h = Hawkes(np.array([0.1]), np.array([[[0.5]]]), np.array([1.0]))
    s = h.states([0.0, 1.0, 2.0], [1.0], [0])[:, 0, 0]
    np.testing.assert_allclose(s, [0, 1, np.exp(-1)])


def test_unstable_process_has_no_long_run_rate():
    with pytest.raises(ValueError, match="no long-run rate"):
        _ = Hawkes(np.array([1.0]), np.array([[[1.1]]]), np.array([1.0])).mean_intensity


def test_rejects_unsorted_times():
    with pytest.raises(ValueError, match="sorted"):
        fit([2.0, 1.0], [0, 0])


def test_activity_time_removes_a_changing_pace_but_keeps_reactions():
    rng = np.random.default_rng(0)
    busy = np.sort(np.r_[rng.uniform(0, 500, 1000), rng.uniform(500, 600, 9000)])
    assert fit(busy, None, 600, start_beta=(1.0,), beta_bounds=(0.05, 5000)).branching > 0.5
    flat = activity_time(busy, 600, 10.0)
    assert np.all(np.diff(flat) >= 0) and flat[-1] <= 600
    assert fit(flat, None, 600, start_beta=(1.0,), beta_bounds=(0.05, 5000)).branching < 0.15
    h = Hawkes(np.array([5.0]), np.array([[[0.5]]]), np.array([20.0]))
    t, _ = h.simulate(600, seed=0)
    assert fit(activity_time(t, 600, 10.0), None, 600, (20.0,)).branching == pytest.approx(
        0.5, abs=0.1
    )
