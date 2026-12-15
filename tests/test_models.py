"""Model density tests (synthetic data, no network)."""

import numpy as np

from sv_mcmc.models import (
    ar1_logpdf,
    leverage_joint_logpdf,
    leverage_loglik,
    leverage_log_posterior,
    log_prior,
    taylor_joint_logpdf,
    taylor_loglik,
    taylor_log_posterior,
)


def _synthetic(n=50, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.normal(0.0, 0.5, size=n)
    y = rng.normal(0.0, np.exp(0.5 * h))
    return y, h


def test_leverage_rho_zero_matches_taylor():
    y, h = _synthetic()
    mu, phi, sig = 0.1, 0.9, 0.2
    lev = leverage_loglik(y, h, mu, phi, sig, rho=0.0)
    tay = taylor_loglik(y, h)
    assert np.isfinite(lev) and np.isfinite(tay)
    assert lev == tay or np.isclose(lev, tay, atol=1e-10)
    lj = leverage_joint_logpdf(y, h, mu, phi, sig, rho=0.0)
    tj = taylor_joint_logpdf(y, h, mu, phi, sig)
    assert np.isclose(lj, tj, atol=1e-10)


def test_invalid_phi_sigma_gives_neginf():
    y, h = _synthetic()
    assert ar1_logpdf(h, 0.0, 1.5, 0.2) == float("-inf")
    assert ar1_logpdf(h, 0.0, 0.9, 0.0) == float("-inf")
    assert ar1_logpdf(h, 0.0, 0.9, -0.1) == float("-inf")
    assert taylor_log_posterior(y, h, 0.0, 2.0, 0.2) == float("-inf")
    assert taylor_log_posterior(y, h, 0.0, 0.9, -0.1) == float("-inf")
    assert leverage_loglik(y, h, 0.0, 0.9, 0.2, rho=1.5) == float("-inf")
    assert leverage_log_posterior(y, h, 0.0, 0.9, 0.2, rho=0.5) == float(
        "-inf"
    )


def test_prior_finite_at_plausible_values():
    lp = log_prior(0.0, 0.9, 0.15)
    assert np.isfinite(lp)
    lp_lev = log_prior(0.0, 0.9, 0.15, rho=-0.3)
    assert np.isfinite(lp_lev)
    assert log_prior(0.0, 1.5, 0.15) == float("-inf")
    assert log_prior(0.0, 0.9, -0.1) == float("-inf")
    assert log_prior(0.0, 0.9, 0.15, rho=0.5) == float("-inf")
