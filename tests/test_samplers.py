"""Sampler smoke tests on synthetic data (no network)."""

import numpy as np

from sv_mcmc.samplers import run_leverage_mh, run_taylor_mh

N = 60
N_ITER = 300
BURN = 100
THIN = 2
KEEPS = (N_ITER - BURN) // THIN


def _synthetic_returns(n=N, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=n)


def test_taylor_shapes_and_bounds():
    y = _synthetic_returns()
    out = run_taylor_mh(y, n_iter=N_ITER, burn=BURN, thin=THIN, seed=0)
    assert out["mu"].shape == (KEEPS,)
    assert out["phi"].shape == (KEEPS,)
    assert out["sigma_eta"].shape == (KEEPS,)
    assert out["h"].shape == (KEEPS, N)
    assert np.all(np.isfinite(out["mu"]))
    assert np.all((out["phi"] > -1.0) & (out["phi"] < 1.0))
    assert np.all(out["sigma_eta"] > 0.0)
    assert np.all(np.isfinite(out["h"]))
    assert np.all((out["accept_rate"] >= 0.0) & (out["accept_rate"] <= 1.0))


def test_taylor_reproducible_same_seed():
    y = _synthetic_returns()
    a = run_taylor_mh(y, n_iter=N_ITER, burn=BURN, thin=THIN, seed=123)
    b = run_taylor_mh(y, n_iter=N_ITER, burn=BURN, thin=THIN, seed=123)
    assert np.array_equal(a["mu"], b["mu"])
    assert np.array_equal(a["phi"], b["phi"])
    assert np.array_equal(a["sigma_eta"], b["sigma_eta"])
    assert np.array_equal(a["h"], b["h"])


def test_leverage_shapes_and_rho_bounds():
    y = _synthetic_returns()
    out = run_leverage_mh(y, n_iter=N_ITER, burn=BURN, thin=THIN, seed=0)
    assert out["mu"].shape == (KEEPS,)
    assert out["phi"].shape == (KEEPS,)
    assert out["sigma_eta"].shape == (KEEPS,)
    assert out["rho"].shape == (KEEPS,)
    assert out["h"].shape == (KEEPS, N)
    assert np.all((out["rho"] > -1.0) & (out["rho"] < 0.0))
    assert np.all((out["phi"] > -1.0) & (out["phi"] < 1.0))
    assert np.all(out["sigma_eta"] > 0.0)
    assert np.all(np.isfinite(out["h"]))
