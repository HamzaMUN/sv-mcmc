from sv_mcmc.diagnostics import ess, rhat


def test_ess_iid():
    import numpy as np

    x = np.random.default_rng(0).normal(size=2000)
    e = ess(x)
    assert e > 1000


def test_rhat_identical():
    import numpy as np

    c = [np.random.default_rng(i).normal(size=500) for i in range(3)]
    r = rhat(c)
    assert 0.9 < r < 1.2
