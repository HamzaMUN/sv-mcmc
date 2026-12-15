import numpy as np


def acf(x, nlags=50):
    """Sample autocorrelations, lag 0..nlags."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 2:
        raise ValueError("acf needs at least 2 observations")
    if nlags < 0:
        raise ValueError("nlags must be non-negative")
    nlags = min(nlags, n - 1)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom == 0.0:
        out = np.zeros(nlags + 1)
        out[0] = 1.0
        return out
    return np.array([1.0] + [float(np.dot(xc[:n - k], xc[k:]) / denom)
                             for k in range(1, nlags + 1)])


def ess(x, max_lag=200):
    """Effective sample size via initial positive sequence."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 2:
        return float(n)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom == 0.0:
        return float(n)
    total = 0.0
    for k in range(1, min(max_lag, n - 1) + 1):
        rho = float(np.dot(xc[:n - k], xc[k:]) / denom)
        if rho <= 0.0:
            break
        total += rho
    return float(n / max(1.0, 1.0 + 2.0 * total))


def rhat(chains):
    """Gelman-Rubin R-hat across >= 2 chains."""
    arr = [np.asarray(c, dtype=float).ravel() for c in chains]
    if len(arr) < 2:
        raise ValueError("rhat needs at least 2 chains")
    n = min(c.size for c in arr)
    if n < 2:
        raise ValueError("chains must each have >= 2 draws")
    mat = np.array([c[-n:] for c in arr])
    between = n * mat.mean(axis=1).var(ddof=1)
    within = mat.var(axis=1, ddof=1).mean()
    if within <= 0.0:
        return float("nan")
    var_hat = (n - 1.0) / n * within + between / n
    return float(np.sqrt(var_hat / within))


def _spectral_var(x, max_lag=200):
    """Autocorrelation-adjusted variance."""
    x = np.asarray(x, dtype=float).ravel()
    if x.size < 2:
        return 0.0
    v = float(x.var())
    if v == 0.0:
        return 0.0
    total = 0.0
    for r in acf(x, nlags=min(max_lag, x.size - 1))[1:]:
        if r <= 0.0:
            break
        total += r
    return float(v * max(1.0, 1.0 + 2.0 * total))


def geweke(x, first=0.1, last=0.5, max_lag=200):
    """Geweke z-score comparing early vs late chain means."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if not (0.0 < first < 1.0 and 0.0 < last < 1.0):
        raise ValueError("first/last must be fractions in (0, 1)")
    if first + last >= 1.0:
        raise ValueError("first + last must be < 1")
    seg_a = x[:max(1, int(n * first))]
    seg_b = x[n - max(1, int(n * last)):]
    se2 = _spectral_var(seg_a, max_lag) / seg_a.size
    se2 += _spectral_var(seg_b, max_lag) / seg_b.size
    if se2 <= 0.0:
        return 0.0
    return float((seg_a.mean() - seg_b.mean()) / np.sqrt(se2))


def suggest_burnin(x, max_frac=0.5, n_grid=20, thresh=2.0):
    """First burn-in cutoff on a grid with |Geweke| <= thresh."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 10:
        return 0
    if not 0.0 < max_frac < 1.0:
        raise ValueError("max_frac must be in (0, 1)")
    for b in np.linspace(0, int(max_frac * n), n_grid + 1).astype(int):
        seg = x[int(b):]
        if seg.size < 10:
            break
        if abs(geweke(seg)) <= thresh:
            return int(b)
    return int(max_frac * n)
