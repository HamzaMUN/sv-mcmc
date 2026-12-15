import numpy as np
from numba import njit

from sv_mcmc.models import log_prior

PARAM_NAMES_TAYLOR = ["mu", "phi", "sigma_eta", "h"]
PARAM_NAMES_LEVERAGE = ["mu", "phi", "sigma_eta", "rho", "h"]

_LOG_2PI = float(np.log(2.0 * np.pi))


@njit
def _ar1_h_logpdf_numba(h, mu, phi, sig2):
    n = h.shape[0]
    stat_var = sig2 / max(1e-8, 1.0 - phi * phi)
    ll = -0.5 * (np.log(2 * np.pi * stat_var) + (h[0] - mu) ** 2 / stat_var)
    for t in range(1, n):
        m = mu + phi * (h[t - 1] - mu)
        ll += -0.5 * (np.log(2 * np.pi * sig2) + (h[t] - m) ** 2 / sig2)
    return ll


@njit
def _obs_loglik_numba(y, h):
    ll = 0.0
    for t in range(y.shape[0]):
        s2 = np.exp(h[t])
        ll += -0.5 * (np.log(2 * np.pi * s2) + y[t] * y[t] / s2)
    return ll


@njit
def _leverage_obs_loglik_numba(y, h, mu, phi, sig, rho):
    n = y.shape[0]
    r2 = max(1e-12, 1.0 - rho * rho)
    ll = 0.0
    for t in range(n - 1):
        eta = h[t + 1] - (mu + phi * (h[t] - mu))
        cond_mean = rho * np.exp(0.5 * h[t]) * eta / sig
        cond_var = max(np.exp(h[t]) * r2, 1e-12)
        d = y[t] - cond_mean
        ll += -0.5 * (np.log(2 * np.pi * cond_var) + d * d / cond_var)
    ll += -0.5 * (_LOG_2PI + h[n - 1]
                  + y[n - 1] * y[n - 1] * np.exp(-h[n - 1]))
    return ll


@njit
def _taylor_site_logdens_numba(yt, ht, h_prev, h_next,
                               is_first, is_last, mu, phi, sig2):
    ll = -0.5 * (ht + yt * yt * np.exp(-ht))
    if is_first:
        stat_var = sig2 / max(1e-8, 1.0 - phi * phi)
        ll += -0.5 * (np.log(stat_var) + (ht - mu) ** 2 / stat_var)
    else:
        m_prev = mu + phi * (h_prev - mu)
        ll += -0.5 * (np.log(sig2) + (ht - m_prev) ** 2 / sig2)
    if not is_last:
        m_next = mu + phi * (ht - mu)
        ll += -0.5 * (np.log(sig2) + (h_next - m_next) ** 2 / sig2)
    return ll


@njit
def _leverage_site_logdens_numba(yt, y_prev, ht, h_prev, h_next,
                                 is_first, is_last, mu, phi, sig, rho):
    sig2 = sig * sig
    r2 = max(1e-12, 1.0 - rho * rho)
    ll = 0.0
    if is_first:
        stat_var = sig2 / max(1e-8, 1.0 - phi * phi)
        ll += -0.5 * (np.log(stat_var) + (ht - mu) ** 2 / stat_var)
    else:
        m_prev = mu + phi * (h_prev - mu)
        ll += -0.5 * (np.log(sig2) + (ht - m_prev) ** 2 / sig2)
        eta_prev = ht - m_prev
        cm_prev = rho * np.exp(0.5 * h_prev) * eta_prev / sig
        cv_prev = max(np.exp(h_prev) * r2, 1e-12)
        dp = y_prev - cm_prev
        ll += -0.5 * (np.log(cv_prev) + dp * dp / cv_prev)
    if not is_last:
        m_next = mu + phi * (ht - mu)
        ll += -0.5 * (np.log(sig2) + (h_next - m_next) ** 2 / sig2)
        eta = h_next - m_next
        cm = rho * np.exp(0.5 * ht) * eta / sig
        cv = max(np.exp(ht) * r2, 1e-12)
        d = yt - cm
        ll += -0.5 * (np.log(cv) + d * d / cv)
    else:
        ll += -0.5 * (ht + yt * yt * np.exp(-ht))
    return ll


def _check_args(n, n_iter, burn, thin):
    if not isinstance(n_iter, int) or n_iter < 1:
        raise ValueError("n_iter must be a positive int")
    if not isinstance(burn, int) or not 0 <= burn < n_iter:
        raise ValueError("burn must satisfy 0 <= burn < n_iter")
    if not isinstance(thin, int) or thin < 1:
        raise ValueError("thin must be a positive int")
    keeps = (n_iter - burn) // thin
    if keeps < 1:
        raise ValueError("no draws kept: increase n_iter or reduce burn/thin")
    if n < 1:
        raise ValueError("y must contain at least one observation")
    return keeps


def _check_prop_sd(prop_sd, expected):
    if len(prop_sd) != expected:
        raise ValueError(f"prop_sd needs {expected} entries")
    if any(not np.isfinite(s) or s <= 0 for s in prop_sd):
        raise ValueError("all prop_sd entries must be finite and > 0")


def _as_returns(y):
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 1:
        raise ValueError("y must be a 1-D array of returns")
    if arr.size < 1 or not np.all(np.isfinite(arr)):
        raise ValueError("y must be non-empty and finite")
    return arr


def _log_post_taylor(y, h, mu, phi, sig):
    if not (-1.0 < phi < 1.0 and sig > 0.0):
        return -np.inf
    lp = float(log_prior(mu, phi, sig))
    if not np.isfinite(lp):
        return -np.inf
    return (lp + _obs_loglik_numba(y, h)
            + _ar1_h_logpdf_numba(h, mu, phi, sig * sig))


def _log_post_leverage(y, h, mu, phi, sig, rho):
    if not (-1.0 < phi < 1.0 and sig > 0.0 and -1.0 < rho < 0.0):
        return -np.inf
    lp = float(log_prior(mu, phi, sig, rho))
    if not np.isfinite(lp):
        return -np.inf
    return (lp + _leverage_obs_loglik_numba(y, h, mu, phi, sig, rho)
            + _ar1_h_logpdf_numba(h, mu, phi, sig * sig))


def run_taylor_mh(y, n_iter=20000, burn=5000, thin=5, seed=0,
                  prop_sd=(0.05, 0.02, 0.02, 0.10), init=None):
    """Random-walk MH for Taylor SV plus single-site updates for h."""
    y = _as_returns(y)
    n = int(y.shape[0])
    keeps = _check_args(n, n_iter, burn, thin)
    _check_prop_sd(tuple(prop_sd), 4)
    smu, sphi, ssig, sh = (float(s) for s in prop_sd)

    mu, phi, sig = 0.0, 0.95, 0.15
    h = np.full(n, float(np.log(np.var(y) + 1e-8)))
    if init:
        mu = float(init.get("mu", mu))
        phi = float(init.get("phi", phi))
        sig = float(init.get("sigma_eta", sig))
        h = np.asarray(init.get("h", h), dtype=float).reshape(n)

    rng = np.random.default_rng(seed)
    out = {"mu": np.zeros(keeps), "phi": np.zeros(keeps),
           "sigma_eta": np.zeros(keeps), "h": np.zeros((keeps, n))}
    accept = np.zeros(4)
    trials = np.zeros(4)

    cur = _log_post_taylor(y, h, mu, phi, sig)
    sig2 = sig * sig
    k = 0
    for it in range(n_iter):
        prop = mu + rng.normal(0.0, smu)
        cand = _log_post_taylor(y, h, prop, phi, sig)
        trials[0] += 1
        if np.log(rng.random()) < cand - cur:
            mu, cur = prop, cand
            accept[0] += 1

        prop = phi + rng.normal(0.0, sphi)
        cand = _log_post_taylor(y, h, mu, prop, sig)
        trials[1] += 1
        if np.log(rng.random()) < cand - cur:
            phi, cur = prop, cand
            accept[1] += 1

        prop_sig = sig * np.exp(rng.normal(0.0, ssig))
        cand = _log_post_taylor(y, h, mu, phi, prop_sig)
        trials[2] += 1
        if np.log(rng.random()) < cand - cur + np.log(prop_sig) - np.log(sig):
            sig, sig2, cur = prop_sig, prop_sig * prop_sig, cand
            accept[2] += 1

        for t in range(n):
            is_first = t == 0
            is_last = t == (n - 1)
            h_prev = h[t - 1] if t > 0 else 0.0
            h_next = h[t + 1] if t < n - 1 else 0.0
            cur_d = _taylor_site_logdens_numba(
                y[t], h[t], h_prev, h_next, is_first, is_last, mu, phi, sig2)
            prop_h = h[t] + rng.normal(0.0, sh)
            cand_d = _taylor_site_logdens_numba(
                y[t], prop_h, h_prev, h_next, is_first, is_last, mu, phi, sig2)
            trials[3] += 1
            if np.log(rng.random()) < cand_d - cur_d:
                h[t] = prop_h
                accept[3] += 1

        cur = _log_post_taylor(y, h, mu, phi, sig)

        if it >= burn and (it - burn) % thin == 0:
            out["mu"][k] = mu
            out["phi"][k] = phi
            out["sigma_eta"][k] = sig
            out["h"][k] = h
            k += 1

    out["accept"] = accept
    out["trials"] = trials
    out["accept_rate"] = accept / np.maximum(trials, 1.0)
    out["param_names"] = np.array(PARAM_NAMES_TAYLOR)
    return out


def run_leverage_mh(y, n_iter=20000, burn=5000, thin=5, seed=0,
                    prop_sd=(0.05, 0.02, 0.02, 0.05, 0.10), init=None):
    """Random-walk MH for leverage SV plus single-site updates for h."""
    y = _as_returns(y)
    n = int(y.shape[0])
    keeps = _check_args(n, n_iter, burn, thin)
    _check_prop_sd(tuple(prop_sd), 5)
    smu, sphi, ssig, srho, sh = (float(s) for s in prop_sd)

    mu, phi, sig, rho = 0.0, 0.95, 0.15, -0.3
    h = np.full(n, float(np.log(np.var(y) + 1e-8)))
    if init:
        mu = float(init.get("mu", mu))
        phi = float(init.get("phi", phi))
        sig = float(init.get("sigma_eta", sig))
        rho = float(init.get("rho", rho))
        h = np.asarray(init.get("h", h), dtype=float).reshape(n)

    rng = np.random.default_rng(seed)
    out = {"mu": np.zeros(keeps), "phi": np.zeros(keeps),
           "sigma_eta": np.zeros(keeps), "rho": np.zeros(keeps),
           "h": np.zeros((keeps, n))}
    accept = np.zeros(5)
    trials = np.zeros(5)

    cur = _log_post_leverage(y, h, mu, phi, sig, rho)
    k = 0
    for it in range(n_iter):
        prop = mu + rng.normal(0.0, smu)
        cand = _log_post_leverage(y, h, prop, phi, sig, rho)
        trials[0] += 1
        if np.log(rng.random()) < cand - cur:
            mu, cur = prop, cand
            accept[0] += 1

        prop = phi + rng.normal(0.0, sphi)
        cand = _log_post_leverage(y, h, mu, prop, sig, rho)
        trials[1] += 1
        if np.log(rng.random()) < cand - cur:
            phi, cur = prop, cand
            accept[1] += 1

        prop_sig = sig * np.exp(rng.normal(0.0, ssig))
        cand = _log_post_leverage(y, h, mu, phi, prop_sig, rho)
        trials[2] += 1
        if np.log(rng.random()) < cand - cur + np.log(prop_sig) - np.log(sig):
            sig, cur = prop_sig, cand
            accept[2] += 1

        prop_rho = rho + rng.normal(0.0, srho)
        cand = _log_post_leverage(y, h, mu, phi, sig, prop_rho)
        trials[3] += 1
        if np.log(rng.random()) < cand - cur:
            rho, cur = prop_rho, cand
            accept[3] += 1

        for t in range(n):
            is_first = t == 0
            is_last = t == (n - 1)
            h_prev = h[t - 1] if t > 0 else 0.0
            h_next = h[t + 1] if t < n - 1 else 0.0
            y_prev = y[t - 1] if t > 0 else 0.0
            cur_d = _leverage_site_logdens_numba(
                y[t], y_prev, h[t], h_prev, h_next,
                is_first, is_last, mu, phi, sig, rho)
            prop_h = h[t] + rng.normal(0.0, sh)
            cand_d = _leverage_site_logdens_numba(
                y[t], y_prev, prop_h, h_prev, h_next,
                is_first, is_last, mu, phi, sig, rho)
            trials[4] += 1
            if np.log(rng.random()) < cand_d - cur_d:
                h[t] = prop_h
                accept[4] += 1

        cur = _log_post_leverage(y, h, mu, phi, sig, rho)

        if it >= burn and (it - burn) % thin == 0:
            out["mu"][k] = mu
            out["phi"][k] = phi
            out["sigma_eta"][k] = sig
            out["rho"][k] = rho
            out["h"][k] = h
            k += 1

    out["accept"] = accept
    out["trials"] = trials
    out["accept_rate"] = accept / np.maximum(trials, 1.0)
    out["param_names"] = np.array(PARAM_NAMES_LEVERAGE)
    return out
