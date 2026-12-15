import numpy as np
from scipy.stats import beta, invgamma, norm

_MU_MEAN = 0.0
_MU_SD = 10.0
_PHI_A = 20.0
_PHI_B = 1.5
_SIG2_A = 2.5
_SIG2_SCALE = 0.025


def _check_y_h(y, h):
    """Validate returns and log-vols as finite 1-D arrays of equal length."""
    y1 = np.asarray(y, dtype=float)
    h1 = np.asarray(h, dtype=float)
    if y1.ndim != 1 or h1.ndim != 1:
        raise ValueError("y and h must be 1-D arrays.")
    if y1.size == 0 or h1.size == 0:
        raise ValueError("y and h must be non-empty.")
    if y1.shape != h1.shape:
        raise ValueError("y and h must have the same length.")
    if not (np.all(np.isfinite(y1)) and np.all(np.isfinite(h1))):
        raise ValueError("y and h must contain only finite values.")
    return y1, h1


def taylor_loglik(y, h):
    """Observation log-density: y_t ~ N(0, exp(h_t))."""
    y1, h1 = _check_y_h(y, h)
    return float(np.sum(norm.logpdf(y1, loc=0.0, scale=np.exp(0.5 * h1))))


def ar1_logpdf(h, mu, phi, sigma_eta):
    """Stationary AR(1) log-density for h, -inf outside support."""
    h1 = np.asarray(h, dtype=float)
    if h1.ndim != 1 or h1.size == 0:
        raise ValueError("h must be a non-empty 1-D array.")
    if not np.all(np.isfinite(h1)):
        raise ValueError("h must contain only finite values.")
    if not (np.isfinite(mu) and np.isfinite(phi) and np.isfinite(sigma_eta)):
        return float("-inf")
    if not (-1.0 < phi < 1.0) or not sigma_eta > 0.0:
        return float("-inf")
    stat_var = sigma_eta**2 / (1.0 - phi**2)
    ll = norm.logpdf(h1[0], loc=mu, scale=np.sqrt(stat_var))
    if h1.size > 1:
        ll = ll + np.sum(norm.logpdf(
            h1[1:], loc=mu + phi * (h1[:-1] - mu), scale=sigma_eta))
    return float(ll)


def log_prior(mu, phi, sigma_eta, rho=None):
    """Log prior: mu N(0,100), (phi+1)/2 Beta, sig2 IG, rho U(-1,0)."""
    if not (np.isfinite(mu) and np.isfinite(phi) and np.isfinite(sigma_eta)):
        return float("-inf")
    if not sigma_eta > 0.0 or not (-1.0 < phi < 1.0):
        return float("-inf")
    lp = float(norm.logpdf(mu, loc=_MU_MEAN, scale=_MU_SD))
    psi = (phi + 1.0) / 2.0
    lp += float(beta.logpdf(psi, a=_PHI_A, b=_PHI_B) + np.log(0.5))
    sig2 = sigma_eta**2
    lp += float(invgamma.logpdf(sig2, a=_SIG2_A, scale=_SIG2_SCALE)
                + np.log(2.0 * sigma_eta))
    if rho is not None:
        if not np.isfinite(rho) or not (-1.0 < rho < 0.0):
            return float("-inf")
    return float(lp)


def leverage_loglik(y, h, mu, phi, sigma_eta, rho):
    """Observation log-density with forward leverage, Omori et al. 2007."""
    y1, h1 = _check_y_h(y, h)
    if not (np.isfinite(mu) and np.isfinite(phi)
            and np.isfinite(sigma_eta) and np.isfinite(rho)):
        return float("-inf")
    if not sigma_eta > 0.0 or not (-1.0 < rho < 1.0):
        return float("-inf")
    n = y1.size
    if n == 1:
        return float(norm.logpdf(y1[0], loc=0.0, scale=np.exp(0.5 * h1[0])))
    cond_mean_h = mu + phi * (h1[:-1] - mu)
    eta_next = h1[1:] - cond_mean_h
    scale = np.exp(0.5 * h1[:-1])
    cond_mean_y = rho * scale * eta_next / sigma_eta
    cond_sd_y = scale * np.sqrt(1.0 - rho**2)
    ll = np.sum(norm.logpdf(y1[:-1], loc=cond_mean_y, scale=cond_sd_y))
    ll += norm.logpdf(y1[-1], loc=0.0, scale=np.exp(0.5 * h1[-1]))
    return float(ll)


def taylor_joint_logpdf(y, h, mu, phi, sigma_eta):
    """Joint log-density log p(y, h | theta) for Taylor SV."""
    return taylor_loglik(y, h) + ar1_logpdf(h, mu, phi, sigma_eta)


def leverage_joint_logpdf(y, h, mu, phi, sigma_eta, rho):
    """Joint log-density log p(y, h | theta) for leverage SV."""
    return (ar1_logpdf(h, mu, phi, sigma_eta)
            + leverage_loglik(y, h, mu, phi, sigma_eta, rho))


def taylor_log_posterior(y, h, mu, phi, sigma_eta):
    """Unnormalized log posterior for Taylor SV."""
    return taylor_joint_logpdf(y, h, mu, phi, sigma_eta) + log_prior(
        mu, phi, sigma_eta)


def leverage_log_posterior(y, h, mu, phi, sigma_eta, rho):
    """Unnormalized log posterior for leverage SV."""
    return leverage_joint_logpdf(y, h, mu, phi, sigma_eta, rho) + log_prior(
        mu, phi, sigma_eta, rho)
