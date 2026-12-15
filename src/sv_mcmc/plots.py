import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sv_mcmc.diagnostics import acf  # noqa: E402

WIDTH = 5.9


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _keys(draws):
    return [k for k in ("mu", "phi", "sigma_eta", "rho") if k in draws]


def trace_plot(draws, path):
    """Trace lines for each scalar parameter."""
    keys = _keys(draws)
    if not keys:
        raise ValueError("draws must contain at least one known key")
    fig, axes = plt.subplots(len(keys), 1,
                             figsize=(WIDTH, 1.7 * len(keys)), sharex=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        ax.plot(np.asarray(draws[k], dtype=float).ravel(), lw=0.6)
        ax.set_ylabel(k)
    np.atleast_1d(axes)[-1].set_xlabel("kept iteration")
    return _save(fig, path)


def posterior_hist(draws, path, bins=40):
    """Marginal posterior histograms."""
    keys = _keys(draws)
    if not keys:
        raise ValueError("draws must contain at least one known key")
    if len(keys) <= 3:
        fig, axes = plt.subplots(1, len(keys), figsize=(WIDTH, 2.2))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.4))
    for ax, k in zip(np.atleast_1d(np.asarray(axes).ravel()), keys):
        ax.hist(np.asarray(draws[k], dtype=float).ravel(),
                bins=bins, edgecolor="white", linewidth=0.5)
        ax.set_xlabel(k)
        ax.set_ylabel("count")
    return _save(fig, path)


def acf_plot(draws, path, nlags=50):
    """ACF bars for lags 1..nlags."""
    keys = _keys(draws)
    if not keys:
        raise ValueError("draws must contain at least one known key")
    nrow = int(np.ceil(len(keys) / 2)) if len(keys) > 1 else 1
    ncol = 2 if len(keys) > 1 else 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 1.9 * nrow))
    for ax, k in zip(np.atleast_1d(np.asarray(axes).ravel()), keys):
        vals = acf(draws[k], nlags=nlags)[1:]
        ax.bar(np.arange(1, vals.size + 1), vals, width=1.0)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_title(k)
        ax.set_xlabel("lag")
        ax.set_ylabel("ACF")
    return _save(fig, path)


def vol_path(dates, h_mean, h_lo, h_hi, ret, path):
    """Returns on top, volatility mean + 90% band below."""
    h_mean = np.asarray(h_mean, dtype=float).ravel()
    h_lo = np.asarray(h_lo, dtype=float).ravel()
    h_hi = np.asarray(h_hi, dtype=float).ravel()
    ret = np.asarray(ret, dtype=float).ravel()
    if not (h_lo.size == h_mean.size == h_hi.size == ret.size):
        raise ValueError("h_mean/h_lo/h_hi/ret must share length")
    if len(dates) != h_mean.size:
        raise ValueError("dates must match h_mean length")
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.6), sharex=True)
    axes[0].plot(dates, ret, lw=0.5)
    axes[0].set_ylabel("return (%)")
    axes[1].plot(dates, np.exp(h_mean / 2.0), lw=0.8, label="mean")
    axes[1].fill_between(dates, np.exp(h_lo / 2.0), np.exp(h_hi / 2.0),
                         alpha=0.3, label="90% band")
    axes[1].set_ylabel("volatility")
    axes[1].legend(frameon=False)
    return _save(fig, path)


def vol_comparison_plot(dates, h_taylor, h_leverage, path,
                        h_lo_taylor=None, h_hi_taylor=None,
                        h_lo_leverage=None, h_hi_leverage=None):
    """Overlay Taylor vs leverage posterior-mean volatilities."""
    vt = np.exp(np.asarray(h_taylor, dtype=float).ravel() / 2.0)
    vl = np.exp(np.asarray(h_leverage, dtype=float).ravel() / 2.0)
    if vl.size != vt.size or len(dates) != vt.size:
        raise ValueError("inputs must share length")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    if h_lo_taylor is not None and h_hi_taylor is not None:
        ax.fill_between(dates, np.exp(np.asarray(h_lo_taylor) / 2.0),
                        np.exp(np.asarray(h_hi_taylor) / 2.0), alpha=0.2)
    if h_lo_leverage is not None and h_hi_leverage is not None:
        ax.fill_between(dates, np.exp(np.asarray(h_lo_leverage) / 2.0),
                        np.exp(np.asarray(h_hi_leverage) / 2.0), alpha=0.2)
    ax.plot(dates, vt, lw=0.8, label="Taylor")
    ax.plot(dates, vl, lw=0.8, label="leverage")
    ax.set_ylabel("volatility")
    ax.legend(frameon=False)
    return _save(fig, path)


def rho_posterior_hist(rho, path, bins=40):
    """Posterior histogram of the leverage correlation."""
    if isinstance(rho, dict):
        rho = rho["rho"]
    vals = np.asarray(rho, dtype=float).ravel()
    if vals.size == 0:
        raise ValueError("rho draws must be non-empty")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.2))
    ax.hist(vals, bins=bins, edgecolor="white", linewidth=0.5)
    ax.axvline(float(vals.mean()), color="black", lw=1.0, label="mean")
    ax.set_xlabel("rho")
    ax.set_ylabel("count")
    ax.legend(frameon=False)
    return _save(fig, path)
