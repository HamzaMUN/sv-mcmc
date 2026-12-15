"""Rebuild all figures and summary.json in one command."""

import argparse
import json
from pathlib import Path

import numpy as np

from sv_mcmc.data import load_returns
from sv_mcmc.diagnostics import ess, geweke, rhat
from sv_mcmc.plots import (acf_plot, posterior_hist, rho_posterior_hist,
                           trace_plot, vol_comparison_plot, vol_path)
from sv_mcmc.samplers import run_leverage_mh, run_taylor_mh

BASE = Path(__file__).resolve().parents[1]
FIG = BASE / "figures"
RES = BASE / "results"
RAW = BASE / "data" / "raw" / "spx.csv"

TAYLOR_PARAMS = ("mu", "phi", "sigma_eta")
LEVERAGE_PARAMS = ("mu", "phi", "sigma_eta", "rho")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Rebuild SV figures and results/summary.json.")
    parser.add_argument("--n-iter", type=int, default=6000)
    parser.add_argument("--burn", type=int, default=2000)
    parser.add_argument("--thin", type=int, default=2)
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--max-obs", type=int, default=1500)
    return parser.parse_args(argv)


def parse_seeds(spec):
    seeds = [int(s) for s in spec.split(",") if s.strip() != ""]
    if not seeds:
        raise ValueError("--seeds must list at least one seed")
    return seeds


def summarize_chain(out, params):
    names = [str(n) for n in out["param_names"]]
    rates = {n: float(r) for n, r in zip(names, out["accept_rate"])}
    summ = {}
    for key in params:
        draws = np.asarray(out[key], dtype=float)
        q05, q50, q95 = (float(v) for v in np.quantile(draws, [0.05, 0.5, 0.95]))
        summ[key] = {"mean": float(np.mean(draws)),
                     "sd": float(np.std(draws)),
                     "q05": q05, "median": q50, "q95": q95,
                     "ess": float(ess(draws)),
                     "geweke_z": float(geweke(draws)),
                     "accept_rate": rates.get(key, float("nan"))}
    summ["h_accept_rate"] = rates.get("h", float("nan"))
    return summ


def describe_returns(s):
    """Mean/sd/min/max + quartiles for a returns series."""
    arr = np.asarray(s.to_numpy(dtype=float), dtype=float)
    q25, q50, q75 = (float(v) for v in np.quantile(arr, [0.25, 0.5, 0.75]))
    return {"n": int(arr.size), "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
            "min": float(np.min(arr)), "q25": q25,
            "median": q50, "q75": q75, "max": float(np.max(arr))}


def run_model(runner, y, params, n_iter, burn, thin, seeds):
    chains = [runner(y, n_iter=n_iter, burn=burn, thin=thin, seed=s)
              for s in seeds]
    summ = summarize_chain(chains[0], params)
    if len(chains) >= 2:
        summ["rhat"] = {k: float(rhat([c[k] for c in chains])) for k in params}
    else:
        summ["rhat_note"] = "single chain: re-run with --seeds 0,1,2"
    summ["seeds"] = list(seeds)
    return chains[0], summ


def vol_bands(out):
    h = np.asarray(out["h"], dtype=float)
    return h.mean(axis=0), *np.quantile(h, [0.05, 0.95], axis=0)


def main(argv=None):
    args = parse_args(argv)
    seeds = parse_seeds(args.seeds)
    FIG.mkdir(exist_ok=True, parents=True)
    RES.mkdir(exist_ok=True, parents=True)

    rets = load_returns(RAW)
    y_full = rets.to_numpy(dtype=float)
    dates_full = rets.index
    if args.max_obs > 0 and y_full.size > args.max_obs:
        y = y_full[-args.max_obs:]
        dates = dates_full[-args.max_obs:]
    else:
        y, dates = y_full, dates_full
    print(f"n={len(y)} from {dates[0]} to {dates[-1]}")

    taylor_out, taylor_summ = run_model(
        run_taylor_mh, y, TAYLOR_PARAMS,
        args.n_iter, args.burn, args.thin, seeds)
    lev_out, lev_summ = run_model(
        run_leverage_mh, y, LEVERAGE_PARAMS,
        args.n_iter, args.burn, args.thin, seeds)

    trace_plot(taylor_out, str(FIG / "taylor_trace.png"))
    posterior_hist(taylor_out, str(FIG / "taylor_posteriors.png"))
    acf_plot(taylor_out, str(FIG / "taylor_acf.png"))
    h_mean, h_lo, h_hi = vol_bands(taylor_out)
    vol_path(dates, h_mean, h_lo, h_hi, y, str(FIG / "taylor_vol.png"))
    taylor_summ["vol_mean_last"] = float(np.exp(h_mean[-1] / 2.0))

    trace_plot(lev_out, str(FIG / "leverage_trace.png"))
    posterior_hist(lev_out, str(FIG / "leverage_posteriors.png"))
    acf_plot(lev_out, str(FIG / "leverage_acf.png"))
    h_mean_l, h_lo_l, h_hi_l = vol_bands(lev_out)
    vol_path(dates, h_mean_l, h_lo_l, h_hi_l, y,
             str(FIG / "leverage_vol.png"))
    rho_posterior_hist(lev_out, str(FIG / "leverage_rho.png"))
    vol_comparison_plot(dates, h_mean, h_mean_l,
                        str(FIG / "vol_comparison.png"),
                        h_lo_taylor=h_lo, h_hi_taylor=h_hi,
                        h_lo_leverage=h_lo_l, h_hi_leverage=h_hi_l)
    lev_summ["vol_mean_last"] = float(np.exp(h_mean_l[-1] / 2.0))

    summary = {"config": {"n_iter": args.n_iter, "burn": args.burn,
                          "thin": args.thin, "seeds": seeds,
                          "max_obs": args.max_obs},
               "data": {"csv": RAW.relative_to(BASE).as_posix(),
                        "n_total": int(y_full.size), "n_used": int(y.size),
                        "start": str(dates[0]), "end": str(dates[-1]),
                        "full_sample": describe_returns(rets),
                        "used_sample": describe_returns(
                            rets.iloc[-y.size:])},
               "taylor": taylor_summ, "leverage": lev_summ}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
