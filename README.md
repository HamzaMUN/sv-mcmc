# sv-mcmc

Metropolis-Hastings MCMC for Stochastic Volatility (Taylor + Leverage).

## Quickstart

```bash
uv sync
uv run python scripts/run_all.py
```

## Layout

- `src/sv_mcmc/` — data, models, samplers (numba), diagnostics, plots
- `scripts/run_all.py` — single command to rebuild figures + results
- `figures/` — generated plots (committed in single push)
- `results/summary.json` — posterior means, sds, ESS, accept rates (committed)
- `data/raw/` — cached closes/returns (committed in single push)
