# Hybrid ML-RL Stock Trading Agent

> A research framework in which a **supervised ML signal** feeds a **reinforcement-learning** agent (Stable-Baselines3 PPO/A2C/DQN) that decides how much to hold. It is leakage-tested, reproducible, config-driven, and **simulation / paper trading only**.

[![CI](https://github.com/NishkranthReddyCheedu/Hybrid-ML-RL-Stock-Trading-Agent-project/actions/workflows/ci.yml/badge.svg)](https://github.com/NishkranthReddyCheedu/Hybrid-ML-RL-Stock-Trading-Agent-project/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Mode](https://img.shields.io/badge/trading-simulation%20%2F%20paper%20only-orange)
![License](https://img.shields.io/badge/license-[PLACEHOLDER]-lightgrey)

> [!WARNING]
> **Educational and research project. Not financial advice.** The code cannot place real trades: live mode is refused by design. Backtest numbers are simulations on historical data and are **not** an expectation of future returns. Offering this to real customers is a regulated activity; see [docs/PRODUCTION_READINESS.md](docs/PRODUCTION_READINESS.md).

---

## Overview

Supervised models are good at turning market data into a *prediction*: "P(SPY is higher in 5 days) = 0.58". They do not decide *what to do* about it, given the current position, recent losses and trading costs. Reinforcement learning handles that sequential sizing decision.

**Hybrid design:**
1. A **signal model** (SMA rule, logistic regression, gradient boosting or XGBoost) is trained on causal technical features and outputs P(up).
2. That probability, together with the scaled features, the current exposure and the drawdown, forms the **RL observation**.
3. The **RL agent** chooses a target exposure (by default 0 %, 50 % or 100 %). Orders fill at the next day's open, with commission and slippage.
4. Everything is scored **out-of-sample** against buy-and-hold, cash, random and signal-only baselines.

## Architecture

```mermaid
flowchart TD
    CFG[/"configs/*.yaml"/] -.-> DL & FE & SM & ENV & AG
    DL["data · yfinance / CSV / synthetic<br/>cache + validation"] --> FE["features · causal indicators"]
    FE --> SP["chronological split<br/>train · val · test<br/>purge + embargo"]
    SP -->|train only| FIT["fit scaler + signal model"]
    FIT --> SM["signal P(up)<br/>out-of-fold on train"]
    SM --> ENV["Gymnasium TradingEnv<br/>next-open fills · costs · log-return reward"]
    ENV <--> AG["SB3 agent PPO/A2C/DQN<br/>EvalCallback on val"]
    AG --> BT["backtest vs baselines"]
    BT --> EV["metrics · report · equity.png"]
    EV --> APP["Streamlit dashboard (read-only)"]
    AG --> PT["paper-trade loop<br/>risk manager · kill switch · audit log"]
```

## Features

- **No look-ahead, no leakage, enforced by tests:**
  - features are perturbation-tested for causality;
  - labels whose horizon crosses a split boundary are purged, with an embargo gap;
  - the scaler and signal model are fitted on train only;
  - the RL training signal is out-of-fold.
- **Realistic execution:** decide at the close, fill at the next open, commission and slippage in basis points, no borrowing.
- **Pluggable models:** `SignalModel` interface (SMA, logistic, sklearn GBM, XGBoost). The agent can be PPO, A2C or DQN, and listing several selects the best by validation Sharpe.
- **Rewards:** log return (default) or differential Sharpe ratio, with optional turnover and drawdown penalties.
- **Metrics:** total return, CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, **probabilistic Sharpe ratio**, win rate, exposure, turnover, fees.
- **Reproducible:** one seed controls everything; each run stores the resolved config, package versions and git commit. Two runs give byte-identical results.
- **Paper trading with guardrails:**
  - mode gate (live mode is impossible) and paper-endpoint allowlist;
  - kill switch;
  - daily-loss and drawdown halts, order and position limits;
  - stale- and suspicious-data checks, completed bars only;
  - idempotent runs and a JSONL audit log.
- **Read-only dashboard** (Streamlit) with a Dockerfile, **CI** (ruff + pytest on 3.12/3.13 + Docker build), and a **devcontainer** for Codespaces.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python ≥ 3.12 |
| RL | Stable-Baselines3 2.x, Gymnasium 1.x, PyTorch (CPU) |
| ML | scikit-learn (logistic, HistGradientBoosting), XGBoost (optional extra) |
| Data | yfinance (cached CSV), pandas, NumPy |
| Config | YAML + Pydantic (validated, `extends:` and `--set` overrides) |
| Tracking | Per-run folders; MLflow optional (`tracking.mlflow: true`) |
| Quality | ruff, pytest, pre-commit, GitHub Actions |
| App | Streamlit, Docker |

## Project structure

```text
.
├── configs/                 # default.yaml (SPY), live.yaml (data to today), smoke.yaml (CI), prototype.yaml
├── src/hybrid_trader/
│   ├── config.py            # typed config + YAML loader
│   ├── pipeline.py          # data → features → splits → signal → envs (leakage rules)
│   ├── cli.py               # `hybrid-trader` entry point
│   ├── tracking.py          # run folders, optional MLflow
│   ├── data/                # loaders (yfinance/CSV/synthetic), validation
│   ├── features/            # causal indicators, labels, splits, scaler
│   ├── models/              # SignalModel interface + implementations
│   ├── envs/                # Gymnasium TradingEnv, portfolio + cost model
│   ├── agents/              # SB3 training, baseline policies
│   ├── backtest/            # policy runner
│   ├── evaluation/          # metrics, reports, charts
│   ├── trading/             # paper loop, risk manager, simulated broker, safety gate
│   └── utils/               # logging (secret redaction), seeding
├── tests/                   # 46 tests incl. no-look-ahead, env, guardrails, end-to-end
├── app/                     # Streamlit dashboard + exported results (app/data)
├── docs/                    # REVIEW.md, RESEARCH.md, PRODUCTION_READINESS.md
├── notebooks/01_original_prototype.ipynb
├── scripts/setup.sh         # create .venv and install everything
├── Dockerfile               # dashboard image
├── .devcontainer/           # Codespaces
└── .github/workflows/ci.yml
```

`data/` and `artifacts/` are created at runtime and are git-ignored.

## Getting started

> **New here?** Read the step-by-step [Beginner's Guide](docs/GUIDE.md) first.

### Prerequisites

- Python 3.12+ (in Codespaces the devcontainer sets everything up)
- About 1.5 GB of disk space for the virtual environment (CPU PyTorch)
- No API keys: market data comes from yfinance

### Setup (verified in GitHub Codespaces)

```bash
bash scripts/setup.sh          # creates .venv, installs CPU torch, the package and dev tools
source .venv/bin/activate
pytest -q                      # 46 tests, ~15 s
```

> `pyproject.toml` is also set up for **uv** (`uv sync --all-extras`), which CI uses. In this codespace uv's connections to PyPI timed out, so the pip-based script above is the verified local path.

### Environment variables

Copy `.env.example` to `.env`. The only setting is `HYBRID_TRADER_MODE` (`simulation` or `paper`; anything else is refused). Optional: `MLFLOW_TRACKING_URI`. No broker keys are used.

### Commands

```bash
hybrid-trader download                 # SPY 2010-2024 → data/raw/ (cached)
hybrid-trader train-ml                 # fit + score the signal model only (AUC, Brier, accuracy)
hybrid-trader run                      # train signal + PPO, then backtest on val and test (~2 min CPU)
hybrid-trader backtest --split test    # re-score the latest run (or --run artifacts/runs/<id>)
hybrid-trader export-app               # copy the latest test report to app/data/
streamlit run app/streamlit_app.py     # dashboard on http://localhost:8501

HYBRID_TRADER_MODE=paper hybrid-trader paper-trade   # one simulated paper step on the latest completed bar
touch artifacts/KILL_SWITCH                          # emergency stop for the paper loop

hybrid-trader run -c configs/live.yaml         # real data up to the latest trading day (test: 2025 → today)
python scripts/multi_industry_study.py         # 12 stocks x 3 seeds robustness study (~50 min)
hybrid-trader run -c configs/smoke.yaml        # offline, synthetic, seconds
hybrid-trader run -c configs/prototype.yaml    # the original notebook's setup, ported
```

Each run writes `artifacts/runs/<timestamp>_<name>/` containing:
- `config.yaml`, `environment.json`, `ml_metrics.json`, `run.json`;
- `fitted.joblib`, `agent.zip`;
- `backtest_val/` and `backtest_test/` (`metrics.csv`, `metrics.md`, `equity.csv`, `equity.png`).

## Configuration

Everything lives in `configs/default.yaml`. Change a value in a YAML file that `extends: default.yaml`, or override it on the command line:

```bash
hybrid-trader run --set data.ticker=QQQ --set signal.model=logistic --set agent.total_timesteps=200000
hybrid-trader run --set 'agent.algos=[ppo, a2c]'          # train both, keep the best on validation
hybrid-trader run --set env.reward=differential_sharpe --set env.cost_bps=10
```

| Section | Examples |
|---|---|
| `data` | `source` (yfinance/csv/synthetic), `ticker`, `start`, `end` |
| `split` | `train_end`, `val_end` (or fractions), `embargo_days`, `oof_folds` |
| `signal` | `model` (sma/logistic/gbm/xgboost), `horizon`, `params` |
| `env` | `initial_cash`, `cost_bps`, `slippage_bps`, `position_levels`, `reward`, penalties, `episode_length` |
| `agent` | `algos`, `total_timesteps`, `learning_rate`, `gamma`, `net_arch`, `eval_freq` |
| `risk` | paper-loop limits: position, order notional, orders/day, daily loss, drawdown halt, kill-switch path |

Unknown keys and invalid values are rejected at load time.

## Results

From `hybrid-trader run` with `configs/default.yaml` on 2026-12-04:
- **Instrument:** SPY daily, split- and dividend-adjusted.
- **Periods:** train 2010-10 → 2019-12, validation 2020-01 → 2021-12, **test 2022-01-10 → 2024-12-31**.
- **Trading:** costs 5 bps + slippage 2 bps per trade, $10,000 starting cash, long-only (0 / 50 / 100 %).
- **Agent:** GBM signal → PPO, 100k steps, seed 42.

| Test period | Total return | CAGR | Sharpe | Sortino | Max DD | PSR | Exposure | Fees |
|---|---|---|---|---|---|---|---|---|
| Hybrid GBM → PPO | 18.6 % | 5.9 % | 0.43 | 0.62 | 22.4 % | 0.77 | 83.8 % | $475 |
| **Buy and hold** | **31.5 %** | **9.7 %** | **0.62** | **0.88** | 23.4 % | 0.85 | 99.9 % | $5 |
| Signal only (GBM) | 9.5 % | 3.1 % | 0.27 | 0.39 | 30.6 % | 0.68 | 69.9 % | $515 |
| Random | −17.5 % | −6.3 % | −0.48 | −0.66 | 27.1 % | 0.20 | 50.8 % | $1,391 |
| Cash | 0.0 % | 0.0 % | – | – | 0.0 % | – | 0 % | $0 |

**How to read this honestly:**
- On the untouched test period the hybrid agent **underperformed buy-and-hold**. It did beat its own signal and a random policy.
- Out-of-sample, the signal models do not beat the base rate (AUC ≈ 0.45–0.60). The bottleneck is the information going in, not the RL.
- Validation results look better, but the checkpoint was selected on validation, so they are optimistic by construction.
- This is one instrument, one period and one seed. [docs/RESEARCH.md](docs/RESEARCH.md) lists the next steps: vol targeting, cross-asset features, meta-labeling, multi-seed runs and the deflated Sharpe ratio.

### Multi-industry check (real data to 2026-12-04)

Re-tested with `configs/live.yaml` (test period 2025-01 → 2026-12) on **SPY plus one large stock from each of the 11 GICS sectors, 3 seeds each (36 runs)**. Full report: [docs/MULTI_INDUSTRY_STUDY.md](docs/MULTI_INDUSTRY_STUDY.md).

| Agent vs | Better on (stocks) | Mean difference per stock [95 % CI] |
|---|---|---|
| Buy and hold, Sharpe | 2 / 12 | −0.16 [−0.31, −0.00] |
| Buy and hold, total return | 1 / 12 | −18.8 pp [−32.0, −6.1] |
| Same average exposure held fixed, max drawdown | 1 / 12 | 4.1 pp *worse* [2.2, 6.2] |
| Signal only, Sharpe | 4 / 12 | −0.14 [−0.40, +0.16] |
| Random, Sharpe | 11 / 12 | +0.28 [+0.15, +0.43] |

**Conclusion:** the pipeline works on live data, but the current GBM → PPO strategy shows **no edge**. The signal is close to a coin flip out-of-sample (mean test AUC 0.513), and the RL layer does not add value over it. Reproduce with `python scripts/multi_industry_study.py`.

## Deploy the dashboard (Streamlit Community Cloud)

The app only reads `app/data/` (exported results). It never trains, trades or uses keys.

1. `hybrid-trader run && hybrid-trader export-app`, then commit `app/data/`.
2. Push to GitHub and merge to `main`.
3. On [share.streamlit.io](https://share.streamlit.io): **Create app** → choose this repo → branch `main` → main file `app/streamlit_app.py` → **Deploy**. Dependencies come from `app/requirements.txt` (Streamlit + pandas only). [PLACEHOLDER: confirm the platform picks `app/requirements.txt` over the root `pyproject.toml`; if it doesn't, set it in the app's advanced settings.]

Alternative (any container host, or Hugging Face Spaces with the Docker SDK):

```bash
docker build -t hybrid-trader-app .
docker run --rm -p 8501:8501 hybrid-trader-app
```

## Roadmap

- [x] Package layout, typed config, CLI, run tracking
- [x] Leakage-safe features, splits and out-of-fold signals
- [x] Gymnasium env with correct reward, next-open execution and costs
- [x] Baselines, metrics (incl. PSR), reports, reproducibility
- [x] Paper-trading loop with guardrails; read-only dashboard; CI; devcontainer
- [ ] Vol-targeting baseline and action mapping
- [ ] Cross-asset features (VIX, rates, credit)
- [ ] Triple-barrier labels + meta-labeling model
- [ ] Multi-seed runs, deflated Sharpe, combinatorial purged CV
- [ ] Multi-asset (sector ETF) portfolio environment
- [ ] `uv.lock` committed for fully pinned installs

## Contributing

Run `pre-commit install` once. Before opening a PR, run `ruff check src tests app`, `ruff format src tests app` and `pytest`. New features need tests, and new features or inputs must be added to the no-look-ahead test.

## License

[PLACEHOLDER: choose a license, e.g. MIT or Apache-2.0.]

## Author

**NishkranthReddyCheedu** · [GitHub](https://github.com/NishkranthReddyCheedu)

## Disclaimer

For **education and research only**. Not financial advice and not a recommendation to buy or sell any security. Simulation and paper trading only; the software refuses live trading. Past or simulated performance does not guarantee future results.
