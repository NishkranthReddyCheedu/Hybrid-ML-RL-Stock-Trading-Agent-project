# Code Review: Hybrid ML-RL Stock Trading Agent

Reviewed 2026-12-04 at commit `34f6895` (`main`). Line numbers refer to the code cell of `Hybrid_ML_RL_TradingNotebook.ipynb` (cell 2, which holds all the code).

---

## 1. Summary

The repo is a single-cell Colab notebook of about 60 lines plus a one-line `Info` file. It runs today on Python 3.14 (about 17 s), but there is **no ML model**: the "ML signal" is a hand-written SMA 50/200 crossover. It uses **synthetic random-walk data** (`yfinance` is installed but never used), and there is **no evaluation of any kind**. The RL environment's reward is mis-specified: it re-adds cumulative P&L every step, so a run that loses $858 scores −216,284. The observation also omits price. The run is unseeded, so the training log flips sign between runs (−1.14e5 in the saved output, +2.19e5 in my rerun). There are no secrets, which is good. Nearly everything else needs to be built rather than refactored.

| Dimension | Score /10 | Why |
|---|---|---|
| Structure | 2 | One notebook cell holds data, signal, env, training. No package, config, tests or deps file. |
| ML/RL correctness | 2 | No ML model; broken reward; partial observation; no split; no evaluation or baselines. |
| Code quality | 3 | Short and readable, with one docstring. No types, hard-coded values, `print`, old `gym` API. |
| Reproducibility | 1 | No seeds, unpinned deps, synthetic data regenerated each run, model not saved. |
| Security | 8 | No keys anywhere in history. Missing `.gitignore`. |
| Deployment readiness | 1 | Nothing to deploy yet: no artefacts, no app, no container. |

## 2. Current pipeline map and detected stack

```
np.random.randn(500).cumsum()+100      (L54-56)  synthetic "Close", calendar days from 2020-01-01
        │
generate_signals(df)                   (L10-15)  SMA50, SMA200 → Signal ∈ {1 buy, 2 sell, 0 hold}; dropna → 301 rows
        │                                          ← this is the "ML" component: a fixed rule, nothing is fit
StockTradingEnv(gym.Env)               (L18-51)  obs=[cash, shares, Signal]; actions 0/1/2; all-in / all-out
        │                                          reward = equity − 10,000 (every step); done at len−1
PPO("MlpPolicy").learn(10_000)         (L61-62)  SB3 auto-wraps old-gym env via shimmy
        │
print(...)                             (L64)     nothing saved, evaluated or plotted
```

**ML → RL integration:** the signal is passed as one float in the observation. The integration is not documented, and the signal is categorical (1/2) but encoded as an ordinal float.

**Stack (unpinned; resolved versions on 2026-12-04):** stable-baselines3 2.9.2, gym 0.26.2, shimmy 2.1.0, torch 2.15.0, numpy 2.5.5, pandas 3.1.2, yfinance 1.8.0 (unused). The saved outputs show Colab with Python 3.12.

**What I ran, in a throwaway venv outside the repo:**

| Check | Result |
|---|---|
| `pip install stable-baselines3 yfinance gym "shimmy>=0.2.1"` (+ CPU torch) | OK |
| Notebook via `jupyter nbconvert --execute` | **Runs** (about 17 s, 2 vCPU) |
| Warnings | `Gym has been unmaintained since 2022 and does not support NumPy 2.0…`; SB3 `UserWarning: You provided an OpenAI Gym environment` |
| `stable_baselines3.common.env_checker.check_env(env)` | **Fails**: `Your environment must inherit from the gymnasium.Env class` |
| Reward sanity, seed 0, following the signal | final equity **9,142** (−8.6 %), but **Σ reward = −216,284** |
| Signal distribution, seed 0 | `{2: 239, 1: 62}`: "hold" (0) **never** occurs |
| Reproducibility | saved `ep_rew_mean` −1.14e5, my rerun +2.19e5 |
| `!pip … shimmy>=0.2.1` in a shell | `>` acts as a redirect: creates a file named `=0.2.1`; shimmy installs unpinned |

## 3. Findings

No exposed keys were found: I searched `git log -p --all` for key, token, secret, password and broker patterns and got no matches.

| Sev | Area | File:line | Issue | Suggested fix |
|---|---|---|---|---|
| **Critical** | ML correctness | nb L10-15, L64, title | There is **no ML model**. The "ML signal" is a fixed SMA rule, yet the project and the final print claim "decisions based on ML signals". | Add a real supervised model behind a `SignalModel` interface. Keep the SMA rule as one implementation and as a baseline. |
| **Critical** | RL reward | nb L48 | The reward is *cumulative* P&L, paid every step, so the return sums a running total: a −8.6 % run scores −216k. Early gains are counted hundreds of times, and value loss sits at about 1e8. | Use the per-step change in log equity: `r_t = log(V_t / V_{t-1})` minus a cost penalty. |
| **High** | Evaluation | whole nb | No train/test split, no out-of-sample test, no backtest, no metrics, no baselines. Training reward is the only output. | Use a chronological split or walk-forward. Evaluate on held-out data against buy-and-hold, random and signal-only baselines. |
| **High** | Look-ahead (mild) | nb L14, L37, L40 | The signal from close *t* is acted on at the same close *t*. You cannot both observe the close and fill at it. | Fill at the next bar's open or close (shift execution by one bar), or lag the signal by one bar. Add a no-look-ahead unit test. |
| **High** | RL observation | nb L27, L37 | The observation has no price, return or position value, so the agent cannot value its holdings. Raw scale is cash about 1e4 versus signal 1–2, unnormalised. `low=0` would also break with returns-based features. | Observe normalised features: returns, signal one-hot or probability, position fraction, cash fraction. Use `VecNormalize` or explicit scaling fit on train only. |
| **High** | Dependencies | nb L1, L5-6 | Uses `gym` 0.26 (unmaintained, no NumPy-2 support) through the shimmy shim. `check_env` fails. | Migrate to `gymnasium`: `reset(seed, options) → (obs, info)`, `step → (obs, r, terminated, truncated, info)`. Drop shimmy. |
| **High** | Reproducibility | nb L55, L61 | No seeds for NumPy, the environment or PPO. Results change sign between runs. | Set a global seed util, `PPO(seed=…)`, `env.reset(seed=…)`, and log the config per run. |
| **High** | Data | nb L54-56 | The pipeline only ever sees synthetic random-walk data. A random walk has no exploitable signal by construction, so nothing can be learned. | Add a `yfinance` loader with cache and validation. Keep synthetic data for tests. |
| Medium | Realism | nb L41-46 | No transaction costs, slippage or position limits. Always all-in or all-out, long-only. Price is a float with no adjustment for splits or dividends. | Add a cost model (bps + slippage), optional fractional sizing, and limits, all in config. |
| Medium | RL training | nb L61-62 | 10k timesteps is about 33 episodes of 300 steps, on one fixed path. No eval callback, no best-model save, nothing saved. | Use `EvalCallback` on the validation period and `CheckpointCallback`, save to `artifacts/`, and use more timesteps (config). |
| Medium | Signal design | nb L14 | Hold (0) is only emitted when the SMAs are exactly equal, which effectively never happens. Signal codes overlap action codes, which is confusing. Categorical data is fed as an ordinal float. | Use a regime value of +1/−1 or a probability. Document the semantics. |
| Medium | Env API | nb L50 | The episode ends at `len−1`, so the final bar is never traded. There is no `truncated`, and no `info` (equity, trades) for analysis. | Use the Gymnasium 5-tuple and put equity, position and trade info in `info`. |
| Medium | Structure | repo | Notebook-only pipeline. No package, deps file, tests, CI, `.gitignore` or license. | Use the target layout in §4. |
| Low | Code quality | nb L10-15 | `generate_signals` mutates its input DataFrame (pandas 3 Copy-on-Write makes this fragile). | Return a new frame (`df.assign(...)`). |
| Low | Code quality | nb L1 | `!pip … shimmy>=0.2.1` without quotes redirects to a file `=0.2.1`. | Quote it, or better, move dependencies into `pyproject.toml`. |
| Low | Code quality | nb L20, L23, L64 | `super(Cls, self)` style, magic numbers (10000, 50, 200, 500, 10000), `print` instead of logging, no type hints. | Use config, logging and type hints. |
| Low | Data | nb L54 | `date_range` uses calendar days including weekends, which skews any annualisation. | Use business days or real trading calendars, and 252 periods per year. |
| Low | Docs | `Info` | There was no README; `Info` duplicates the repo name. | README written (this branch). Remove `Info` in phase 1. |
| Low | Security | repo | No `.gitignore` (risk of committing `.env`, data, models or venvs later). | Add `.gitignore` and `.env.example` in phase 1. |

## 4. Architecture

**Verdict: does not follow good structure.** All responsibilities (data generation, signal, environment, training, reporting) live in one notebook cell, with no reusable package, no config and no tests. The ML→RL integration point (one float in the observation) is implicit and undocumented. There is little to *restructure*: the work is mainly to build the layers, porting the existing logic into its proper place.

### Current tree

```
.
├── Hybrid_ML_RL_TradingNotebook.ipynb
├── Info
└── README.md            (added on this branch)
```

### Proposed tree

```
.
├── .devcontainer/devcontainer.json
├── .github/workflows/ci.yml
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml                 # uv-managed, pinned via uv.lock
├── uv.lock
├── Dockerfile                     # for the dashboard
├── LICENSE
├── README.md
├── configs/
│   ├── default.yaml               # composes the files below
│   ├── data.yaml                  # tickers, dates, interval, source
│   ├── features.yaml
│   ├── signal.yaml                # sma | xgboost | lstm + params
│   ├── env.yaml                   # cash, costs, slippage, limits, reward
│   ├── agent.yaml                 # algo + SB3 hyperparams, timesteps, seed
│   └── backtest.yaml              # splits / walk-forward folds
├── data/                          # git-ignored: raw/ interim/ processed/
├── artifacts/                     # git-ignored: models, runs, reports
├── notebooks/
│   └── 01_original_prototype.ipynb   # git mv of the current notebook, kept for history
├── src/hybrid_trader/
│   ├── __init__.py
│   ├── cli.py                     # `hybrid-trader download|features|train-ml|train-rl|backtest|evaluate`
│   ├── config.py                  # Pydantic models + YAML loader
│   ├── data/      {loaders.py, synthetic.py, validation.py}
│   ├── features/  {indicators.py, pipeline.py, splits.py}
│   ├── models/    {base.py (SignalModel), sma.py, xgboost_model.py}
│   ├── envs/      {trading_env.py, rewards.py, costs.py}
│   ├── agents/    {base.py, sb3_agent.py, baselines.py, hybrid.py}
│   ├── backtest/  {engine.py}
│   ├── evaluation/{metrics.py, report.py, plots.py}
│   └── utils/     {logging.py, seeding.py, paths.py}
├── app/streamlit_app.py           # reads artifacts/ only; simulation only
└── tests/
    ├── test_indicators.py         # incl. no-look-ahead test
    ├── test_splits.py
    ├── test_env.py                # reset/step, check_env, reward math
    ├── test_metrics.py
    └── test_smoke_train.py        # 256 PPO steps on synthetic data
```

### Deviations from the suggested layout, and why

- **Pydantic + plain YAML instead of Hydra.** The project is small. Pydantic gives validated, typed config with one dependency. Hydra's composition and sweeps can be added later if needed.
- **One `cli.py` (Typer or argparse) instead of a `scripts/` folder.** One installed entry point is easier to document and test.
- **`artifacts/` instead of `models/`.** This avoids a name clash with the `src/.../models/` package and also holds reports and run logs.
- **`models/` holds *signal* models** (including the SMA rule), all behind one `SignalModel` interface, so "rule" and "learned" are interchangeable and the rule doubles as a baseline.
- **`agents/baselines.py`** holds buy-and-hold, random and signal-only "agents" that share the backtest interface.
- **No DVC initially.** Data is re-downloadable from yfinance with a cache. MLflow (local `mlruns/`, git-ignored) covers runs and models.

### Target data and training flow

```mermaid
flowchart TD
    CFG[/"configs/*.yaml"/] -.-> DL & FE & SM & ENV & AG & BT
    DL["data.loaders<br/>yfinance → cache → validate"] --> RAW[("data/raw")]
    RAW --> FE["features.pipeline<br/>causal indicators"]
    FE --> SP["features.splits<br/>chronological train / val / test<br/>or walk-forward folds"]
    SP -->|train| FIT["fit scaler + SignalModel<br/>(train only)"]
    FIT --> SM["SignalModel.predict<br/>signal / probability"]
    SP -->|val, test| SM
    SM --> ENV["envs.TradingEnv (gymnasium)<br/>obs: features + signal + position<br/>reward: Δlog equity − costs"]
    ENV <--> AG["agents.SB3Agent<br/>PPO / SAC / DQN<br/>EvalCallback on val"]
    AG --> ART[("artifacts/ + MLflow")]
    ART --> BT["backtest.engine on test<br/>costs · slippage · limits"]
    BL["baselines<br/>buy-hold · random · signal-only"] --> BT
    BT --> EV["evaluation.metrics / report"]
    EV --> APP["app/streamlit_app.py"]
```

## 5. Dependencies

| Package | Current | Latest stable (2026-12-04) | Action | Breaking changes to handle |
|---|---|---|---|---|
| gym | 0.26.2 (unpinned) | 0.26.2 (abandoned) | **Remove** | N/A |
| gymnasium | not used | 1.4.0 | **Add**, pin | `reset(seed=, options=)` returns `(obs, info)`; `step` returns 5-tuple (`terminated`, `truncated`); must call `super().reset(seed=seed)`; spaces from `gymnasium.spaces` |
| shimmy | 2.1.0 (unpinned) | 2.1.0 | **Remove** (only needed for the old gym) | N/A |
| stable-baselines3 | 2.9.2 (unpinned) | 2.9.2 | Pin | Gymnasium-only API. `model.predict` returns `(action, state)`. VecEnv `step` still returns a 4-tuple with `dones` |
| torch | 2.15.0 (unpinned) | 2.15.0 | Pin. Use the CPU index in Codespaces/CI | None for SB3 usage |
| numpy | 2.5.5 (transitive) | 2.5.5 | Pin (≥2) | NumPy 2 removed aliases such as `np.bool8` (one reason old gym breaks) |
| pandas | 3.1.2 (transitive) | 3.1.2 | Pin (≥3) | Copy-on-Write is the default (no chained assignment); default string dtype |
| yfinance | 1.8.0 (unused) | 1.8.0 | Pin when the loader is added | Check the current `auto_adjust` default and the multi-index columns from `download()`; rate limits, so cache downloads |
| scikit-learn | not used | 1.9.1 | Add (scalers, metrics) | N/A |
| xgboost | not used | 3.4.1 | Add (first learned signal model) | N/A |
| pydantic / pydantic-settings | not used | 2.14.4 / 2.16.4 | Add (config, `.env`) | N/A |
| mlflow | not used | 3.18.0 | Add (optional extra) | N/A |
| streamlit | not used | 1.68.0 | Add (`app` extra) | N/A |
| ruff · mypy · pytest · pre-commit | not used | 0.17.6 · 2.4.1 · 9.2.0 · 4.7.0 | Add (`dev` group) | N/A |

**Toolchain:** `pyproject.toml` + **uv** (fast, lockfile, manages Python), **ruff** (lint + format), **pytest**, **pre-commit**, optional **mypy**, and **MLflow** for runs. I'd hold DVC unless datasets become large or proprietary.

**Python target:** I recommend `requires-python = ">=3.12"`. CI tests 3.12 and 3.13 (the codespace has 3.14, which works today, but some ML wheels lag on the newest Python).

## 6. Migration plan

Each phase is one or more small commits on `refactor/architecture`, verified before moving on.

| # | Phase | Contents | Effort | How to verify |
|---|---|---|---|---|
| 1 | Tooling and hygiene | `pyproject.toml` (uv), `.gitignore`, `.env.example`, ruff, pre-commit, LICENSE (your choice), `.devcontainer/`. `git mv` the notebook to `notebooks/01_original_prototype.ipynb`. Remove `Info`. Save this review as `docs/REVIEW.md`. | S | `uv sync`; `ruff check`; notebook still executes via nbconvert |
| 2 | Package skeleton and config | `src/hybrid_trader/` with `config.py` (Pydantic + YAML), `utils/` (logging, seeding), `cli.py` stubs, `configs/default.yaml` | S | `uv run hybrid-trader --help`; config loads; `pytest` (empty) passes |
| 3 | Port the prototype faithfully | Move the SMA signal → `models/sma.py`, synthetic data → `data/synthetic.py`, env → `envs/` **migrated to gymnasium, same logic**, PPO → `agents/`. Seeded. `hybrid-trader train-rl` reproduces the notebook. | M | `check_env` passes; same seed gives identical results twice; first tests (env reset/step) |
| 4 | Fix correctness | Incremental log-equity reward, next-bar execution, observation with normalised features and position, costs and slippage, chronological split, `EvalCallback` + best-model save | M | Unit tests: reward math, no-look-ahead, cost deduction; reward sum is consistent with final equity |
| 5 | Real data and learned ML signal | yfinance loader + cache + validation; causal features; scaler fit on train only; `SignalModel` interface with SMA + XGBoost; `train-ml` command | M | Tests for indicators (no look-ahead), splits, scaler leakage; classification metrics on validation |
| 6 | Backtest and evaluation | Backtest engine; baselines (buy-and-hold, random, signal-only); metrics (total and annualised return, Sharpe, Sortino, MDD, win rate, turnover); MLflow logging; walk-forward option; `backtest` and `evaluate` commands | M | Metric unit tests on known series; one command reproduces the report from config |
| 7 | Tests and CI | Fill coverage gaps, smoke test (PPO for 256 steps), GitHub Actions: ruff + pytest on 3.12/3.13 with CPU torch | S | CI green on the branch (needs a push, which I will ask before doing) |
| 8 | Dashboard and hosting | `app/streamlit_app.py` reading saved artefacts; `Dockerfile`; deploy instructions; optional scheduled **simulation** run via Actions cron | M | `streamlit run` locally in Codespaces (port forward); Docker build |

## 7. Hosting recommendation

**Top pick: Streamlit Community Cloud, serving precomputed results.** The dashboard reads backtest artefacts (equity curves, metrics, actions per day) committed to a small `app/data/` folder or produced by CI. It does not install torch or run training, so it fits the free tier and starts quickly. It is free, deploys straight from GitHub, and gives a public URL for a portfolio.

Steps (after phase 8):

1. Run `hybrid-trader backtest --config configs/default.yaml` and export `metrics.json` and `equity.parquet` to `app/data/`.
2. Add `app/requirements.txt` with only `streamlit`, `pandas` and `plotly` (no torch).
3. Locally: `uv run streamlit run app/streamlit_app.py`. Codespaces forwards port 8501.
4. Push the branch to GitHub (I'll ask first) and merge to `main`.
5. On share.streamlit.io: **New app** → pick the repo → branch `main` → main file `app/streamlit_app.py` → **Deploy**.
6. If you later want live inference on fresh data, use **Hugging Face Spaces (Docker SDK)** with the provided `Dockerfile` instead.

The app must show a "simulation, not financial advice" banner and must never hold broker keys.

**Codespaces:** `.devcontainer/devcontainer.json` uses the Python 3.12 image plus the uv feature, runs `uv sync` on create, and forwards port 8501.

**Optional:** a weekly GitHub Actions cron that downloads data, runs the backtest on the latest window and commits refreshed `app/data/`. This is simulation only, with no broker connection.

## 8. Questions for you

1. **Scope:** implement all phases 1–8, or a subset first (I'd suggest 1–4, then reassess)?
2. **First learned signal model:** XGBoost classifier on next-day direction (fast and interpretable; my recommendation), or LSTM?
3. **Market data:** which tickers and date range? I suggest `SPY`, 2010–2024, with 2023–2024 held out as the test set.
4. **License:** MIT, Apache-2.0, or keep it unlicensed?
5. **Package name:** is `hybrid_trader` OK?
6. **Tooling:** is uv OK (versus Poetry), and MLflow (versus W&B)?
7. **Notebook:** keep the original as `notebooks/01_original_prototype.ipynb` (with `git mv`, so history is preserved)?
