# Beginner's Guide: Hybrid ML-RL Stock Trading Agent

This guide is for anyone using the project for the first time, including yourself six months from now. It explains **what the agent does, how to run it, how to read its results and how to use it day to day**, assuming no background in machine learning or trading.

> [!WARNING]
> This is an **educational and research** project. It **cannot place real trades**, because live mode is blocked in code. Every number it produces is a **simulation**. Nothing here is financial advice.

---

## Contents

1. [What the agent does, in plain English](#1-what-the-agent-does-in-plain-english)
2. [Words you will see](#2-words-you-will-see)
3. [How one trading day works](#3-how-one-trading-day-works)
4. [One-time setup](#4-one-time-setup)
5. [Your first 15 minutes](#5-your-first-15-minutes)
6. [How to read the results table](#6-how-to-read-the-results-table)
7. [Daily paper trading](#7-daily-paper-trading)
8. [Trying other stocks and settings](#8-trying-other-stocks-and-settings)
9. [Testing across industries (the robustness study)](#9-testing-across-industries-the-robustness-study)
10. [The dashboard](#10-the-dashboard)
11. [Where everything is saved](#11-where-everything-is-saved)
12. [Troubleshooting and FAQ](#12-troubleshooting-and-faq)
13. [What the current results tell us](#13-what-the-current-results-tell-us)

---

## 1. What the agent does, in plain English

Each trading day the agent answers one question: **"How much of my money should be in this stock tomorrow: 0 %, 50 % or 100 %?"** The rest stays in cash.

It answers in two stages, which is why it is called *hybrid*:

| Stage | What it is | What it does | Analogy |
|---|---|---|---|
| **1. Signal model** (machine learning) | A gradient-boosting classifier (default). Logistic regression, an SMA rule or XGBoost can be used instead. | Looks at 14 technical indicators and outputs **P(up)**: the probability that the price is higher 5 trading days from now. | A weather forecaster: "60 % chance of rain." |
| **2. RL agent** (reinforcement learning) | A PPO neural-network policy (Stable-Baselines3). | Takes P(up), the indicators, **how much it already holds** and **how far the account is below its peak**, then picks 0 %, 50 % or 100 %. | You deciding whether to take an umbrella, given the forecast *and* what you are carrying. |

The RL agent learns by trial and error. It "plays" thousands of simulated trading years on past data and is rewarded when the account grows. Trading costs are charged on every trade, so it learns that over-trading hurts.

**The data is real.** Prices come from Yahoo Finance (via `yfinance`) and are adjusted for splits and dividends. With `configs/live.yaml` the data runs up to the most recent completed trading day.

---

## 2. Words you will see

| Term | Meaning |
|---|---|
| **Ticker** | The stock's symbol, e.g. `SPY` (an S&P 500 fund), `AAPL` (Apple). |
| **OHLCV / bar** | One day's Open, High, Low, Close and Volume. A *completed bar* is a finished trading day. |
| **Exposure / weight** | The fraction of the account invested in the stock: 0 %, 50 % or 100 %. |
| **Long-only** | The agent can only own the stock or sit in cash. It never borrows or short-sells. |
| **Backtest** | Replaying the strategy over past data as if it were trading then. |
| **Train / validation / test** | The data is split by date. **Train** is what the models learn from. **Validation** is used to pick the best model. **Test** is held back until the end and used once, as an honest exam. |
| **Out-of-sample** | Data the model never saw while learning. Only out-of-sample results mean anything. |
| **Look-ahead / leakage** | Accidentally using future information. It makes results look great and is fake. This project has tests that guard against it. |
| **Baseline** | A simple strategy to compare against. **Buy & hold** means buy on day 1 and never sell; this is the one to beat. **Signal only** trades the ML signal with no RL. **Random** picks positions at random, and **cash** never invests. |
| **Total return / CAGR** | Overall gain, and the same expressed per year. |
| **Volatility** | How much the account value swings (annualised). |
| **Sharpe ratio** | Return per unit of risk. Higher is better: **≈ 0.5 is ordinary, ≈ 1 is good, > 2 is suspicious** on daily stock data. |
| **Sortino** | Like Sharpe, but only counts downside swings. |
| **Max drawdown (MaxDD)** | The worst fall from a peak to a later low. 20 % means the account was at one point 20 % below its best value. |
| **Calmar** | CAGR divided by max drawdown. |
| **PSR** | *Probabilistic Sharpe Ratio*: the probability that the true Sharpe is above 0, given how noisy the data is. Above 0.95 is fairly convincing. |
| **AUC** | How well the signal model ranks up-days above down-days. **0.5 = coin flip**, 0.55 is weak but useful, 0.6+ is unusually good for daily stocks. |
| **Base rate** | How often the stock actually went up over 5 days. If it is 0.60, always guessing "up" is right 60 % of the time. |
| **bps** | Basis points: 1 bp = 0.01 %. Defaults are 5 bps commission + 2 bps slippage per trade. |
| **Slippage** | The gap between the price you wanted and the price you got. |
| **Turnover** | How much is traded per year, as a multiple of the account. |
| **Seed** | The starting number for randomness. RL training differs from seed to seed, so **a strategy is only real if it works across several seeds**. |
| **Paper trading** | Running the agent on live data with a fake account. No real money. |

---

## 3. How one trading day works

The backtest and the paper-trading loop use the same timing. This prevents using information you would not have had at the time:

```text
 Day t, after the close           Day t+1, at the open            Day t+1, at the close
 ───────────────────────          ─────────────────────           ──────────────────────
 compute indicators from    ──►   fill the order at the     ──►   value the account,
 bars up to and including t       OPEN price, paying fees         record the profit/loss
 signal → P(up)                   and slippage
 agent → target 0/50/100 %
```

So a decision made with Monday's close is executed at Tuesday's open. The agent never trades at a price it used to make the decision.

**The 14 inputs (features)** are calculated only from past and current bars:

| Feature | What it captures |
|---|---|
| `ret_1`, `ret_5`, `ret_20` | Price change over the last 1, 5 and 20 days (momentum) |
| `vol_20` | Recent volatility |
| `rsi_14` | RSI, the overbought/oversold oscillator |
| `px_sma_fast`, `px_sma_slow`, `sma_fast_slow` | Price vs 50- and 200-day moving averages, and their crossover (trend) |
| `macd_hist` | MACD histogram (trend change) |
| `bb_pctb` | Position inside the Bollinger Bands |
| `volume_z` | Volume compared with normal |
| `range` | (High − Low) / Close for the day |
| `gap` | Overnight gap from yesterday's close to today's open |

The RL agent also sees three extra numbers: the signal (rescaled), its current exposure and its current drawdown.

---

## 4. One-time setup

**You need:** Python 3.12 or newer, about 1.5 GB of disk, and internet access to download prices. **No API keys.**

```bash
git clone https://github.com/NishkranthReddyCheedu/Hybrid-ML-RL-Stock-Trading-Agent-project.git
cd Hybrid-ML-RL-Stock-Trading-Agent-project

bash scripts/setup.sh            # creates .venv and installs everything (CPU PyTorch)
source .venv/bin/activate        # do this in every new terminal
cp .env.example .env             # optional; default mode is "simulation"

pytest -q                        # about 46 tests, about 15 s; all should pass
```

In GitHub Codespaces the devcontainer does the setup for you.

> **Tip:** If `hybrid-trader: command not found` appears, you forgot `source .venv/bin/activate`.

---

## 5. Your first 15 minutes

### Step 1: a 30-second offline smoke test

```bash
hybrid-trader run -c configs/smoke.yaml
```

This uses **fake random-walk prices** and a tiny training budget. It only proves the machinery works; the results mean nothing.

### Step 2: train and test on real, up-to-date data (about 2 minutes)

```bash
hybrid-trader run -c configs/live.yaml
```

This command:
1. downloads SPY daily prices from 2010 to today (cached in `data/raw/`);
2. builds the features and splits the data by date: **train 2010-2022, validation 2023-2024, test 2025 → today**;
3. trains the signal model, then PPO for 100,000 steps;
4. prints two results tables, validation and test, comparing the agent with the baselines.

The run is saved in `artifacts/runs/<timestamp>_spy_live/`.

### Step 3: score only the signal model (optional)

```bash
hybrid-trader train-ml -c configs/live.yaml
```

This prints accuracy, AUC and Brier score for train, validation and test. If the test AUC is about 0.50, the signal has no real predictive power for that stock.

### Step 4: take one paper-trading step on the latest real bar

```bash
HYBRID_TRADER_MODE=paper hybrid-trader paper-trade --run artifacts/runs/<your run folder>
```

The output looks like this:

```json
{ "bar": "2026-12-04", "status": "ok", "equity": 10000.0, "weight": 0.0, "next_target": 0.0 }
```

which reads: *"Using the completed bar of 4 Dec, the account is worth $10,000, holds 0 % stock, and the agent wants 0 % at the next open."*

---

## 6. How to read the results table

Example output (SPY, test period, one seed):

```text
| strategy     | total_return | cagr  | sharpe | sortino | max_drawdown | psr  | exposure | fees_paid |
| hybrid_ppo   | 29.3%        | 14.5% | 0.99   | 1.67    | 10.1%        | 0.93 | 70.4%    | 291.44    |
| buy_and_hold | 28.8%        | 14.3% | 0.85   | 1.25    | 18.8%        | 0.88 | 99.8%    | 5.00      |
| signal_only  | 26.6%        | 13.3% | 0.85   | 1.40    | 13.0%        | 0.89 | 82.0%    | 437.25    |
| random       | 12.4%        | 6.4%  | 0.56   | 0.98    | 7.3%         | 0.80 | 49.7%    | 1223.42   |
```

**Checklist for judging any result:**

1. **Look at the test table, not validation.** The best model was *chosen* on validation, so validation always looks better than reality.
2. **Compare with buy & hold first.** If the agent cannot beat simply holding the stock on Sharpe *or* on drawdown, it adds nothing.
3. **Compare with signal-only.** This tells you whether the RL layer adds value on top of the ML signal.
4. **Compare with random.** Beating random is the minimum bar, not an achievement.
5. **Check fees and exposure.** High fees mean over-trading. Lower exposure explains lower drawdown; that is risk reduction, not skill.
6. **Repeat with other seeds** (`--set seed=1`, `--set seed=2`, …). The example above beat buy & hold with seed 42, but **seeds 1, 2 and 3 did not**: the first result was luck. Never trust a single run.
7. **Repeat on other stocks** (see section 9). A strategy that only works on one ticker is probably fitted to noise.

---

## 7. Daily paper trading

Paper trading runs the trained agent on new real data each day, with a simulated $10,000 account.

### Run it once per trading day

```bash
source .venv/bin/activate
HYBRID_TRADER_MODE=paper hybrid-trader paper-trade -c configs/live.yaml --run artifacts/runs/<run folder>
```

Each call does three things:
1. If yesterday produced a target, it **fills it at today's open**, after the risk manager checks it.
2. It **values the account** at the close.
3. It **decides tomorrow's target** and stores it as *pending*.

- It uses **completed bars only**: a bar dated today is ignored while the market is open.
- Running twice on the same bar does nothing; the second call reports `"status": "skipped"`.
- On the very first day it only *decides*; the first fill happens the next trading day.

> **Always pass `--run`.** Without it the command uses whichever run was trained most recently (`artifacts/runs/LATEST`), which may not be the model you meant.

### Automate it (optional, Linux/macOS cron)

Run every weekday at 13:00 UTC, before the US open, so the previous day's bar is complete:

```cron
0 13 * * 1-5 cd /path/to/project && HYBRID_TRADER_MODE=paper .venv/bin/hybrid-trader paper-trade -c configs/live.yaml --run artifacts/runs/<run folder> >> artifacts/paper_cron.log 2>&1
```

### Where the paper account lives

| File | Contents |
|---|---|
| `<run>/paper/state.json` | Cash, shares, peak equity, pending target, last processed bar |
| `<run>/paper/audit.jsonl` | One line per event: `decision` (signal, action, target), `risk_check` (approved or not, and why), `fill` (shares, price, fee) |

To **reset** the paper account, delete `<run>/paper/`. To keep several accounts, use `--state-dir some/folder`.

### Safety guardrails (automatic)

| Guardrail | Default | Setting in `configs/default.yaml` → `risk:` |
|---|---|---|
| Live trading | **Impossible.** Any `HYBRID_TRADER_MODE` other than `simulation` or `paper` raises an error. | none |
| Kill switch | If the file exists, trading stops | `touch artifacts/KILL_SWITCH` (delete it to resume) |
| Max drawdown halt | Flattens to cash at −20 % from peak | `max_drawdown_halt` |
| Daily loss limit | Flattens at −3 % in a day | `max_daily_loss_fraction` |
| Order size cap | $10,000 notional | `max_order_notional` |
| Orders per day | 2 | `max_orders_per_day` |
| Suspicious data | Rejects a > 15 % price jump | `max_price_move_fraction` |
| Stale data | Refuses data older than 5 days | `max_data_staleness_days` |

---

## 8. Trying other stocks and settings

You never need to edit Python to experiment. Override any config value with `--set`:

```bash
# A different stock
hybrid-trader run -c configs/live.yaml --set data.ticker=AAPL

# A different signal model
hybrid-trader run -c configs/live.yaml --set signal.model=logistic

# Train longer, and try PPO and A2C (the best on validation is kept)
hybrid-trader run -c configs/live.yaml --set agent.total_timesteps=300000 --set 'agent.algos=[ppo, a2c]'

# Allow finer position sizes
hybrid-trader run -c configs/live.yaml --set 'env.position_levels=[0.0, 0.25, 0.5, 0.75, 1.0]'

# Higher costs (stress test), a Sharpe-based reward instead of log return
hybrid-trader run -c configs/live.yaml --set env.cost_bps=10 --set env.reward=differential_sharpe

# Another seed, to check the result is not luck
hybrid-trader run -c configs/live.yaml --set seed=7
```

To keep a set of changes, create a new YAML file that starts with `extends: default.yaml` (see `configs/live.yaml` for an example).

**Which config should I use?**

| Config | Data | Use it for |
|---|---|---|
| `configs/live.yaml` | Real data, 2010 → **today** | **Normal use**, paper trading |
| `configs/default.yaml` | Real data, 2010 → 2024 (frozen) | Reproducing the README numbers exactly |
| `configs/smoke.yaml` | Fake random walk | Tests and CI only |
| `configs/prototype.yaml` | Fake random walk | Comparing with the original notebook |

---

## 9. Testing across industries (the robustness study)

One stock and one seed prove nothing. `scripts/multi_industry_study.py` runs the full pipeline on **SPY plus one large stock from each of the 11 market sectors** (AAPL, JPM, XOM, JNJ, AMZN, PG, CAT, NEE, LIN, GOOGL, AMT), with **3 seeds each** (36 runs). It then compares the agent with every baseline.

```bash
python scripts/multi_industry_study.py --jobs 2        # about 50 min on 2 CPUs; resumes if interrupted
python scripts/multi_industry_study.py --summarise-only # rebuild the report from finished runs
python scripts/multi_industry_study.py --tickers MSFT KO --seeds 42 1   # your own selection
```

The results go to `artifacts/study/summary.md` (tables) and `artifacts/study/results.csv` (every number). The study report includes:
- a per-stock table;
- a head-to-head win count against each baseline, with a **sign-test p-value** (could the win count be chance?) and a **bootstrap confidence interval** (the plausible range of the true average difference).

If the confidence interval includes 0, there is no evidence the agent beats that baseline.

---

## 10. The dashboard

A read-only web page for browsing one run's test results:

```bash
hybrid-trader export-app --run artifacts/runs/<run folder>   # copies results into app/data/
streamlit run app/streamlit_app.py                           # open http://localhost:8501
```

It never trains or trades. Deployment steps for Streamlit Community Cloud are in the README.

---

## 11. Where everything is saved

```text
data/raw/<TICKER>_1d_<start>_<end>.csv     downloaded prices (cache; a new file each day with `end: today`)
artifacts/runs/<timestamp>_<name>/
├── config.yaml          exact settings used (re-runnable)
├── environment.json     package versions, git commit
├── ml_metrics.json      signal model accuracy / AUC / Brier per split
├── run.json             which RL algorithm was selected and why
├── fitted.joblib        trained scaler + signal model
├── agent.zip            trained RL agent
├── backtest_val/        metrics.csv, metrics.md, equity.csv, weights.csv, equity.png
├── backtest_test/       same, for the test period  ← the numbers that matter
└── paper/               state.json + audit.jsonl (after paper-trade)
artifacts/runs/LATEST    pointer to the most recent run
artifacts/study/         multi-industry study (runs/, logs/, results.csv, summary.md)
```

`data/` and `artifacts/` are git-ignored, so they are never committed.

---

## 12. Troubleshooting and FAQ

**`could not download ... from yfinance`**: Yahoo rate-limited you or the network is down. Wait a minute and retry. Cached files in `data/raw/` are reused automatically.

**`HYBRID_TRADER_MODE='live' is not allowed`**: this is intentional. The project cannot trade real money.

**`no training run found`**: run `hybrid-trader run -c configs/live.yaml` first, or pass `--run`.

**Paper trade says `skipped`**: that bar has already been processed. Wait for the next trading day.

**Results differ from a colleague's**: check that you used the same config file and seed, and the same `data.end` date. With `end: today`, the test period grows every day, so numbers change slightly over time.

**Training is slow**: it is CPU-only. 100k PPO steps take about 1.5 minutes. Use `--set agent.total_timesteps=20000` for quick experiments.

**Can I trade crypto or intraday bars?** Not yet. Only daily (`1d`) bars of a single instrument are supported.

**Can I connect a real broker?** The safety layer only allow-lists paper endpoints, and no broker adapter is included. Offering automated trading to others is a regulated activity; see `docs/PRODUCTION_READINESS.md`.

---

## 13. What the current results tell us

The full report is in [`docs/MULTI_INDUSTRY_STUDY.md`](MULTI_INDUSTRY_STUDY.md): 12 stocks across all 11 sectors, 3 seeds each, test period 2025-01 → 2026-12 on real data.

| Question | Answer |
|---|---|
| Does the software work on live, real data? | **Yes.** 36/36 runs completed, results are reproducible, paper trading runs on the latest bar. |
| Does the agent beat buy & hold? | **No.** It earned 18.8 percentage points less per stock on average and had a better Sharpe on only 2 of 12 stocks. |
| Is its lower drawdown real skill? | **No.** Simply holding a fixed 68 % in the stock (its average exposure) gives smaller drawdowns and a higher Sharpe. |
| Does the RL layer add value over the ML signal? | **No measurable difference.** |
| Why? | The signal is close to a coin flip (average test AUC 0.513), so there is little for the agent to act on. |

**Bottom line:** treat the agent as a research and learning tool, not a money-making strategy. Section 6 of the study lists the most promising improvements. The most important is a better signal (new kinds of input data), and any improvement must be tested the same way: many stocks, many seeds, out-of-sample only.
