# Multi-industry robustness study

**Question:** Does the hybrid strategy (ML signal → PPO position sizing) have a real edge, or did one good SPY run happen by chance?

**Short answer:** **It does not have an edge.** The software works correctly end to end on real, current market data. But across 12 stocks from all 11 sectors and 3 seeds each, the agent:
- **lost to buy & hold** on return and Sharpe, a statistically significant gap;
- did **not** beat a plain fixed-fraction portfolio with the same average exposure;
- added **nothing measurable** on top of its own ML signal.

Its only consistent "advantage", a slightly smaller drawdown, comes from holding less stock, not from skill.

*Run on 2026-12-07. Simulated results on historical data; not financial advice.*

---

## 1. Setup

| Item | Value |
|---|---|
| Data | Real daily prices from Yahoo Finance (`yfinance`), split- and dividend-adjusted, 2010-01-01 → 2026-12-04 (latest completed bar) |
| Config | `configs/live.yaml`, unchanged except `data.ticker` and `seed` |
| Train / validation / test | 2010-10 → 2022-12 / 2023-01 → 2024-12 / **2025-01-10 → 2026-12-04** (≈ 478 trading days) |
| Signal model | Gradient boosting on 14 causal technical features, predicting "price higher in 5 days" |
| RL agent | PPO, 100,000 steps, positions 0 / 50 / 100 %, best checkpoint chosen on validation |
| Costs | 5 bps commission + 2 bps slippage per trade; fills at next day's open; $10,000 start; cash earns 0 % |
| Seeds | 42, 1, 2 → **36 complete train + backtest runs** (0 failures) |
| Script | `python scripts/multi_industry_study.py` (fully reproducible; resumes if interrupted) |
| Raw numbers | [`docs/results/multi_industry_results.csv`](results/multi_industry_results.csv) (every metric, every run, validation and test) |

**Stocks (one large, long-history company per GICS sector, plus the market):**

| Ticker | Sector | Ticker | Sector |
|---|---|---|---|
| SPY | Broad market (S&P 500 ETF) | PG | Consumer Staples |
| AAPL | Information Technology | CAT | Industrials |
| JPM | Financials | NEE | Utilities |
| XOM | Energy | LIN | Materials |
| JNJ | Health Care | GOOGL | Communication Services |
| AMZN | Consumer Discretionary | AMT | Real Estate |

**What the agent is compared with:**

| Baseline | What it does | What beating it would prove |
|---|---|---|
| Buy & hold | 100 % invested the whole time | That the agent is worth using at all |
| **Exposure-matched** | Holds a *fixed* fraction of the stock equal to the agent's average exposure (e.g. 68 %), rebalanced daily, no costs | That the agent's **timing** adds value, rather than just holding less stock |
| Signal only | Trades the ML signal directly (P(up) mapped to a position), no RL | That the **RL layer** adds value |
| Random | Random position each day | Minimum sanity bar |

---

## 2. Results per stock (test period 2025-01 → 2026-12, average of 3 seeds)

| Ticker | Sector | Signal AUC | Agent return (seed range) | B&H return | Agent Sharpe | B&H Sharpe | Signal-only Sharpe | Agent MaxDD | B&H MaxDD | Agent exposure |
|---|---|---|---|---|---|---|---|---|---|---|
| SPY | Broad market | 0.501 | 18.7 % (8.3 % to 29.3 %) | 28.8 % | 0.65 | 0.85 | 0.85 | 15.4 % | 18.8 % | 84 % |
| AAPL | Info Tech | 0.485 | 33.0 % (22.3 % to 47.3 %) | 49.2 % | 0.70 | 0.86 | 1.01 | 27.1 % | 30.2 % | 84 % |
| JPM | Financials | 0.489 | 22.5 % (8.9 % to 29.7 %) | 37.2 % | 0.64 | 0.82 | 0.66 | 19.1 % | 24.4 % | 68 % |
| XOM | Energy | 0.535 | 22.5 % (9.6 % to 45.0 %) | 61.1 % | 0.79 | 1.11 | 1.38 | 17.8 % | 20.1 % | 46 % |
| JNJ | Health Care | 0.554 | 29.8 % (20.0 % to 43.1 %) | 97.3 % | 1.26 | 1.84 | 1.54 | 7.9 % | 12.7 % | 29 % |
| AMZN | Cons. Discretionary | 0.511 | 3.0 % (−3.2 % to 14.2 %) | 16.6 % | 0.21 | 0.40 | 0.74 | 31.6 % | 30.9 % | 81 % |
| PG | Cons. Staples | 0.489 | 11.5 % (9.4 % to 14.6 %) | 16.5 % | 0.41 | 0.50 | 0.15 | 18.9 % | 20.1 % | 89 % |
| CAT | Industrials | 0.530 | 10.5 % (2.2 % to 15.2 %) | 47.9 % | 0.33 | 0.74 | 0.65 | 47.6 % | 51.9 % | 67 % |
| NEE | Utilities | 0.516 | 29.7 % (25.8 % to 36.5 %) | 38.0 % | 0.79 | 0.81 | 0.53 | 17.0 % | 21.7 % | 69 % |
| LIN | Materials | 0.483 | 29.0 % (27.9 % to 31.0 %) | 30.5 % | **1.03** | 0.83 | −0.01 | 17.1 % | 19.2 % | 60 % |
| GOOGL | Comm. Services | 0.506 | 12.2 % (1.8 % to 20.2 %) | 50.9 % | 0.35 | 0.81 | 1.37 | 31.9 % | 34.0 % | 60 % |
| AMT | Real Estate | 0.564 | **40.3 %** (27.1 % to 55.1 %) | 14.6 % | **0.85** | 0.40 | 0.75 | 22.9 % | 27.5 % | 80 % |

**Averages over all 36 test runs:**

| Strategy | Mean total return | Mean exposure | Mean turnover / year | Mean fees ($10k start) |
|---|---|---|---|---|
| Hybrid agent | 21.9 % | 68 % | 32× | $355 |
| Buy & hold | 40.7 % | 100 % | 0.5× | $5 |
| Signal only | 37.7 % | 74 % | 48× | $562 |
| Random | 10.9 % | 51 % | 112× | $1,163 |

The agent beat buy & hold on Sharpe for only **2 of 12 stocks**: LIN and AMT. AMT is the only stock where it also earned more. Even there the result swings widely between seeds (27 % to 55 %).

---

## 3. Head-to-head statistics (test period)

- **Runs** = all 36 (stock, seed) pairs.
- **Stocks** = seeds averaged first, so each of the 12 stocks counts once.
- **p** = two-sided sign test on the stock-level wins. A small p means the win/loss count is unlikely to be chance.
- **CI** = 95 % bootstrap confidence interval of the mean per-stock difference. If it excludes 0, the difference is real at about the 95 % level.

| Agent vs | Metric | Agent better (runs) | Agent better (stocks) | p | Mean difference per stock [95 % CI] |
|---|---|---|---|---|---|
| Buy & hold | Sharpe | 10/36 | 2/12 | **0.039** | **−0.16** [−0.31, −0.00] |
| Buy & hold | Total return | 5/36 | 1/12 | **0.006** | **−18.8 pp** [−32.0, −6.1] |
| Buy & hold | Max drawdown (smaller is better) | 27/36 | 11/12 | 0.006 | +3.1 pp [+2.1, +4.0] |
| Exposure-matched | Sharpe | 10/36 | 2/12 | **0.039** | **−0.16** [−0.31, −0.00] |
| Exposure-matched | Total return | 15/36 | 4/12 | 0.388 | −2.5 pp [−9.6, +5.0] |
| Exposure-matched | Max drawdown (smaller is better) | 8/36 | 1/12 | **0.006** | **−4.1 pp** [−6.2, −2.2] |
| Signal only | Sharpe | 15/36 | 4/12 | 0.388 | −0.14 [−0.40, +0.16] |
| Signal only | Total return | 14/36 | 4/12 | 0.388 | −15.8 pp [−34.4, +0.5] |
| Signal only | Max drawdown (smaller is better) | 18/36 | 6/12 | 1.000 | −0.4 pp [−3.3, +2.6] |
| Random | Sharpe | 26/36 | 11/12 | 0.006 | +0.28 [+0.15, +0.43] |
| Random | Total return | 26/36 | 10/12 | 0.039 | +11.0 pp [+5.5, +17.2] |
| Random | Max drawdown (smaller is better) | 13/36 | 6/12 | 1.000 | −1.9 pp [−5.1, +1.1] |

(The Sharpe rows for buy & hold and exposure-matched are identical by design. Holding a fixed fraction of a stock scales its returns and its volatility by the same factor, so the Sharpe ratio is unchanged.)

### Signal quality and overfitting

| Check | Result | Meaning |
|---|---|---|
| Mean test AUC of the ML signal | **0.513** (range 0.483–0.564) | Barely above a coin flip (0.5) |
| Stocks with test AUC > 0.55 | 2 of 12 (JNJ, AMT) | Real predictive power is rare |
| Correlation of signal AUC with agent's excess Sharpe | **−0.04** | Where the signal was better, the agent did *not* do better: the RL layer is not exploiting the signal |
| Agent Sharpe, validation → test | 0.98 → **0.67** (B&H 0.83 in both) | Looks better than buy & hold on validation, worse on test: classic selection/overfitting decay |
| Agent return, validation | 45.9 % vs B&H 45.5 % | On the period it was chosen on, the agent only *ties* buy & hold |
| Seed-to-seed spread | Up to 35 pp on one stock (XOM 9.6 % → 45.0 %) | Results are dominated by training randomness, not by a stable rule |

---

## 4. Interpretation: is the strategy working?

### What works ✅

- **The engineering.** All 36 runs on 12 real instruments finished without a single error. The pipeline handles fresh data up to the latest completed bar, and runs are bit-for-bit reproducible: SPY seed 42 gave the same 29.3 % in two separate runs.
- **Discipline versus noise.** The agent clearly beats random trading (11/12 stocks on Sharpe) and trades about 3.5× less than random. It has learned that over-trading is expensive.
- **The safety and evaluation framework.** The fact that this study can *reject* the strategy cleanly, with baselines, multiple seeds and out-of-sample data, is exactly what the framework is for.

### What does not work ❌

1. **It loses to doing nothing clever.** Buy & hold earned 18.8 percentage points more per stock on average, with a higher Sharpe on 10 of 12 stocks. This is statistically significant (p = 0.006 on return).
2. **The lower drawdown is not skill.** The agent's drawdowns are 3 pp smaller than buy & hold, but it holds only 68 % stock on average. A portfolio that simply *always* holds the same 68 % has **4 pp smaller drawdowns than the agent** (better on 11 of 12 stocks), with the same return and a **higher Sharpe**. The agent's timing makes risk *worse*, not better.
3. **The RL layer adds nothing over the ML signal.** Against "signal only", the agent loses on 8 of 12 stocks; no difference is statistically significant either way.
4. **The root cause is the signal.** A test AUC of 0.513 means the 14 price-only technical indicators contain almost no usable information about the next 5 days. An RL agent cannot size positions well on a forecast that is essentially noise. It learns mostly "be invested most of the time, step out occasionally", and the stepping out is mistimed as often as not.

### Why the first SPY run looked good

Seed 42 on SPY happened to sit mostly in cash during the April 2025 sell-off. From 25 Mar to 15 Apr 2025 it held 12 % stock on average and *gained* 6.9 %, while buy & hold lost 6.6 %. Seed 1 held 88 % stock over the same days and lost 9.6 %. Re-running with seeds 1 and 2 gave 8.3 % and 18.6 % instead of 29.3 %. With 36 runs, a few will beat buy & hold by luck (10/36 did on Sharpe), and this was one of them.

### Caveats (things that could change the picture)

- **One test period, and a rising one.** In 2025–2026, buy & hold made money on all 12 stocks. A strategy that holds less stock is naturally penalised in a bull market and could look better in a prolonged bear market. However, the comparison with the exposure-matched portfolio removes most of this effect, and the agent still lost.
- **Survivorship bias.** The stocks are today's large, successful companies, which favours buy & hold. Using sector ETFs would reduce this.
- **One configuration.** Defaults were used: 100k PPO steps, 3 position levels, log-return reward, gradient-boosting signal. A wider search might find something, but it would also raise the risk of overfitting to this test period. Any new tuning must use validation only.
- **Exposure-matched baseline is slightly flattered**: its daily rebalancing costs are ignored. For a fixed weight they are a few dollars a year and do not change any conclusion.

### Side finding (existing behaviour, not changed)

The environment's `env.stop_drawdown: 0.5` ends an episode when the account is 50 % below its peak. This is meant for training, but it also applies in backtests: for **CAT seed 2** the agent's backtest stopped on 2026-11-20, 9 trading days before the end. The effect on these results is negligible. However, backtests should probably run to the end of the period (or move to cash) rather than stop. This is worth a small follow-up fix.

---

## 5. Verdict

> **The system works; the strategy does not, yet.** As a research framework, the project is sound and honest: it reproduces results, avoids look-ahead and measures itself against the right baselines. As a trading strategy, the current GBM → PPO setup on price-only technical indicators shows **no evidence of an edge** on real 2025–2026 data across 11 sectors. It should **not** be relied on for real-money decisions, and its paper-trading output should be treated as a demonstration only.

## 6. Recommended next steps (in order of expected value)

1. **Fix the signal first, then revisit RL.** Add information that price history alone does not contain: cross-asset features (VIX, yields, sector and market returns), volatility-regime features, earnings dates. Accept a new signal only if test AUC is clearly above 0.55 across many stocks.
2. **Volatility targeting as the default sizing rule.** A rule-based baseline (scale exposure by inverse recent volatility) is a strong, cheap benchmark. RL should only be kept if it beats it.
3. **Train one agent across many stocks** instead of one agent per stock. That gives about 12× more training data, and the agent learns general behaviour rather than one stock's history.
4. **Multi-seed by default.** Report the mean and spread over at least 5 seeds, and use the deflated Sharpe ratio when many configurations are tried (see `docs/RESEARCH.md`).
5. **Walk-forward evaluation** over several test windows (e.g. 2018, 2020, 2022, 2025) instead of one, so the conclusion does not depend on one market regime.

## 7. Reproduce

```bash
source .venv/bin/activate
python scripts/multi_industry_study.py --jobs 2      # 36 runs, ~50 min on 2 CPUs
python scripts/multi_industry_study.py --summarise-only
# → artifacts/study/summary.md and artifacts/study/results.csv
```

Because `configs/live.yaml` uses `data.end: today`, re-running on a later date extends the test period, so numbers will drift slightly. To freeze the study exactly, run it with `--end 2026-12-04`. Use a fresh output folder, or delete `artifacts/study/runs/`, because finished runs are reused.
