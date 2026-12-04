# Research: which ML strategies are worth adding to the agent?

*Written 2026-12-04. The recommendations are ordered by expected value per unit of effort for **this** codebase. Every idea plugs into an existing interface: a `SignalModel`, a feature, the env's reward or action space, or the agent config.*

## 0. Where we are (measured, not assumed)

The `configs/default.yaml` run on SPY (train 2010–2019, validation 2020–2021, test 2022–2024; 5 bps cost + 2 bps slippage; seed 42) reproduces byte-for-byte across runs:

| Test 2022–2024 | Total return | Sharpe | Max DD | PSR |
|---|---|---|---|---|
| Hybrid (GBM signal → PPO) | 18.6 % | 0.43 | 22.4 % | 0.77 |
| Buy and hold | 31.5 % | 0.62 | 23.4 % | 0.85 |
| Signal only (GBM) | 9.5 % | 0.27 | 30.6 % | 0.68 |
| Random | −17.5 % | −0.48 | 27.1 % | 0.20 |

Out-of-sample signal quality: AUC ≈ 0.45–0.60 for SMA, logistic and GBM, and accuracy is **not** above the "always up" base rate.

**Conclusion:** the RL layer adds value over the raw signal (it beats signal-only and random), but the information going in is weak. The biggest gains will come from **better information and better labels**, not from a bigger network. This matches the literature: one 2025 study found the naive 1/N portfolio out-ranked PPO, A2C and DDPG on Sharpe ([Brunel thesis](https://bura.brunel.ac.uk/bitstream/2438/34200/2/FullText.pdf)). A 2026 review argues that trading-RL claims must be leakage-free, reproducible and compared like-for-like ([MDPI](https://www.mdpi.com/2227-7072/14/3/75/xml)).

## 1. Recommended, in order

### 1.1 Volatility targeting as the base position (effort S, high confidence)

Scale exposure by `target_vol / forecast_vol`, using a causal EWMA or 20-day realised vol, so risk is roughly constant over time. Volatility-managed portfolios are among the best-documented improvements in risk-adjusted returns (Moreira & Muir, *Journal of Finance*, 2017).

- **Use it twice.** As a new baseline policy (the RL agent must beat it). As the action design: the agent picks a multiplier (e.g. 0, 0.5, 1, 1.5 × the vol-targeted weight) instead of a raw weight.
- **Where:** `agents/policies.py` (baseline), `envs/trading_env.py` (action → weight mapping), plus a config flag.

### 1.2 Cross-asset and macro features (effort S–M, high confidence)

The index's own price history carries little next-week information (see §0). Features with better-documented links to future equity risk and return:
- implied volatility (`^VIX`) and the VIX term structure (`^VIX3M`/`^VIX`);
- the rates level and slope (`^TNX`, `^IRX`);
- credit spreads (HYG vs IEF return spread);
- the dollar (`DX-Y.NYB`);
- market breadth (sector ETF dispersion).

- All are available from the same yfinance loader. They must be aligned on the trading calendar and **lagged one bar** when their close time differs from SPY's.
- **Where:** `data/loaders.py` (multi-ticker download), `features/indicators.py` (new causal features), and the no-look-ahead test extended to the new inputs.

### 1.3 Triple-barrier labels + meta-labeling (effort M, medium–high confidence)

From López de Prado, *Advances in Financial Machine Learning* (chapters on labeling and backtesting; [ToC](https://catalogimages.wiley.com/images/db/pdf/9781119482086.toc.pdf)):
- **Triple-barrier labels** replace the fixed-horizon sign. A label is +1 or −1 depending on whether a profit-take or stop-loss barrier (scaled by volatility) is hit first, otherwise 0 at a time limit. This matches how a position is actually managed.
- **Meta-labeling:** a *primary* model decides the side (e.g. the SMA trend rule, which has high recall). A *secondary* ML model predicts the probability that acting on the primary signal will be profitable. The secondary model "doesn't learn the side, it learns the size" ([GARP summary](https://www.garp.org/hubfs/Whitepapers/a1Z1W0000054x6lUAA.pdf)).
- **Fit with this project:** the RL agent is already a sizer, so the meta-label probability is exactly the right signal to put in its observation.
- **Where:** a new `features/labels.py`, a `MetaLabelModel(SignalModel)` wrapping primary + secondary, and `splits.purge` set to the barrier time limit.

### 1.4 Combinatorial purged CV and the Deflated Sharpe Ratio (effort M, high confidence)

Every extra experiment raises the chance that the best one is luck. Two fixes:
- Use **combinatorial purged cross-validation** for model selection, so there are many backtest paths, not one ([summary](https://chenqijunvc.github.io/Common-Pitfalls-in-Financial-Machine-Learning-and-Their-Solutions)).
- Report the **Deflated Sharpe Ratio**, which corrects the Sharpe for the number of trials. The Probabilistic Sharpe Ratio is already implemented (`evaluation/metrics.py`); DSR is the same formula with a benchmark derived from the trial count.
- Keep the 2022–2024 test set **locked**: look at it once per research cycle. The 2026 SPX straddle paper follows the same discipline ([arXiv 2610.13126](https://arxiv.org/pdf/2610.13126)).

### 1.5 Regime features from a causally filtered HMM (effort M, medium confidence)

Fit a 2–3 state Gaussian HMM on (returns, volatility) using training data only, and feed the **filtered** state probabilities (forward algorithm) into the observation.

> **Warning:** the standard `predict_proba` in most HMM libraries returns *smoothed* probabilities, which use future data. Only forward-filtered probabilities are causal. Add this to the no-look-ahead test.

### 1.6 RL-side improvements (effort S–M each)

| Idea | Why | Where |
|---|---|---|
| **Multiple seeds** (≥5), report mean ± sd | Single-seed RL results are notoriously unstable | loop in `cli.train`; aggregate in report |
| **Ensemble selection** of PPO/A2C/DQN by validation Sharpe | FinRL-style ensemble ([Yang et al.](https://arxiv.org/pdf/2511.12120)) | already supported: `agent.algos: [ppo, a2c, dqn]` |
| **Risk-aware reward** | penalise drawdowns and turnover; optimise the Sharpe directly | already supported: `env.reward: differential_sharpe`, `env.drawdown_penalty`, `env.turnover_penalty` |
| **Supervised warm-start** | initialise the policy by behaviour cloning of the signal-only policy, then fine-tune with RL; used in a 2026 study ([arXiv 2610.13126](https://arxiv.org/pdf/2610.13126)) | new `agents/pretrain.py` |
| **Continuous actions (SAC)** | smooth sizing instead of three levels | `Box` action space variant of the env |

### 1.7 Multi-asset hierarchical version (effort L, medium confidence, biggest upside)

Timing a single index is the hardest problem in finance. A 2026 hierarchical framework uses supervised short-horizon return forecasts with factor-level explanations, and an RL agent that allocates across a universe. It is evaluated with rolling out-of-sample backtests on US sector ETFs and Dow constituents ([arXiv 2606.04574](https://arxiv.org/html/2606.04574)). This is the natural evolution of this architecture:
- **Universe:** 11 SPDR sector ETFs.
- **Signal:** a cross-sectional GBM rank model (relative performance is more predictable than absolute direction).
- **Agent:** allocates weights with the existing cost model, using a `PortfolioEnv` with a simplex action space.

## 2. Considered, not recommended now

- **LSTM / Transformer price forecasters on one daily series.** About 3,700 daily rows is too little data for sequence models to beat GBM on tabular features, and they overfit easily. Revisit only for the multi-asset panel or intraday data.
- **Time-series foundation models (Chronos, TimesFM) as zero-shot return forecasters.** They are interesting as *features* (forecast mean and uncertainty), but evidence for predicting equity *returns*, as opposed to volatility, is thin. Volatility forecasting is the more promising use.
- **Sentiment / LLM news features.** These need a licensed news feed and point-in-time timestamps to avoid look-ahead, which makes them a data-engineering project in themselves.

## 3. Suggested next sprint

1. Add the vol-target baseline and action mapping (§1.1).
2. Add VIX, term-structure and credit features (§1.2) and re-run `train-ml`. **Success criterion:** validation AUC clearly above 0.55 and Brier score below the base-rate Brier.
3. Run 5 seeds × `algos: [ppo, a2c]`. Report the distribution of validation Sharpe values.
4. Only then look at the test set once, and record the result (good or bad) in this file.
