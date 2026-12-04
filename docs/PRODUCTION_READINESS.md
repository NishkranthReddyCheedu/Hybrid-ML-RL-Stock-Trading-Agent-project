# Production readiness, safety guardrails and real customers

> **Bottom line:** this project is engineered to production standards for **simulation and paper trading**. It deliberately **cannot trade real money**. Offering it to real customers who would act on its decisions, or letting it trade their accounts, is a **regulated activity** in essentially every jurisdiction. That requires licensing, a broker partner and legal review *before* any engineering. This document lists what is in place, how to operate it, and what real customers would require.
>
> This is engineering guidance, not legal advice. Talk to a securities lawyer in your jurisdiction.

## 1. Guardrails implemented

| Guardrail | Where | Tested in |
|---|---|---|
| **Live trading is impossible**: `HYBRID_TRADER_MODE` accepts only `simulation` / `paper`; anything else raises `LiveTradingForbiddenError` | `trading/safety.py` | `test_safety.py`, `test_pipeline.py` |
| **Paper-endpoint allowlist**: a future broker adapter may only call `https://paper-api.alpaca.markets` (exact host, HTTPS) | `trading/safety.py` | `test_safety.py` |
| **Kill switch**: if `artifacts/KILL_SWITCH` exists, no order is placed | `trading/risk.py` | `test_safety.py` |
| **Loss limits**: daily-loss and max-drawdown breaches force the position **flat** and allow de-risking only | `trading/risk.py` | `test_safety.py` |
| **Sizing limits**: max position fraction, max notional per order, max orders per day | `trading/risk.py` | `test_safety.py` |
| **Bad-data stops**: stale data, suspicious price jumps, NaN prices or targets are rejected | `trading/risk.py`, `data/validation.py` | `test_safety.py`, `test_data.py` |
| **Completed bars only**: a bar dated today (possibly still forming) is ignored | `trading/paper.py` | `test_pipeline.py` |
| **Idempotent runs**: re-running on the same bar does nothing, so cron retries are safe | `trading/paper.py` | `test_pipeline.py` |
| **Same timing as the backtest**: decide at close, fill at the next open, same cost model | `trading/paper.py`, `envs/portfolio.py` | `test_env.py`, `test_pipeline.py` |
| **Audit trail**: every risk check, fill and decision is appended to `audit.jsonl`; state is written atomically | `trading/broker.py` | `test_pipeline.py` |
| **No secrets in the repo**: `.env` is git-ignored; `.env.example` holds no values; pre-commit `detect-private-key`; log redaction of `api_key=…`/`token=…` | `.gitignore`, `.pre-commit-config.yaml`, `utils/logging.py` | `test_safety.py` |
| **No look-ahead or leakage**: causal features, purged and embargoed chronological splits, train-only scaler, out-of-fold RL signals | `features/`, `pipeline.py` | `test_features.py`, `test_pipeline.py` |
| **Reproducibility**: seeds everywhere; each run stores the resolved config, package versions and git commit. Two runs of `configs/default.yaml` produced byte-identical test results | `utils/seeding.py`, `tracking.py` | verified manually 2026-12-04 |
| **Honest reporting**: every report prints costs and the disclaimer, and always compares against buy-and-hold, cash, random and signal-only | `cli.py`, `app/` | `test_pipeline.py`, `test_app.py` |
| **Read-only dashboard**: the public app only reads exported CSV/JSON; no model, no keys, runs as a non-root user | `app/`, `Dockerfile` | `test_app.py` |

## 2. Operating the paper loop

```bash
# once: train and evaluate
hybrid-trader run
# each trading day after the close (uses only completed bars; safe to re-run)
HYBRID_TRADER_MODE=paper hybrid-trader paper-trade
# emergency stop
touch artifacts/KILL_SWITCH
```

Account state and the audit log live in `artifacts/runs/<run>/paper/`.

**Scheduling.** Use cron or a scheduled GitHub Actions workflow. Model artifacts are git-ignored, so a hosted scheduler needs them from somewhere: retrain inside the job (about 2 minutes on CPU), or store the run directory as a workflow artifact or release asset. Keep the schedule after the US close (e.g. 22:00 UTC on weekdays).

**Before trusting any of it:**
1. Paper-trade for **at least 3–6 months**.
2. Compare the paper P&L with a backtest over the same dates; the gap is your real-world implementation cost.
3. Monitor signal drift: rolling AUC and Brier score of the signal, and feature distribution shift (PSI) against the training period.
4. Retrain on a fixed schedule (e.g. quarterly), with champion/challenger promotion based on validation, never on test.

## 3. What "real customers" would require (not implemented)

### 3.1 Regulatory: decide the business model first

| What you offer | Typical requirement |
|---|---|
| A research/education tool showing **simulated** results to the public | Lowest risk. Clear disclaimers. In the US, be careful how performance is advertised: the SEC marketing rule restricts *hypothetical* performance in adviser advertising. |
| **Personalised signals / advice** to customers | **US:** investment adviser registration (SEC or state) and fiduciary duties under the Advisers Act. SEC staff guidance for robo-advisers requires disclosing algorithm use and when it may be overridden ([SEC IM Guidance 2017-02](https://SEC.gov/investment/im-guidance-2017-02.pdf); [press release](https://www.sec.gov/newsroom/press-releases/2017-52)). Exams have focused on advertising, cybersecurity and Reg S-P privacy ([Sidley summary](https://www.sidley.com/en/insights/newsupdates/2021/11/sec-identifies-deficiencies-from-its-electronic-investment-advice-initiative)). |
| **Trading customer accounts** automatically | Adviser registration **plus** a registered broker-dealer partner for custody and execution (or your own broker-dealer licence and FINRA membership); suitability, best execution, books and records. |
| **India**: algo strategies for retail clients | SEBI's retail algo framework (circular of 4 Feb 2025, fully applicable from 1 Apr 2026, as reported): algos run through a registered broker, which is responsible for them; orders carry an exchange-issued algo ID; "black-box" strategy providers must be SEBI-registered Research Analysts; a self-built algo above roughly 10 orders/second needs exchange registration. Verify against the circular itself ([summary](https://bharathshiksha.com/articles-html/sebi-2025-algo-trading-circular-explainer.html), [broker guide](https://mutwolabs.com/blog/sebi-algo-trading-framework-2026-broker-guide)). |
| **EU/UK** | MiFID II / FCA authorisation for investment advice or portfolio management; algorithmic-trading controls (RTS 6). |

Also required in every case: KYC/AML, suitability or appropriateness assessments, risk disclosures, complaints handling, record retention, and an independent **model-risk** validation of the strategy.

### 3.2 Data licensing (often overlooked)

`yfinance` scrapes Yahoo Finance, whose terms are aimed at personal use. **A commercial product needs a licensed market-data feed** (for example your broker partner's data API, a commercial market-data vendor, or exchange feeds), with redistribution rights for anything shown to customers. The loader is isolated in `data/loaders.py`, so swapping the source is a contained change.

### 3.3 Engineering for a customer-facing service

| Area | Needed beyond this repo |
|---|---|
| Identity | Authentication, per-customer authorisation, multi-tenancy, MFA for admins |
| Secrets | A secrets manager (cloud KMS / Vault), key rotation, per-environment credentials |
| Reliability | Job orchestration with retries and alerting, SLOs, backups of state and audit logs, runbooks, on-call |
| Observability | Structured logs shipped centrally, metrics (P&L, exposure, rejects, latency), drift dashboards, alerts on kill-switch and risk breaches |
| Security | Dependency scanning (Dependabot / `pip-audit`), container scanning, least-privilege CI tokens, pen testing, SOC 2-style controls if you hold customer data |
| Change control | Model registry with approvals; no model reaches customers without validation sign-off; full lineage from data → model → decision (already started: run directory and audit log) |
| Customer protection | Per-customer limits, a global kill switch, circuit breakers on market-wide events, clear "this is a simulation" labelling wherever simulated numbers appear |

## 4. Recommended path

1. **Now:** publish the read-only dashboard (simulated results, disclaimers) as a portfolio or research demo. See the README "Deploy the dashboard" section.
2. **Next 3–6 months:** run the paper loop daily, and improve the signal using [RESEARCH.md](RESEARCH.md). Track the gap between paper and backtest results.
3. **Only if the results justify it:** get legal advice on the business model in §3.1, license data (§3.2), and partner with a regulated broker that offers an API and handles custody. At that point, live execution would be a new, separately reviewed adapter behind the same `Broker` interface and risk manager. It should not be a config flag on this codebase.
