# Daily and weekly research: five tradable symbols, broader training

The tradable universe remains NVDA, AAPL, SPY, ABBV and PLTR. Forty instruments provide additional training examples; none of the other instruments is bought in the simulated policy. This is separate daily-return research, not a drop-in replacement for the existing probability classifier or a replay of the full live strategy.

## Design and evidence limits

History: 2016 through December 9, 2026, fully adjusted SIP daily bars. Fixed current research universe, including surviving/liquid names selected today: historical universe-selection bias remains. PLTR history begins after its IPO; target symbols are suppressed until at least 126 fit observations exist.

Features: fixed normalized 1/5/21/63-session returns, 21-session volatility, moving-average displacement, trailing drawdown, candle range, relative volume, SPY returns and relative return, plus symbol indicators. The same Ridge/CatBoost settings are used with five-only versus broader training. No historical-test hyperparameter or threshold search.

Targets: next regular open to next regular close (one session), or next regular open to the fifth regular close (five sessions). All symbols share chronological boundaries; forward-label endpoints are purged before tuning/evaluation. A 252-session preceding tuning window qualifies each symbol, requiring ten trades, positive net return at assumed 10-bps round-trip cost and drawdown no worse than -20%.

Four expanding historical windows cover 2020, 2021, 2022 and 2023-2024. The final retrospective test covers January 2025 through December 9, 2026. Parts of this period were already inspected in prior research, so this is not fresh independent validation. The nominal prospective evaluation starts December 11, 2026; no future observations are claimed.

Data availability correction: the provisional close+5-minute timestamp was corrected to 00:20 New York on the following calendar day, allowing the final source daily candle, including extended-session volume and delayed historical data, to be available before the next-open entry. Features, fit/tune/test rows, predictions and simulated entries are unchanged. protocol_original.json preserves the provisional metadata; protocol.json records the correction.

Portfolio: long-only top two qualified forecasts above 15bps, 50% budget per slot including entry costs; unused slots remain cash. One fixed-horizon cycle at a time. Cash earns zero. Daily adjusted-close marking captures losses while positions remain open. No fee borrowing, shorts or leverage. Transaction-cost assumptions are split across buys/sells and are not an Alpaca fee schedule. Actual opening-auction fills, market impact, taxes and the bot risk/exit engine are not replayed.

The original closed-cycle approximations are retained under portfolios in results.json. marked_portfolios, daily_nav.csv and trade_ledger.csv contain the audited daily-marked, fully funded calculations. Use these audited values for interpretation.

## Retrospective 2025-2026 portfolio results

Returns are cumulative over the test period, not annualized or live performance. Risk/cash exposure differs between the policies and benchmarks.

| Horizon | Training/model | Net return 10bps | Net return 20bps | Daily NAV max drawdown | Position entries |
|---|---|---:|---:|---:|---:|
| 1 sessions | pooled_broad_catboost | +13.80% | +6.75% | -26.62% | 128 |
| 1 sessions | pooled_broad_ridge | -3.81% | -17.98% | -36.82% | 319 |
| 1 sessions | pooled_five_catboost | +49.03% | +43.53% | -11.80% | 75 |
| 1 sessions | pooled_five_ridge | -19.30% | -30.99% | -31.31% | 313 |
| 5 sessions | pooled_broad_catboost | +143.83% | +121.95% | -17.20% | 188 |
| 5 sessions | pooled_broad_ridge | +33.21% | +21.86% | -32.02% | 178 |
| 5 sessions | pooled_five_catboost | +27.32% | +15.84% | -24.04% | 189 |
| 5 sessions | pooled_five_ridge | +11.36% | +1.73% | -35.92% | 181 |

## Earlier walk-forward portfolio results (2020-2024)

| Horizon | Training/model | Net return 10bps | Daily NAV max drawdown | Position entries |
|---|---|---:|---:|---:|
| 1 sessions | pooled_broad_catboost | +31.26% | -10.58% | 171 |
| 1 sessions | pooled_broad_ridge | +2.41% | -17.30% | 250 |
| 1 sessions | pooled_five_catboost | +41.40% | -4.73% | 156 |
| 1 sessions | pooled_five_ridge | +18.41% | -25.26% | 405 |
| 5 sessions | pooled_broad_catboost | +11.01% | -34.84% | 284 |
| 5 sessions | pooled_broad_ridge | -23.38% | -48.46% | 273 |
| 5 sessions | pooled_five_catboost | +2.50% | -26.72% | 276 |
| 5 sessions | pooled_five_ridge | -37.70% | -50.89% | 174 |

## Benchmarks in the same 2025-2026 period

SPY buy-and-hold is separate from the SPY next-open/fixed-exit benchmark. The latter repeatedly pays costs and can exclude overnight returns; it must not be presented as SPY market performance. Five-stock buy-and-hold uses current allowed assets and has the same retrospective selection limitation.

| Horizon | SPY buy-and-hold | Five-stock buy-and-hold | Fixed-cycle SPY | Fixed-cycle equal-weight five | Momentum top two |
|---|---:|---:|---:|---:|---:|
| 1 sessions | +25.66% | +57.81% | -36.08% | -22.11% | -7.52% |
| 5 sessions | +25.66% | +57.81% | +7.02% | +17.57% | -1.33% |

## Forecast quality

MSE skill is relative to each symbol's preceding fit-window mean. Positive values indicate lower error. Forecast skill, portfolio ranking and net profit are different checks.

| Horizon | Candidate | Symbols beating mean in historical test | Macro MSE skill |
|---|---|---:|---:|
| 1 sessions | pooled_broad_catboost | 5/5 | +2.61% |
| 1 sessions | pooled_broad_ridge | 3/5 | +0.33% |
| 1 sessions | pooled_five_catboost | 4/5 | +2.28% |
| 1 sessions | pooled_five_ridge | 3/5 | +0.02% |
| 5 sessions | pooled_broad_catboost | 4/5 | +0.18% |
| 5 sessions | pooled_broad_ridge | 3/5 | +0.16% |
| 5 sessions | pooled_five_catboost | 4/5 | +0.66% |
| 5 sessions | pooled_five_ridge | 2/5 | -0.41% |

## Research judgment and next step

The next-day CatBoost pair is promising enough for a frozen prospective shadow comparison. Five-only training has the stronger historical portfolio return in this setup; broader training improves some forecast scores. This is evidence against assuming that a larger training pool always gives the better strategy.

The broad five-session CatBoost result is much stronger in 2025-2026 than in earlier windows, where drawdown is substantial. Treat it as lower-confidence regime-dependent research; do not choose it because its latest return is the largest.

Two next-day CatBoost checkpoints are saved under frozen_candidates/. Each exactly reproduces all 2,425 saved historical-test forecasts. They retain the tested fit weights and preceding tuning qualification; they were not refitted on 2025-2026 after selection. These expected-return artifacts are isolated, shadow-only, and incompatible with the existing production classifier schema. No active models or trade weights were replaced.

A rolling-refit policy and the live bot portfolio/stop/exit rules have not been validated by this experiment. Good retrospective returns are a research lead; new forward results, paper integration and execution validation are required before promotion.

## Using the shadow scorer

Current data snapshots end December 9. The saved example is explicitly a historical preview, not forward evidence. Obtain a new completed daily snapshot before scoring a later date. With delayed historical SIP, wait until 00:20 New York following the feature day. The preparer filters incomplete bars, and the scorer refuses stale feature dates.

```bash
python prepare_daily_research_panel.py --output-dir research/daily_panel_forward_NEW --end-date 2026-12-11
python score_daily_research_candidate.py --candidate research/daily_broad_training_20261210/frozen_candidates/pooled_five_catboost.pkl --data-dir research/daily_panel_forward_NEW --asof 2026-12-10 --output research/daily_broad_training_20261210/forward/20261210_five.json
```

The example forward dates require completed future data; they are commands to run when available, not results produced here. Run the broader checkpoint as the paired control. The scorer records expected returns, qualification, hypothetical top-two choices and generation time. It submits no orders and labels late-generated historical previews separately.

## Files

- protocol.json / protocol_original.json: fixed design, historical-selection limits and availability correction.
- results.json / comparison.csv: forecasts, qualification and both preliminary/audited portfolio calculations.
- predictions.csv: out-of-fold and retrospective-test forecasts with actual next-open entry times.
- daily_nav.csv / trade_ledger.csv: daily equity and fully funded transactions.
- frozen_candidates/manifest.json: checkpoint hashes and exact prediction-reproduction counts.
- verification.json: source, alignment, causality and unchanged-active-model checks.


Verification: 71 focused tests passed. All 121 active model hashes remain unchanged. Detailed causality, source and accounting checks are recorded in verification.json.
