# Pooled one-hour return experiment

Four candidates were fitted using the same offline 180-day SIP inputs, fixed features and shared calendar splits. No active models were replaced. This is exploratory historical research, not a promotion decision.

## Findings

Pooling improved CatBoost holdout forecast error relative to separate CatBoost models on all five symbols. It improved Ridge on four of five. However, all 20 model/symbol holdout combinations had negative MSE skill against their fit-only per-symbol mean forecast. No candidate establishes a reliable predictive advantage.

The qualified trading policy mostly abstained. The per-symbol NVDA candidates and pooled CatBoost NVDA candidate still suffered substantial holdout losses after costs. Pooled CatBoost AAPL had a very small gain on only five trades. These results do not justify promotion.

## Frozen design

Features: returns over 1/4/8 bars, 8-bar volatility, relative candle range/body, log volume relative to the preceding 20 bars, session VWAP displacement, SPY 4-bar return, relative 4-bar return, and time sine/cosine; plus fixed symbol/session one-hot indicators. No hard momentum/mean-reversion routing and no neutral-return removal. Rolling calculations use past/current completed bars only; normalizers fit the fit window only.

Bars are labelled by their opening timestamp. Features become available 15 minutes later at bar close. The target ends at the close four bars later, with an exact one-hour interval and no missing intervening bars or session crossing. This still assumes execution at the observed close and requires paper execution validation.

Date boundaries are shared across symbols. Fit outcomes are purged before tuning, and tuning outcomes before evaluation. The last 20% of market dates form the retrospective holdout; expanding walk-forward evaluation uses four earlier windows. A pooled row from one symbol cannot be trained on a later date than another symbol being evaluated.

The continuous target needs no class-probability calibration. Existing classifier minimums remain unchanged. The fixed entry rule requires a predicted gross return above 15 bps. A symbol qualifies only if the preceding tuning window has at least three simulated trades, positive net return at 10-bps costs, and drawdown no worse than -20%. There is no threshold search or post-result parameter selection.

Pooled fits use all available symbol rows with equal row weights; correlated symbols are not independent samples and ABBV has fewer observations. Ridge alpha=100. CatBoost uses 300 depth-3 trees, learning rate .03, L2=10, ordered/time-preserving settings, seed 42, one thread. All candidates share the same 20 input columns.

## Holdout forecast error

Positive MSE skill would beat the fit-only per-symbol mean-return forecast. Values below zero are worse. The macro average weights the five symbols equally.

| Candidate | Symbols beating mean baseline | Macro MSE skill |
|---|---:|---:|
| per_symbol_ridge | 0/5 | -8.09% |
| pooled_ridge | 0/5 | -5.14% |
| per_symbol_catboost | 0/5 | -6.96% |
| pooled_catboost | 0/5 | -3.17% |

## Holdout by symbol

Returns assume a separate non-overlapping long position per symbol at fixed 10-bps round-trip costs. They are not a combined portfolio. Zero trades means abstention, not success. The 20-bps stress test keeps forecasts, thresholds and qualification fixed.

| Candidate | Symbol | MSE skill | Qualified trades | Net return 10 bps | Net return 20 bps | Unguarded return 10 bps |
|---|---|---:|---:|---:|---:|---:|
| per_symbol_catboost | AAPL | -7.23% | 0 | +0.00% | +0.00% | -6.06% |
| per_symbol_catboost | ABBV | -12.63% | 0 | +0.00% | +0.00% | -9.65% |
| per_symbol_catboost | NVDA | -3.78% | 106 | -21.13% | -29.08% | -21.13% |
| per_symbol_catboost | PLTR | -5.18% | 0 | +0.00% | +0.00% | -12.14% |
| per_symbol_catboost | SPY | -6.01% | 0 | +0.00% | +0.00% | +0.00% |
| per_symbol_ridge | AAPL | -8.15% | 0 | +0.00% | +0.00% | -2.01% |
| per_symbol_ridge | ABBV | -18.53% | 0 | +0.00% | +0.00% | -10.24% |
| per_symbol_ridge | NVDA | -4.34% | 164 | -21.12% | -33.07% | -21.12% |
| per_symbol_ridge | PLTR | -6.68% | 0 | +0.00% | +0.00% | -10.09% |
| per_symbol_ridge | SPY | -2.75% | 0 | +0.00% | +0.00% | +0.00% |
| pooled_catboost | AAPL | -4.30% | 5 | +0.09% | -0.41% | +0.09% |
| pooled_catboost | ABBV | -2.97% | 0 | +0.00% | +0.00% | -0.08% |
| pooled_catboost | NVDA | -0.78% | 73 | -26.25% | -31.47% | -26.25% |
| pooled_catboost | PLTR | -2.83% | 0 | +0.00% | +0.00% | -8.84% |
| pooled_catboost | SPY | -4.94% | 0 | +0.00% | +0.00% | -1.61% |
| pooled_ridge | AAPL | -6.34% | 0 | +0.00% | +0.00% | -1.72% |
| pooled_ridge | ABBV | -6.15% | 0 | +0.00% | +0.00% | -1.84% |
| pooled_ridge | NVDA | -2.79% | 0 | +0.00% | +0.00% | -27.87% |
| pooled_ridge | PLTR | -3.97% | 0 | +0.00% | +0.00% | -2.84% |
| pooled_ridge | SPY | -6.43% | 0 | +0.00% | +0.00% | -2.97% |

## Walk-forward stability

A positive return on a small number of historical trades is not sufficient. Fold counts below refer to positive forecast skill, not positive trading return.

| Candidate | Symbol | Aggregate MSE skill | Folds with positive skill | Qualified trades | Net return 10 bps |
|---|---|---:|---:|---:|---:|
| per_symbol_catboost | AAPL | +0.09% | 3/4 | 22 | +1.28% |
| per_symbol_catboost | ABBV | -5.80% | 1/4 | 0 | +0.00% |
| per_symbol_catboost | NVDA | +0.05% | 2/4 | 13 | +1.84% |
| per_symbol_catboost | PLTR | -6.09% | 0/4 | 34 | -5.31% |
| per_symbol_catboost | SPY | +0.08% | 2/4 | 0 | +0.00% |
| per_symbol_ridge | AAPL | -0.22% | 3/4 | 0 | +0.00% |
| per_symbol_ridge | ABBV | -4.50% | 0/4 | 1 | -0.26% |
| per_symbol_ridge | NVDA | -0.08% | 2/4 | 13 | +2.94% |
| per_symbol_ridge | PLTR | -6.43% | 0/4 | 25 | -12.96% |
| per_symbol_ridge | SPY | -0.38% | 2/4 | 0 | +0.00% |
| pooled_catboost | AAPL | -0.30% | 2/4 | 3 | -0.09% |
| pooled_catboost | ABBV | -0.87% | 2/4 | 0 | +0.00% |
| pooled_catboost | NVDA | -1.67% | 2/4 | 4 | +3.45% |
| pooled_catboost | PLTR | -2.23% | 2/4 | 4 | -3.26% |
| pooled_catboost | SPY | -1.21% | 1/4 | 0 | +0.00% |
| pooled_ridge | AAPL | -0.78% | 1/4 | 4 | -2.12% |
| pooled_ridge | ABBV | -3.82% | 1/4 | 5 | -2.67% |
| pooled_ridge | NVDA | -1.49% | 0/4 | 18 | +0.40% |
| pooled_ridge | PLTR | -3.38% | 1/4 | 11 | -7.03% |
| pooled_ridge | SPY | -1.94% | 0/4 | 0 | +0.00% |

## Interpretation and next decision

This experiment supports pooling as a way to reduce some forecast errors relative to separate fits. It does not show that these price/volume features reliably predict the next hour better than a simple historical mean. Increasing model complexity or repeatedly searching this holdout would not establish new evidence.

Keep these candidates out of live trading. A subsequent experiment should change a predeclared source of predictive information or the target horizon, and be assessed on reserved or new forward data. Before adding alternative data, audit that timestamped inputs would have been available at the decision time. No further model search was performed here.

The historical period was already inspected during earlier research, so the final block is a retrospective holdout, not independent validation. The 180-day span covers only 124 market dates. Session-specific results and individual folds can be small and must not be used to select a winner after inspection.

## Artifacts

- protocol.json: frozen parameters, features, source hashes and evaluation date windows; written before fitting.
- results.json: per-symbol, fold and session metrics plus tuning qualification and purged boundary records.
- comparison.csv: four-way forecast and policy comparison.
- predictions.csv: individual out-of-fold and retrospective holdout forecasts, baseline forecasts and qualification flags.
- sessions.csv: session results; targets never cross sessions in this experiment.

All 121 active model hashes remained unchanged.

Verification: 51 focused tests passed. All four candidates used identical evaluation timestamps, labels and endpoints for every symbol/window. All 20 fit/tuning/evaluation boundary records passed purging checks. All five source snapshot hashes and all 121 active model hashes remained unchanged. Details: verification.json.
