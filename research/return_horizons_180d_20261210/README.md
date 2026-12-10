# Return-horizon experiment

This offline experiment changes only the target horizon. Features, estimators, costs, entry threshold, tuning qualification and calendar windows are fixed. No active models are replaced.

## Protocol

- 30min and 120min: exactly two and eight contiguous 15-minute bars, respectively, within the same session.
- next_session: the following scheduled trading day's regular-session close, using the exact last 15-minute bar before that close. It is not today's close for premarket entries.
- Common entries exclude the final two hours of each session and any entry missing a next-session exit. Thus the results describe this matched opportunity set, not every possible 30-minute entry.
- Features are available at the current 15-minute bar close. All three horizons use the same common valid entry rows and the same latest-endpoint purging.
- All symbols share fit/tuning/evaluation market-date boundaries. Outcomes ending at or after the following boundary are purged, including test outcomes that would cross an evaluation fold or the holdout boundary.
- Fixed predicted gross entry threshold: 15 bps. Fixed qualification: at least three prior tuning trades, positive net return at 10-bps round-trip costs, drawdown no worse than -20%. No parameter or threshold search.
- Per-symbol fit-window mean-return forecasts are the baseline. A constant zero forecast is also reported as a second forecast baseline.
- Separate non-overlapping long positions per symbol. No combined portfolio return is claimed. Next-session positions can span overnight; session results attribute globally simulated entries to their entry session.
- Costs are stress-tested at 20 bps without retuning. Returns and raw errors across horizons differ in exposure and target variance and must not be ranked as equivalent strategies.
- Existing classifier calibration minimums remain unchanged. Continuous return regression uses no class-probability calibration.

The data was already examined during previous research. These are retrospective tests, not independent validation. Next-session labels share exit prices across many entry rows, and symbols are correlated; row counts are not counts of independent outcomes. Close-based execution remains optimistic and would need forward paper validation.

## Holdout summary

Positive MSE skill beats the fit-only per-symbol mean forecast. Macro skill weights the five symbols equally. A zero-trade result is abstention, not a successful trading model.

| Horizon | Candidate | Symbols beating mean baseline | Macro MSE skill | Symbols beating zero baseline | Positive net policies with >=10 trades |
|---|---|---:|---:|---:|---:|
| 30min | pooled_ridge | 0/5 | -3.84% | 0/5 | 0 |
| 30min | pooled_catboost | 0/5 | -2.35% | 0/5 | 0 |
| 120min | pooled_ridge | 0/5 | -8.97% | 0/5 | 0 |
| 120min | pooled_catboost | 0/5 | -3.94% | 0/5 | 0 |
| next_session | pooled_ridge | 2/5 | -1.68% | 0/5 | 0 |
| next_session | pooled_catboost | 0/5 | -2.33% | 1/5 | 0 |

## Holdout by symbol

| Horizon | Candidate | Symbol | MSE skill | Trades | Net return 10 bps | Net return 20 bps | Unguarded return 10 bps |
|---|---|---|---:|---:|---:|---:|---:|
| 120min | pooled_catboost | AAPL | -3.31% | 0 | +0.00% | +0.00% | -3.06% |
| 120min | pooled_catboost | ABBV | -3.70% | 0 | +0.00% | +0.00% | -3.99% |
| 120min | pooled_catboost | NVDA | -2.65% | 85 | -29.60% | -35.37% | -29.60% |
| 120min | pooled_catboost | PLTR | -5.47% | 0 | +0.00% | +0.00% | -14.19% |
| 120min | pooled_catboost | SPY | -4.55% | 0 | +0.00% | +0.00% | -3.69% |
| 120min | pooled_ridge | AAPL | -9.56% | 0 | +0.00% | +0.00% | -5.79% |
| 120min | pooled_ridge | ABBV | -7.80% | 0 | +0.00% | +0.00% | -4.82% |
| 120min | pooled_ridge | NVDA | -8.84% | 102 | -20.39% | -28.14% | -20.39% |
| 120min | pooled_ridge | PLTR | -7.80% | 0 | +0.00% | +0.00% | -10.29% |
| 120min | pooled_ridge | SPY | -10.82% | 0 | +0.00% | +0.00% | -4.91% |
| 30min | pooled_catboost | AAPL | -1.55% | 0 | +0.00% | +0.00% | +1.08% |
| 30min | pooled_catboost | ABBV | -3.38% | 0 | +0.00% | +0.00% | -0.82% |
| 30min | pooled_catboost | NVDA | -0.07% | 0 | +0.00% | +0.00% | +3.53% |
| 30min | pooled_catboost | PLTR | -1.79% | 29 | -2.65% | -5.44% | -2.65% |
| 30min | pooled_catboost | SPY | -4.96% | 0 | +0.00% | +0.00% | -0.40% |
| 30min | pooled_ridge | AAPL | -3.70% | 0 | +0.00% | +0.00% | +0.07% |
| 30min | pooled_ridge | ABBV | -3.83% | 1 | -0.94% | -1.04% | -0.94% |
| 30min | pooled_ridge | NVDA | -4.27% | 0 | +0.00% | +0.00% | -20.05% |
| 30min | pooled_ridge | PLTR | -2.63% | 0 | +0.00% | +0.00% | -6.22% |
| 30min | pooled_ridge | SPY | -4.73% | 0 | +0.00% | +0.00% | -0.83% |
| next_session | pooled_catboost | AAPL | -0.60% | 0 | +0.00% | +0.00% | +4.55% |
| next_session | pooled_catboost | ABBV | -0.09% | 0 | +0.00% | +0.00% | +2.19% |
| next_session | pooled_catboost | NVDA | -5.59% | 0 | +0.00% | +0.00% | -37.43% |
| next_session | pooled_catboost | PLTR | -0.18% | 0 | +0.00% | +0.00% | +4.83% |
| next_session | pooled_catboost | SPY | -5.22% | 0 | +0.00% | +0.00% | -7.52% |
| next_session | pooled_ridge | AAPL | +0.09% | 0 | +0.00% | +0.00% | +4.36% |
| next_session | pooled_ridge | ABBV | +2.00% | 0 | +0.00% | +0.00% | +0.40% |
| next_session | pooled_ridge | NVDA | -6.33% | 0 | +0.00% | +0.00% | -37.13% |
| next_session | pooled_ridge | PLTR | -1.56% | 0 | +0.00% | +0.00% | +4.83% |
| next_session | pooled_ridge | SPY | -2.59% | 0 | +0.00% | +0.00% | -6.57% |

## Holdout session breakdown

Trades are simulated across the complete symbol timeline before assigning them to their entry session. These counts sum separate symbol policies; no combined portfolio return is implied. Session slices are diagnostics and were not used to select or refit a policy.

| Horizon | Candidate | Entry session | Scored rows | Macro MSE skill | Qualified entries | Symbols with positive attributed return and >=10 entries |
|---|---|---|---:|---:|---:|---:|
| 30min | pooled_ridge | premarket | 1365 | -3.04% | 0 | 0 |
| 30min | pooled_ridge | regular | 2100 | -4.08% | 1 | 0 |
| 30min | pooled_ridge | after_hours | 777 | -3.55% | 0 | 0 |
| 30min | pooled_catboost | premarket | 1365 | -2.63% | 4 | 0 |
| 30min | pooled_catboost | regular | 2100 | -2.63% | 24 | 0 |
| 30min | pooled_catboost | after_hours | 777 | +0.43% | 1 | 0 |
| 120min | pooled_ridge | premarket | 1365 | -4.87% | 35 | 1 |
| 120min | pooled_ridge | regular | 2100 | -12.47% | 49 | 0 |
| 120min | pooled_ridge | after_hours | 777 | -15.59% | 18 | 0 |
| 120min | pooled_catboost | premarket | 1365 | -3.01% | 28 | 0 |
| 120min | pooled_catboost | regular | 2100 | -4.74% | 44 | 0 |
| 120min | pooled_catboost | after_hours | 777 | -5.45% | 13 | 1 |
| next_session | pooled_ridge | premarket | 1365 | -0.35% | 0 | 0 |
| next_session | pooled_ridge | regular | 2100 | -2.62% | 0 | 0 |
| next_session | pooled_ridge | after_hours | 777 | +2.54% | 0 | 0 |
| next_session | pooled_catboost | premarket | 1365 | -6.25% | 0 | 0 |
| next_session | pooled_catboost | regular | 2100 | -0.69% | 0 | 0 |
| next_session | pooled_catboost | after_hours | 777 | +0.71% | 0 | 0 |

## Walk-forward stability

| Horizon | Candidate | Symbol | Aggregate MSE skill | Folds beating mean baseline | Trades | Net return 10 bps |
|---|---|---|---:|---:|---:|---:|---:|
| 120min | pooled_catboost | AAPL | -1.65% | 1/4 | 16 | -3.25% |
| 120min | pooled_catboost | ABBV | -4.79% | 1/4 | 0 | +0.00% |
| 120min | pooled_catboost | NVDA | -3.92% | 1/4 | 37 | +4.88% |
| 120min | pooled_catboost | PLTR | -8.68% | 0/4 | 21 | -6.30% |
| 120min | pooled_catboost | SPY | -1.99% | 1/4 | 0 | +0.00% |
| 120min | pooled_ridge | AAPL | -4.94% | 0/4 | 19 | +2.43% |
| 120min | pooled_ridge | ABBV | -9.07% | 1/4 | 11 | -4.41% |
| 120min | pooled_ridge | NVDA | -2.76% | 1/4 | 9 | -3.32% |
| 120min | pooled_ridge | PLTR | -5.79% | 0/4 | 0 | +0.00% |
| 120min | pooled_ridge | SPY | -2.87% | 1/4 | 0 | +0.00% |
| 30min | pooled_catboost | AAPL | -0.88% | 1/4 | 0 | +0.00% |
| 30min | pooled_catboost | ABBV | -1.31% | 0/4 | 0 | +0.00% |
| 30min | pooled_catboost | NVDA | -0.71% | 1/4 | 0 | +0.00% |
| 30min | pooled_catboost | PLTR | -3.64% | 0/4 | 12 | -2.70% |
| 30min | pooled_catboost | SPY | -0.86% | 0/4 | 0 | +0.00% |
| 30min | pooled_ridge | AAPL | -0.77% | 2/4 | 0 | +0.00% |
| 30min | pooled_ridge | ABBV | -2.42% | 1/4 | 0 | +0.00% |
| 30min | pooled_ridge | NVDA | -0.57% | 1/4 | 1 | -0.72% |
| 30min | pooled_ridge | PLTR | -2.30% | 0/4 | 9 | -1.44% |
| 30min | pooled_ridge | SPY | -2.17% | 0/4 | 0 | +0.00% |
| next_session | pooled_catboost | AAPL | -1.87% | 3/4 | 32 | -3.69% |
| next_session | pooled_catboost | ABBV | -6.53% | 1/4 | 18 | +5.60% |
| next_session | pooled_catboost | NVDA | -7.77% | 0/4 | 0 | +0.00% |
| next_session | pooled_catboost | PLTR | -2.37% | 1/4 | 32 | -14.02% |
| next_session | pooled_catboost | SPY | -4.39% | 1/4 | 3 | -0.02% |
| next_session | pooled_ridge | AAPL | -1.37% | 1/4 | 20 | +2.81% |
| next_session | pooled_ridge | ABBV | -5.23% | 2/4 | 18 | +2.33% |
| next_session | pooled_ridge | NVDA | -3.55% | 2/4 | 0 | +0.00% |
| next_session | pooled_ridge | PLTR | -1.93% | 1/4 | 33 | -14.95% |
| next_session | pooled_ridge | SPY | -8.88% | 0/4 | 6 | -0.37% |

## Decision

This run has 0 model/symbol holdout policies with positive net return and at least ten qualified trades at 10-bps costs. This is a descriptive screen, not a promotion rule or evidence of statistical significance.

Small improvements over a fitted mean can coexist with worse error than a zero-return forecast, and abstention is not predictive success. Next-session positions must qualify on preceding tuning outcomes; their final evaluation returns must never override a failed qualification.

The bounded horizon experiment should be judged as a complete set. Do not select a favorable horizon, symbol or session from this examined data and present it as independent validation. If no stable forecast and policy advantage remains, stop algorithm searches on this feature set. A subsequent experiment needs a predeclared new information source and reserved or new forward evaluation data.


## Files

- protocol.json: written before fitting; fixed horizons, dates, source hashes and parameters.
- results.json: per-symbol, fold and session metrics and preceding-window qualification.
- predictions.csv: frozen predictions, baseline forecasts, target endpoints and qualification flags.
- comparison.csv and sessions.csv: readable model and session comparisons.
- verification.json: alignment, endpoint, source and active-artifact checks.

Verification: 55 focused tests passed. All six horizon/candidate combinations used identical entry timestamps. All 30 fit/tuning/evaluation boundary records passed latest-endpoint purging checks, and evaluation outcomes stayed inside their assigned windows. All five source snapshot hashes and all 121 active model hashes remained unchanged. Details: verification.json.
