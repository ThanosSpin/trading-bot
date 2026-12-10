# Regular-hours sector-feature ablation

A paired comparison of the existing 20 features against the same features plus four fixed sector indicators. Ridge and CatBoost settings, one-hour targets, chronological date windows, fit-only scaling, fixed entry threshold, tuning qualification and cost assumptions are unchanged. No live models were changed.

## Result summary

| Model | Symbols with lower error after adding sector features | Original macro MSE skill | Sector macro MSE skill |
|---|---:|---:|---:|
| pooled_ridge | 3/5 | -3.84% | -4.14% |
| pooled_catboost | 3/5 | -2.14% | -2.73% |

Across all model/feature/symbol holdout policies, 0 qualified trades were executed. Counts combine separate research policies and are not a portfolio simulation.

In this run, added sector features yield mixed per-symbol effects and worse macro forecast skill for both model families. PLTR CatBoost improves in the final historical block but remains worse than baseline in aggregate walk-forward scoring; its preceding tuning policy does not qualify. This does not establish a stable tradable advantage.

## Design

Added block: sector 4-bar return; asset minus sector 4-bar return; sector minus SPY 4-bar return; sector 8-bar volatility. Proxies: NVDA -> SMH, AAPL/PLTR -> XLK, ABBV -> XLV. SPY uses itself as a market-reference control; this adds no independent sector information for SPY. These are fixed research choices, not historical sector-membership claims.

Sector indicators use only completed regular-session bars, with rolling windows reset each market date. Both feature sets use the exact same rows after sector warm-up/availability filtering. The initial eight regular bars are excluded; earliest decisions are typically 11:45 New York. Results therefore apply to this matched midday/afternoon opportunity set, not the whole regular session or the previous all-session experiment.

ETF bars are open-labelled. Their data become available at bar close, matching asset feature availability. Missing or non-contiguous benchmark windows are excluded; no future filling or silent neutral values. All models receive the same input rows and labels within every window. Returns are one-hour close-to-close research outcomes, not an execution replay.

Entry threshold remains predicted gross return >15 bps. A symbol trades only if its preceding tuning window has >=3 trades, positive net return at 10-bps round-trip cost and drawdown >=-20%. The 20-bps stress test does not retune predictions, qualification or thresholds. Classifier calibration settings remain untouched.

The data and holdout were examined previously. This is exploratory ablation evidence, not fresh independent validation. No hyperparameters or feature selection were searched after seeing these results.

## Holdout forecast comparison

Positive MSE skill beats the fit-only per-symbol mean-return baseline. Positive paired MSE improvement means lower prediction error after adding sector features. Neither by itself establishes a tradable advantage.

| Model | Symbol | Original MSE skill | Sector MSE skill | Paired MSE improvement | Original trades | Sector trades | Original return | Sector return | Sector return at 20 bps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled_ridge | NVDA | -5.16% | -4.71% | +0.42% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_ridge | AAPL | -1.07% | -2.57% | -1.49% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_ridge | SPY | -6.35% | -6.35% | +0.00% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_ridge | ABBV | -4.29% | -4.73% | -0.42% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_ridge | PLTR | -2.35% | -2.32% | +0.03% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_catboost | NVDA | -2.16% | -0.87% | +1.27% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_catboost | AAPL | -2.01% | -10.82% | -8.63% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_catboost | SPY | -9.54% | -6.05% | +3.19% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_catboost | ABBV | +1.94% | +1.09% | -0.87% | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_catboost | PLTR | +1.10% | +3.01% | +1.93% | 0 | 0 | +0.00% | +0.00% | +0.00% |

## Walk-forward stability

| Model | Symbol | Feature set | Aggregate MSE skill | Folds beating mean | Trades | Net return 10 bps |
|---|---|---|---:|---:|---:|---:|
| pooled_catboost | AAPL | original | -4.25% | 3/4 | 0 | +0.00% |
| pooled_catboost | ABBV | original | -3.08% | 1/4 | 0 | +0.00% |
| pooled_catboost | NVDA | original | -0.55% | 1/4 | 0 | +0.00% |
| pooled_catboost | PLTR | original | -5.60% | 1/4 | 0 | +0.00% |
| pooled_catboost | SPY | original | -1.87% | 2/4 | 0 | +0.00% |
| pooled_catboost | AAPL | sector | -3.03% | 1/4 | 0 | +0.00% |
| pooled_catboost | ABBV | sector | -1.63% | 0/4 | 0 | +0.00% |
| pooled_catboost | NVDA | sector | -2.57% | 0/4 | 0 | +0.00% |
| pooled_catboost | PLTR | sector | -5.86% | 1/4 | 0 | +0.00% |
| pooled_catboost | SPY | sector | -3.39% | 1/4 | 0 | +0.00% |
| pooled_ridge | AAPL | original | -1.68% | 1/4 | 0 | +0.00% |
| pooled_ridge | ABBV | original | -2.65% | 1/4 | 0 | +0.00% |
| pooled_ridge | NVDA | original | -3.90% | 0/4 | 0 | +0.00% |
| pooled_ridge | PLTR | original | -5.59% | 1/4 | 4 | -1.15% |
| pooled_ridge | SPY | original | -2.86% | 1/4 | 0 | +0.00% |
| pooled_ridge | AAPL | sector | -0.28% | 2/4 | 1 | -0.16% |
| pooled_ridge | ABBV | sector | -3.71% | 1/4 | 0 | +0.00% |
| pooled_ridge | NVDA | sector | -4.93% | 1/4 | 0 | +0.00% |
| pooled_ridge | PLTR | sector | -6.19% | 1/4 | 0 | +0.00% |
| pooled_ridge | SPY | sector | -2.93% | 1/4 | 0 | +0.00% |

## Reading the result

Judge sector features against both the paired original-feature control and the simple mean forecast. Do not select a favorable symbol after inspecting this historical holdout. Zero trades mean abstention. Per-symbol strategy returns must not be added as a portfolio return. Any proposed next change needs predeclared inputs/rules and reserved or new forward evaluation.

## Files

- protocol.json: frozen feature block, parameters, source hashes and date windows; written before fitting.
- results.json: per-symbol and fold metrics, prior-window qualification and purged boundaries.
- comparison.csv and predictions.csv: exact paired forecasts and policy results.
- verification.json: timestamp/label/endpoint alignment, unchanged inputs and active artifacts.

Verification: 63 focused tests passed. All four model/feature combinations used identical evaluation timestamps, targets, endpoints and fit-only baseline predictions. All 20 purged fit/tuning/evaluation boundary records passed. Eight source files and all 121 active model hashes remained unchanged. No network requests or promotions occurred. See verification.json.

Reproduce into an unused directory:

```bash
python evaluate_sector_features.py --output-dir research/sector_features_NEW
```
