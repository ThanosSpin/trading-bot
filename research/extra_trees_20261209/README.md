# Alternative predictive models — retrospective study

No production models were replaced. The final historical period has already been exposed to model development; it is not a fresh holdout. These are one-position, fixed-horizon, close-to-close research returns after assumed round-trip costs, not the live portfolio.

Candidate settings were specified before this run. Ridge uses alpha=100 and fit-only median imputation/scaling. Extra Trees uses 300 trees, depth 4, minimum leaf size 20, half the features per split, no bootstrap, seed 42 and one worker, with fit-only median imputation. Return models use all valid forward returns (including neutral moves) and a separate calibration window for event probabilities. Entries require predicted return to cover costs plus a buffer selected only on the policy-tuning window. CatBoost uses 200 ordered trees of depth 3, learning rate 0.03 and L2 regularization 10, with chronological input order and one worker. No test-period hyperparameter search was performed.

| Symbol | Candidate | Status | Walk-forward return | Historical test return | Walk-forward Brier skill | Return MSE skill |
|---|---|---|---:|---:|---:|---:|
| SPY | extra_trees_return | completed | -3.54% | 0.32% | -0.011 | -0.021 |
| SPY | ridge_return | completed | 2.56% | -2.26% | -0.041 | -0.312 |
| SPY | xgb | completed | 12.00% | 5.07% | -0.058 | — |
| AAPL | extra_trees_return | completed | 11.80% | 0.00% | -0.040 | -0.018 |
| AAPL | ridge_return | completed | 35.44% | 10.20% | -0.003 | -0.117 |
| AAPL | xgb | completed | 5.95% | 2.58% | -0.032 | — |
| NVDA | extra_trees_return | completed | 41.62% | -0.91% | -0.116 | -0.028 |
| NVDA | ridge_return | completed | 43.81% | -4.89% | -0.108 | -0.368 |
| NVDA | xgb | insufficient_evidence | — | — | — | — |
| ABBV | extra_trees_return | completed | -3.25% | 0.00% | -0.093 | -0.128 |
| ABBV | ridge_return | completed | -1.57% | 0.28% | -0.110 | -0.378 |
| ABBV | xgb | completed | -32.76% | 3.64% | -0.127 | — |
| PLTR | extra_trees_return | completed | 42.44% | 0.23% | -0.089 | 0.003 |
| PLTR | ridge_return | completed | 43.82% | 11.17% | -0.071 | -2.561 |
| PLTR | xgb | insufficient_evidence | — | — | — | — |

Brier skill compares event probabilities with each fold's fit-only base rate; return MSE skill compares return forecasts with each fold's fit-only mean return. Positive skill is better; zero means no improvement. Return forecasts and event probabilities are stored separately. Cost stress at 20/30 basis points reuses the originally chosen signals and thresholds without retuning.

## Availability and evidence limits

- NVDA/xgb: Insufficient calibration evidence: fit classes={1: 181, 0: 11}, calibration classes={1: 37, 0: 3}; require at least five per calibration class
- PLTR/xgb: Insufficient calibration evidence: fit classes={1: 176, 0: 16}, calibration classes={1: 39, 0: 1}; require at least five per calibration class

Source snapshots, code hashes, runtime/dependency versions and predeclared settings are in manifest.json. Each completed candidate has saved walk-forward/test predictions, fold details, cost-stress results and any return-error metrics. Production defaults still use the original four comparison families. This command never promotes or saves an active trading artifact.

A model that fails to improve consistently across assets, periods, forecast-error baselines and costs should not replace XGBoost. This study alone cannot validate a replacement; the next independent evidence must come from genuinely later data or forward paper outcomes.
