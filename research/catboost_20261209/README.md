# Alternative predictive models — retrospective study

No production models were replaced. The final historical period has already been exposed to model development; it is not a fresh holdout. These are one-position, fixed-horizon, close-to-close research returns after assumed round-trip costs, not the live portfolio.

CatBoost and return regression were specified before this run. Ridge uses alpha=100, fit-only median imputation/scaling, all valid forward returns (including neutral moves), and a separate calibration window for event probabilities. Entries require predicted return to cover costs plus a buffer selected only on the policy-tuning window. CatBoost uses 200 ordered trees of depth 3, learning rate 0.03 and L2 regularization 10, with chronological input order and one worker. No test-period hyperparameter search was performed.

| Symbol | Candidate | Status | Walk-forward return | Historical test return | Walk-forward Brier skill | Return MSE skill |
|---|---|---|---:|---:|---:|---:|
| SPY | catboost | completed | -2.94% | -3.01% | -0.060 | — |
| AAPL | catboost | completed | -1.42% | -8.65% | -0.005 | — |
| NVDA | catboost | insufficient_evidence | — | — | — | — |
| ABBV | catboost | completed | -4.11% | 0.00% | -0.057 | — |
| PLTR | catboost | insufficient_evidence | — | — | — | — |

Brier skill compares event probabilities with each fold's fit-only base rate; return MSE skill compares return forecasts with each fold's fit-only mean return. Positive skill is better; zero means no improvement. Return forecasts and event probabilities are stored separately. Cost stress at 20/30 basis points reuses the originally chosen signals and thresholds without retuning.

## Availability and evidence limits

- NVDA/catboost: Insufficient calibration evidence: fit classes={1: 181, 0: 11}, calibration classes={1: 37, 0: 3}; require at least five per calibration class
- PLTR/catboost: Insufficient calibration evidence: fit classes={1: 176, 0: 16}, calibration classes={1: 39, 0: 1}; require at least five per calibration class

Source snapshots, code hashes, runtime/dependency versions and predeclared settings are in manifest.json. Each completed candidate has saved walk-forward/test predictions, fold details, cost-stress results and any return-error metrics. Production defaults still use the original four comparison families. This command never promotes or saves an active trading artifact.

A model that fails to improve consistently across assets, periods, forecast-error baselines and costs should not replace XGBoost. This study alone cannot validate a replacement; the next independent evidence must come from genuinely later data or forward paper outcomes.
