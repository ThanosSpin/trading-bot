# Alternative predictive models — retrospective study

No production models were replaced. The final historical period has already been exposed to model development; it is not a fresh holdout. These are one-position, fixed-horizon, close-to-close research returns after assumed round-trip costs, not the live portfolio.

CatBoost and return regression were specified before this run. Ridge uses alpha=100, fit-only median imputation/scaling, all valid forward returns (including neutral moves), and a separate calibration window for event probabilities. Entries require predicted return to cover costs plus a buffer selected only on the policy-tuning window. CatBoost uses 200 ordered trees of depth 3, learning rate 0.03 and L2 regularization 10, with chronological input order and one worker. No test-period hyperparameter search was performed.

| Symbol | Candidate | Status | Walk-forward return | Historical test return | Walk-forward Brier skill | Return MSE skill |
|---|---|---|---:|---:|---:|---:|
| SPY | xgb | completed | 12.00% | 5.07% | -0.058 | — |
| SPY | shallow_xgb | completed | 21.84% | -5.06% | -0.006 | — |
| SPY | logistic | completed | -11.22% | -11.51% | -0.034 | — |
| SPY | constant | completed | -2.90% | 0.00% | 0.000 | — |
| SPY | catboost | dependency_unavailable | — | — | — | — |
| SPY | ridge_return | completed | 2.56% | -2.26% | -0.041 | -0.312 |
| AAPL | xgb | completed | 5.95% | 2.58% | -0.032 | — |
| AAPL | shallow_xgb | completed | -11.36% | 10.07% | -0.009 | — |
| AAPL | logistic | completed | 0.96% | 0.00% | -0.086 | — |
| AAPL | constant | completed | 4.67% | 0.00% | 0.000 | — |
| AAPL | catboost | dependency_unavailable | — | — | — | — |
| AAPL | ridge_return | completed | 35.44% | 10.20% | -0.003 | -0.117 |
| NVDA | xgb | insufficient_evidence | — | — | — | — |
| NVDA | shallow_xgb | insufficient_evidence | — | — | — | — |
| NVDA | logistic | insufficient_evidence | — | — | — | — |
| NVDA | constant | completed | 2.03% | 0.00% | 0.000 | — |
| NVDA | catboost | dependency_unavailable | — | — | — | — |
| NVDA | ridge_return | completed | 43.81% | -4.89% | -0.108 | -0.368 |
| ABBV | xgb | completed | -32.76% | 3.64% | -0.127 | — |
| ABBV | shallow_xgb | completed | -26.78% | 6.23% | -0.034 | — |
| ABBV | logistic | completed | -0.46% | 0.00% | -0.051 | — |
| ABBV | constant | completed | -10.26% | 0.00% | 0.000 | — |
| ABBV | catboost | dependency_unavailable | — | — | — | — |
| ABBV | ridge_return | completed | -1.57% | 0.28% | -0.110 | -0.378 |
| PLTR | xgb | insufficient_evidence | — | — | — | — |
| PLTR | shallow_xgb | insufficient_evidence | — | — | — | — |
| PLTR | logistic | insufficient_evidence | — | — | — | — |
| PLTR | constant | completed | 51.13% | 0.00% | 0.000 | — |
| PLTR | catboost | dependency_unavailable | — | — | — | — |
| PLTR | ridge_return | completed | 43.82% | 11.17% | -0.071 | -2.561 |

Brier skill compares event probabilities with each fold's fit-only base rate; return MSE skill compares return forecasts with each fold's fit-only mean return. Positive skill is better; zero means no improvement. Return forecasts and event probabilities are stored separately. Cost stress at 20/30 basis points reuses the originally chosen signals and thresholds without retuning.

## Availability and evidence limits

- SPY/catboost: CatBoost is not installed; package-server access is unavailable in this environment. No CatBoost result was generated.
- AAPL/catboost: CatBoost is not installed; package-server access is unavailable in this environment. No CatBoost result was generated.
- NVDA/xgb: Insufficient calibration evidence: fit classes={1: 181, 0: 11}, calibration classes={1: 37, 0: 3}; require at least five per calibration class
- NVDA/shallow_xgb: Insufficient calibration evidence: fit classes={1: 181, 0: 11}, calibration classes={1: 37, 0: 3}; require at least five per calibration class
- NVDA/logistic: Insufficient calibration evidence: fit classes={1: 181, 0: 11}, calibration classes={1: 37, 0: 3}; require at least five per calibration class
- NVDA/catboost: CatBoost is not installed; package-server access is unavailable in this environment. No CatBoost result was generated.
- ABBV/catboost: CatBoost is not installed; package-server access is unavailable in this environment. No CatBoost result was generated.
- PLTR/xgb: Insufficient calibration evidence: fit classes={1: 176, 0: 16}, calibration classes={1: 39, 0: 1}; require at least five per calibration class
- PLTR/shallow_xgb: Insufficient calibration evidence: fit classes={1: 176, 0: 16}, calibration classes={1: 39, 0: 1}; require at least five per calibration class
- PLTR/logistic: Insufficient calibration evidence: fit classes={1: 176, 0: 16}, calibration classes={1: 39, 0: 1}; require at least five per calibration class
- PLTR/catboost: CatBoost is not installed; package-server access is unavailable in this environment. No CatBoost result was generated.

Source snapshots, code hashes, runtime/dependency versions and predeclared settings are in manifest.json. Each completed candidate has saved walk-forward/test predictions, fold details, cost-stress results and any return-error metrics. Production defaults still use the original four comparison families. This command never promotes or saves an active trading artifact.

A model that fails to improve consistently across assets, periods, forecast-error baselines and costs should not replace XGBoost. This study alone cannot validate a replacement; the next independent evidence must come from genuinely later data or forward paper outcomes.
