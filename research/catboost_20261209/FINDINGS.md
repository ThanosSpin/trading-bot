# CatBoost comparison findings

CatBoost 1.2.10 imports and runs successfully in tradingbot_env with scikit-learn 1.6.1. All 60 focused regression tests passed, including the previously skipped real CatBoost fit/calibration test. The optional research dependency pin now matches the tested version.

The predeclared CatBoost configuration was evaluated without retuning: 200 ordered trees, depth 3, learning rate 0.03, L2 regularization 10, chronological input order and one worker. The new run and prior comparison use identical source code, input snapshot hashes, chronological splits, costs, and non-CatBoost dependency versions. The existing XGBoost and regression results below were read from that prior immutable comparison; those baselines were not retrained in this run.

## Results at 10 basis points per round trip

| Stock | CatBoost walk-forward | CatBoost later period | XGBoost walk-forward | XGBoost later period | Ridge walk-forward | Ridge later period |
|---|---:|---:|---:|---:|---:|---:|
| SPY | -2.94% | -3.01% | 12.00% | 5.07% | 2.56% | -2.26% |
| AAPL | -1.42% | -8.65% | 5.95% | 2.58% | 35.44% | 10.20% |
| NVDA | insufficient evidence | insufficient evidence | insufficient evidence | insufficient evidence | 43.81% | -4.89% |
| ABBV | -4.11% | 0.00% | -32.76% | 3.64% | -1.57% | 0.28% |
| PLTR | insufficient evidence | insufficient evidence | insufficient evidence | insufficient evidence | 43.82% | 11.17% |

ABBV's later CatBoost return is zero because it made no trades, and its final tuning window had no eligible threshold. The SPY/AAPL later CatBoost results contain 79/21 trades. All three completed CatBoost evaluations have negative Brier skill in both walk-forward and later-period scoring: their event probabilities do not beat their fit-only base-rate forecast.

NVDA and PLTR cannot complete the two-stage evaluation because an early movement-gate calibration window has too few no-movement examples: three for NVDA and one for PLTR, below the unchanged minimum of five examples per class. This is a data/evidence limitation, not an installation or CatBoost runtime error. No threshold or validation requirement was relaxed.

## Cost sensitivity: frozen CatBoost signals

| Stock | Walk-forward at 10bps | At 20bps | At 30bps |
|---|---:|---:|---:|
| SPY | -2.94% | -16.47% | -28.13% |
| AAPL | -1.42% | -12.05% | -21.55% |
| ABBV | -4.11% | -18.06% | -29.98% |

There is no evidence from this configuration to replace XGBoost with CatBoost. This finding applies to this specified feature set, configuration and cached history; it is not a claim that XGBoost is universally superior.

These are fixed-horizon close-to-close research returns after assumed costs, not the live portfolio. Cached daily snapshots run through 18 November 2026. The later historical period was already exposed to model development, so it remains retrospective evidence and is not a fresh holdout. No production model files were changed or promoted.

## Reproduce

```sh
python evaluate_model_alternatives.py --families catboost --symbols SPY AAPL NVDA ABBV PLTR --output research/catboost_new_run
```

Use a new output directory to preserve the original manifest/results. The command intentionally returns a nonzero exit status when any requested asset lacks sufficient calibration evidence, while saving all completed results and failure reasons. Detailed predictions, fold statistics and cost-stress results are alongside this report.
