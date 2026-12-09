# Extra Trees return-regression findings

Extra Trees was tested across all five daily series with one fixed configuration: 300 trees, maximum depth 4, minimum leaf size 20, half the predictor features considered per split, no bootstrap, seed 42, one worker. Median imputation uses fit data only; all fit returns, including neutral moves, remain in training. Expected returns and calibrated meaningful-up probabilities remain separate. No test-period model or hyperparameter selection was performed.

No production model files were replaced or promoted, and production comparison defaults are unchanged. Extra Trees is available as the extra_trees_return research option. All 63 focused regression tests passed, including forecasting/tuning separation, missing-value handling, inclusion of neutral returns, fixed-horizon cost sensitivity, chronological purging and the real CatBoost calibration test.

## Trading results at 10 basis points per round trip

| Stock | Walk-forward return | Later historical return | Later trades | Later return at 20bps | Later return at 30bps |
|---|---:|---:|---:|---:|---:|
| SPY | -3.54% | 0.32% | 1 | 0.22% | 0.12% |
| AAPL | 11.80% | 0.00% | 0 | 0.00% | 0.00% |
| NVDA | 41.62% | -0.91% | 42 | -4.99% | -8.91% |
| ABBV | -3.25% | 0.00% | 0 | 0.00% | 0.00% |
| PLTR | 42.44% | 0.23% | 100 | -9.32% | -17.97% |

The later SPY gain comes from just one trade. AAPL and ABBV made no later trades, and their final tuning windows had no eligible threshold. PLTR also had no eligible final tuning threshold; its later +0.23% becomes -9.32% at 20bps. NVDA's strong earlier research return did not persist in the later period. These are not reliable deployment results.

## Forecasting quality

Return MSE skill compares forecasts with each fold's preceding fit-only mean-return forecast. Positive skill is better; zero means no improvement.

| Stock | Extra Trees walk-forward MSE skill | Ridge walk-forward MSE skill | Extra Trees later MSE skill |
|---|---:|---:|---:|
| SPY | -0.021 | -0.312 | 0.002 |
| AAPL | -0.018 | -0.117 | -0.084 |
| NVDA | -0.028 | -0.368 | -0.010 |
| ABBV | -0.128 | -0.378 | -0.200 |
| PLTR | 0.003 | -2.561 | -0.008 |

Extra Trees improves squared return-forecast error relative to Ridge on all five stocks, but beats the simple mean forecast only marginally for PLTR in walk-forward evaluation and SPY in the later period. Neither improvement persists across both periods for the same stock. Walk-forward event-probability Brier skill is negative for all five stocks. The evidence supports a better-behaved return model than Ridge, but does not demonstrate a stable trading advantage.

## Comparison integrity and limitations

Ridge and XGBoost were rerun alongside Extra Trees using the same snapshots and chronological splits. Their completed net returns, Brier scores and trade counts reproduce the prior comparison to numerical precision. The NVDA/PLTR two-stage XGBoost runs still stop on insufficient movement-gate calibration evidence; no requirement was relaxed.

The daily snapshots run through 18 November 2026. Returns are compounded fixed-horizon, close-to-close research returns after assumed costs, not annualized returns or the live portfolio. The later historical period was already exposed to model development and is not fresh validation. Cost stress reuses frozen signals without retraining or threshold retuning. New independent forward evidence and combined-strategy execution validation remain necessary before deployment.

## Reproduce

```sh
python evaluate_model_alternatives.py --families extra_trees_return ridge_return xgb --symbols SPY AAPL NVDA ABBV PLTR --output research/extra_trees_new_run
```

Use a new output directory so existing experiment manifests are preserved. The command intentionally returns a nonzero exit status if a requested baseline lacks sufficient calibration evidence, while saving all completed candidates. Full metrics, fold details and frozen predictions are alongside this report; manifest.json records settings, dependencies, and input/code hashes.
