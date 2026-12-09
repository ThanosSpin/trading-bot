# Predictive model validation — 9 December 2026

The binary training path now uses purged chronological fit, calibration, policy-tuning and holdout windows. No production model artifacts were replaced. The shared SPY feature calculation changed: it now uses daily benchmark bars for daily features and a bounded, past-only volatility baseline. Existing artifact files remain in place, but this feature correction can change subsequent inference.

## Implemented

- Labels retain their original end timestamps before feature/regime filtering; purging applies at every fit/calibration/tuning/test boundary. Four-bar intraday labels require four actual consecutive 15-minute bars within one session.
- Regime thresholds, feature selection, imputation/scaling and class weights use only the relevant fit window. Routing-only measures are excluded from the predictor schema.
- Calibration and cost-aware threshold/movement-gate selection use separate windows. Walk-forward folds and final candidates share the same fitting procedure; refitted thresholds may differ numerically.
- The explicit prediction event is forward return above the saved minimum movement. Two-stage joint probabilities are scored against that event; direction strategy scores are logged separately.
- Research execution accepts signals at each bar, permits one fixed-horizon position at a time, and charges 10 basis points per round trip. Irregular observations are not assigned an artificial annualized Sharpe ratio.
- Comparisons include full XGBoost, shallow regularized XGBoost, regularized logistic regression and fit-only constant forecasts, on the same chronological folds and untouched holdout.
- Promotion requires positive probability skill versus fit-only base rates, independent holdout evidence, eligible tuning and execution validation tied to that exact artifact. Archived evaluation contracts cannot be compared directly.

## Cached-data results

Daily snapshots cover 20 November 2023–18 November 2026. The untouched daily holdout starts 1 May 2026. These are compounded fixed-horizon research returns after assumed costs, not annualized returns or the live bot portfolio.

| Symbol | Candidate | Walk-forward return | Walk-forward Brier | Holdout return | Holdout Brier |
|---|---|---:|---:|---:|---:|
| SPY | xgb | 12.00% | 0.2633 | 5.07% | 0.2388 |
| SPY | shallow_xgb | 21.84% | 0.2502 | -5.06% | 0.2517 |
| SPY | logistic | -11.22% | 0.2573 | -11.51% | 0.2611 |
| SPY | constant | -2.90% | 0.2488 | 0.00% | 0.2453 |
| AAPL | xgb | 5.95% | 0.2574 | 2.58% | 0.2538 |
| AAPL | shallow_xgb | -11.36% | 0.2517 | 10.07% | 0.2597 |
| AAPL | logistic | 0.96% | 0.2709 | 0.00% | 0.2559 |
| AAPL | constant | 4.67% | 0.2494 | 0.00% | 0.2505 |

Shallow SPY XGBoost improves the walk-forward return but loses 5.06% in the untouched holdout. Neither daily XGBoost candidate passes promotion. This does not support deploying a replacement.

AAPL intraday momentum used the common cached asset/benchmark history from 11 September through 30 October 2026, with regular-session bars only. Evaluation stopped on insufficient conditional calibration evidence (six negative and one positive example in an early routed window); the requirement of at least five examples per calibration class was retained. The failure and source hashes are in AAPL_intraday_mom/failure.json.

## Validation and remaining work

53 focused regression tests passed, including original-timestamp purging, feature causality under future-data changes, separate tuning, non-overlapping positions and costs, event logging, holdout/promotion gates, serialization loading and atomic promotion rollback. A broader run encountered three pre-existing errors: the missing add_intraday_relative_market_features import and two tests using the obsolete three-argument candidate-routing signature. Those unrelated APIs were not changed.

The complete combined strategy still needs historical execution replay or paper validation, including daily/intraday blending, VIX adjustments, sizing, actual entry delays, fills, exits and portfolio restrictions. New research candidates are explicitly blocked from automatic promotion until execution-validation evidence identifies the same trained artifact. Cached snapshot completion/finalization is not independently verified; do not treat these results as a fresh market evaluation.

## Reproduce

Run from the repository root with the tradingbot_env Python interpreter:

```sh
python evaluate_predictive_models.py --symbol SPY --mode daily --data predictive_model/data_cache/SPY_3y_1d.parquet --benchmark predictive_model/data_cache/SPY_3y_1d.parquet --output research/model_validation_20261209/SPY_daily --save-challenger
python evaluate_predictive_models.py --symbol AAPL --mode daily --data predictive_model/data_cache/AAPL_3y_1d.parquet --benchmark predictive_model/data_cache/SPY_3y_1d.parquet --output research/model_validation_20261209/AAPL_daily --save-challenger
python evaluate_predictive_models.py --symbol AAPL --mode intraday_mom --data predictive_model/data_cache/AAPL_60d_15m.parquet --benchmark predictive_model/data_cache/SPY_60d_15m.parquet --output research/model_validation_20261209/AAPL_intraday_mom --save-challenger
```

The last command intentionally exits nonzero when evidence is insufficient. Snapshot and code SHA-256 hashes, runtime versions, OOF predictions, holdout metrics and rejected research challengers are saved alongside this report. Reusing the exposed holdout for future tuning would invalidate its status; later experiments need a new holdout or forward paper outcomes.
