# Findings from the alternative-model test

Return regression was tested on all five daily series. CatBoost could not be tested: it is not installed, there is no local copy, and the package-server connection failed. CatBoost support and an optional dependency file are provided, but no CatBoost performance numbers are claimed.

No production model was replaced. These are retrospective fixed-horizon research results using cached bars through 18 November 2026. The later historical period has already been inspected and is not an independent fresh holdout.

| Symbol | Ridge walk-forward return | Later historical return | Later trades | Return MSE skill, walk-forward | Later return at 30bps |
|---|---:|---:|---:|---:|---:|
| SPY | 2.56% | -2.26% | 15 | -0.312 | -5.16% |
| AAPL | 35.44% | 10.20% | 8 | -0.117 | 8.47% |
| NVDA | 43.81% | -4.89% | 10 | -0.368 | -6.79% |
| ABBV | -1.57% | 0.28% | 1 | -0.378 | 0.08% |
| PLTR | 43.82% | 11.17% | 121 | -2.561 | -12.75% |

Return MSE skill is relative to each fold's preceding fit-window mean-return forecast. Every value is negative: Ridge did not improve squared return-forecast error on any of the five assets. Its calibrated event probabilities also failed to beat the fit-only base-rate forecast in walk-forward evaluation for all five assets. Positive simulated returns alone therefore do not establish forecasting skill.

AAPL is the most interesting candidate for future observation: +35.44% walk-forward and +10.20% in the later period at 10bps, remaining positive at 30bps. But the later result contains only eight trades. The always-enter fixed-horizon reference returned +10.44% in that same later period while taking 139 trades, so AAPL's +10.20% does not itself demonstrate an absolute-return advantage over that reference; exposure and risk differ.

SPY and NVDA lose money in the later period. ABBV has only one later trade. PLTR's later +11.17% becomes -1.51% at 20bps and -12.75% at 30bps; its final tuning window also had no eligible threshold. None of these candidates should be deployed from this study.

The NVDA and PLTR two-stage classifier comparisons stopped because early movement-gate calibration windows did not contain enough examples of both classes. Regression uses all returns and does not require that binary movement gate, so its completion does not mean the classifier evidence requirement was relaxed.

59 regression tests passed and the real CatBoost smoke test was skipped because its dependency is unavailable. Existing SPY/AAPL XGBoost results were reproduced exactly by the shared data-preparation refactor.

## Reproduce

```sh
python evaluate_model_alternatives.py --output research/model_alternatives_new_run --symbols SPY AAPL NVDA ABBV PLTR
```

The study exits with a nonzero status if any requested family is unavailable or lacks sufficient evidence, while still saving completed candidates. Use a new output directory for each run; manifests and old results are preserved. To run CatBoost, install requirements-research-models.txt in a separate research environment with network access, then rerun the same predeclared study without changing its parameters.

Production comparison defaults are unchanged. The new families are research options only. Full results are in README.md/results.json; original settings and hashes are in manifest.json; frozen predictions and cost sensitivity are saved under each symbol/family. Additional always-enter diagnostics are in diagnostics.json and were calculated after the study without retraining.
