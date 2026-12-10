# Shadow target and calibration experiment

## Outcome

The opt-in daily single-stage experiment removes the separate daily movement gate while retaining the same meaningful-up target. Intraday calibration can reserve a minimum number of whole New York date blocks before policy tuning; fit and calibration labels are purged at boundaries, and regime rules still fit on preceding fit data only. At least five examples of every calibration class remain required. A particular regime need not be active on every date in the reserved interval.

| Controlled offline run | Daily models evaluated | Intraday models evaluated | Training failures | Promoted |
|---|---:|---:|---:|---:|
| Original target/window settings | 1 / 5 | 0 / 10 | 14 | 0 |
| Daily single-stage + five calibration dates | 5 / 5 | 0 / 10 | 10 | 0 |

This comparison uses identical cached snapshots, not the extended-hours inputs from the earlier user-run report (which had six evaluations and nine failures). The daily cache spans 11 December 2023 through 9 December 2026. Intraday asset snapshots generally end 30 October 2026, while the SPY benchmark cache starts 11 September 2026; common history is explicitly aligned. The cached intraday bars contain regular-session data only. This limited common history is not a substitute for a fresh, longer extended-hours dataset. No new market data was downloaded because package-host market-data access failed DNS resolution in this execution environment.

## Daily candidate quality

Training completion is not acceptance. All five daily challengers were rejected by existing forecast-quality/return/execution gates.

| Stock | Walk-forward research return | Historical test return | Walk-forward Brier skill |
|---|---:|---:|---:|
| AAPL | 7.55% | -8.46% | -0.029 |
| ABBV | 9.09% | 0.00% | -0.023 |
| NVDA | 35.56% | -36.88% | -0.038 |
| PLTR | -37.91% | 15.45% | -0.008 |
| SPY | -4.72% | -2.65% | -0.170 |

Returns assume a fixed-horizon close-to-close policy and 10bps round-trip costs; they are not the live portfolio. Every daily candidate has negative walk-forward Brier skill versus the fit-only base-rate forecast. The historical evaluation period has already been exposed to development and is not fresh validation. No candidate is ready for deployment.

## Intraday limits

The expanded windows still cannot supply adequate routed observations/classes for these cached folds. Failures are preserved rather than dropping the five-per-class requirement, borrowing policy/test observations, inventing calibration samples, or reporting successful training. Exceptions now distinguish direction calibration from movement-gate calibration. Reports include reserved versus actually observed calibration dates and calibration class counts.

## Safe invocation with fresh data

With tradingbot_env activated, run from this research checkout:

```sh
python monthly_model_retrain.py --shadow --no-email --daily-single-stage --intraday-calibration-sessions 5
```

For the cached reproduction used here:

```sh
python monthly_model_retrain.py --shadow --no-email --offline-data-dir predictive_model/data_cache
python monthly_model_retrain.py --shadow --no-email --daily-single-stage --intraday-calibration-sessions 5 --offline-data-dir predictive_model/data_cache
```

All three experiment options require --shadow. They cannot be combined with a promotion or paper-install run. Omitting the options preserves existing daily target and calibration-window defaults. No global training configuration or inference defaults were changed. Shadow mode writes candidates to staging and never replaces an active model.

## Verification and files

72 focused regression tests passed, including New York/UTC date equivalence, whole-date reservation, label-end purging, future-tuning invariance, unchanged per-class requirements, sparse regime activity within a reserved interval, daily-only target override, offline network isolation and non-shadow CLI rejection. Hash checks confirmed all 121 existing root model artifacts and all ten input snapshots were unchanged. The final source hashes match the evaluated code.

manifest.json records initial/final source hashes, settings, input hashes and original model hashes. baseline_report.json and experiment_report.json contain the actual runner reports; comparison.json summarizes results and staged artifact locations. The initial overly strict routed-date check was corrected; first_attempt_report.json/stdout are preserved for traceability. The final rule reserves full dates before routing and enforces sample/class evidence afterward.

Fresh-data training, independent forward outcomes and the combined-strategy execution replay remain necessary before any deployment.
