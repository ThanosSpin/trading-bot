# ABBV intraday row-retention audit

The audit uses the current production feature, regime, target, and chronological
split helpers. It does not fit an estimator or change a model artifact.

```bash
BOT_ENV=live ./venv/bin/python3 -m train_model.audit_intraday_rows
```

A dated JSON report and the raw symbol/benchmark snapshot are written to
`logs/intraday_audit`. Use `--snapshot PATH` to repeat the audit with identical
input bars. The existing comparison dataset has already lost the discarded raw
rows and cannot establish why those rows disappeared. A new fetch can differ
from the December 29 comparison run. Keep its original full log for comparison.

The report distinguishes the following reductions.

- Core OHLCV validation, 22-row base warmup, and complete-base-feature checks.
- Same-session forward-target eligibility.
- Missing session-local momentum and volatility history.
- Momentum-regime selection using the saved threshold fitting procedure.
- Neutral returns excluded from the direction classifier, but retained in the
  movement/evaluation population.
- Training, calibration, final holdout, pre-holdout embargo, expanding-fold test
  windows, and timestamp-based non-overlapping evaluation sampling.

A full regular session has 26 fifteen-minute bars. The regular volatility filter
requires 12 within-session returns and the four-bar target removes the final
four bars. With no other gaps, at most 10 regular rows per session remain before
momentum selection. Sparse sessions and earlier feature removal reduce this
further. This is a pipeline constraint, not a measured count for the VM inputs.

The audit reports feature-level missingness and the number of rows missing only
each feature. Missing counts overlap and should not be added together. The
production classifier retains missing optional VWAP features after target
creation, even though its historical log calls that stage complete_labeled_rows.

The corrected target uses a raw close at exactly the nominal timestamp plus
15 or 60 minutes and requires both endpoints to belong to the same trading
session. Missing exact endpoints stay unlabeled. It no longer shifts four
surviving feature rows. The audit reports zero extended-duration targets plus
`legacy_row_shift_longer_than_nominal` to show where the old method would drift.

Training evaluation and outcome tracking both use return >= min_move, normally
0.2% for two-stage intraday models. The audit's label disagreement count should
be zero. New two-stage logs score the joint probability of meaningful upward
movement and retain the conditional strategy score separately. Existing resolved
outcomes and legacy model artifacts are not rewritten.

Regime thresholds are fitted on the earliest 20% of target-eligible rows with
valid regime metrics. Those rows are reserved exclusively for threshold fitting
and excluded from classifier fitting, calibration, final holdout, and OOF tests.
This reservation can reduce samples while eliminating the previous timing leak.
Regular thresholds require at least 20 prefix observations. Extended thresholds
also require 20 prefix observations. Insufficient extended history disables the
extended scope without blocking regular training. The 12-return regular-session
volatility requirement is unchanged.

Regime fitting dates are compared with calibration, final-holdout, and first
out-of-fold test dates. `fit_reaches_calibration`, `fit_reaches_final_holdout`,
and `fit_reaches_first_oof_test` should all be false. Out-of-fold evaluation
receives the complete feature schema and does not import feature selection from
a later calibration window. Benchmark volatility normalization now uses an
expanding historical mean instead of a mean over the entire input history.

Evaluation version 9 and comparison dataset contract version 2 distinguish the
corrected labels and regime preparation. Older prepared comparison datasets are
rejected. Older raw audit snapshots remain usable, which allows the audit and
comparison to share identical raw observations.

```bash
BOT_ENV=live ./venv/bin/python3 -m train_model.compare_intraday_candidates \
  --snapshot logs/intraday_audit/ABBV_TIMESTAMP_raw.joblib
```


Intraday audit scoring now keeps observations at least one target horizon
apart in elapsed time. This uses the same helper as the model evaluator, so the
OOF count no longer discards three sparse regime observations automatically.
Raw snapshots created by the longer Alpaca comparison can also be inspected with
`--snapshot PATH`.
