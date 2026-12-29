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
  windows, and every-fourth-row evaluation sampling.

A full regular session has 26 fifteen-minute bars. The regular volatility filter
requires 12 within-session returns and the four-bar target removes the final
four bars. With no other gaps, at most 10 regular rows per session remain before
momentum selection. Sparse sessions and earlier feature removal reduce this
further. This is a pipeline constraint, not a measured count for the VM inputs.

The audit reports feature-level missingness and the number of rows missing only
each feature. Missing counts overlap and should not be added together. The
production classifier retains missing optional VWAP features after target
creation, even though its historical log calls that stage complete_labeled_rows.

The report also measures actual elapsed minutes in a four-row forward target.
After missing bars or earlier feature drops, four rows can span more than an
hour even when they stay within one session.

The production evaluation target is return > 0. The outcome tracker uses return
>= min_move, normally 0.2% for two-stage intraday models. These scores therefore
describe different positive events. The audit quantifies the disagreement and
leaves both definitions unchanged.

Regime fitting dates are compared with calibration, final-holdout, and first
out-of-fold test dates. If a fitting cutoff reaches an evaluation window, the
threshold-selection timing must be reviewed before treating that window as
untouched evaluation data.
