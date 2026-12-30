# Intraday session approval and ABBV comparison

New intraday promotions approve regular, premarket, and after-hours separately.
One fitted artifact is installed if at least one scope passes. Inference excludes
its probability in scopes that failed, even when the artifact is young. Replacing
an artifact also replaces its session permissions. Prior permissions do not carry
across to different fitted weights. Existing artifacts without the new metadata
continue to use the existing age rules, with the performance suspension checks described below.

Each scope must meet the existing probability baseline, Brier ceiling, positive
net return, profit factor, drawdown, and minimum trade requirements. Each needs
three chronological folds and eight distinct sessions. Regular hours need 100
observations. Extended scopes retain the existing 20-observation minimum.
Session trading metrics reset positions between dates. The comparison with a
champion, when available, uses matching out-of-fold timestamps for that scope.

Run the research comparison on the VM after deploying the code.

```bash
cd ~/trading-bot
set -o pipefail
stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p logs/intraday_comparison
BOT_ENV=live /usr/bin/flock -n -E 75 /tmp/trading-bot-model-training.lock \
  ./venv/bin/python3 -m train_model.compare_intraday_candidates \
  2>&1 | tee "logs/intraday_comparison/run_${stamp}.log"
```

Exit status 75 means another training job holds the lock. Retry after it finishes.
The comparison writes an evaluation dataset and a dated JSON report under
`logs/intraday_comparison`. It does not save or replace any active model.

Both candidates use identical chronological folds, targets, features, horizon,
embargo, and costs. Logistic regression uses median imputation, scaling, and
fixed L2 regularization. Imputation and scaling are fitted only on each fitting
window. Both direction and movement estimators use the selected algorithm.
Sigmoid calibration uses the separate calibration window for both algorithms.
Trading thresholds use only the preceding calibration window.

The report compares XGBoost and logistic regression by session. It does not
select and deploy a winner. Choosing a family using these results makes them
research selection data. Confirm the selected approach on later untouched data
before deployment. The live inference and promotion probability semantics must
also be checked before deploying a new estimator family.

To repeat the corrected experiment without downloading data again, pass a saved
contract-version-2 dataset. Datasets prepared before the target/regime fixes
are rejected. An earlier raw audit snapshot remains supported through
`--snapshot PATH`, so both commands can evaluate identical source bars.

```bash
BOT_ENV=live ./venv/bin/python3 -m train_model.compare_intraday_candidates \
  --dataset logs/intraday_comparison/ABBV_intraday_mom_TIMESTAMP.joblib
```

The current ABBV production model is not retrained or suspended by this command.
A session revalidation failure suspends that model when it has at least 100
observations across eight sessions, complete finite metrics, and performance
failure reasons. A stale-data-only failure or insufficient evidence does not
start a suspension. An existing suspension is preserved until a later supported
pass clears it. Revalidation with --apply persists this state. These thresholds
match the existing revalidation evidence requirements. ABBV's reported 91-row
result alone does not meet the automatic suspension minimum.

The inference path logs SESSION MODEL EXCLUDED for denied models. If every
candidate is excluded, it tries the existing validated metrics fallback and
otherwise uses daily-only probability with zero intraday weight.

Verification used the local tradingbot_env with NumPy 2.2.5, pandas 2.2.3,
scikit-learn 1.6.1 and XGBoost 3.0.2. Focused numerical and integration tests use
synthetic fixtures, dummy account settings, and blocked network connections.
No broker credentials, production artifacts, or live market data are required.


## Compact features and timestamp sampling

The research comparison now defaults to 12 fixed features. Both direction and
movement estimators use return_1, return_5, momentum_5, momentum_20,
momentum_accel_5, vol_6, rsi_14, relative_return_4, relative_session_return,
volume_time_ratio, vwap_distance, and spy_vol_regime. These features are chosen
before examining the new evaluation results. Use --feature-set full on a raw
snapshot for a separate full-schema experiment. The compact override applies to
the research export only; ordinary production training keeps its existing
feature workflow.

Intraday walk-forward test scoring and threshold-selection scoring now use the
same timestamp-based sampling rule. Select the earliest forecast, then the next
whose timestamp is at or after the previous target endpoint. Dense 15-minute
rows remain one per hour for a 60-minute target. Sparse regime rows already an
hour apart are retained. Fit/calibration observations need not be subsampled for
estimator fitting. Evaluation version 10 distinguishes this scoring population.
The row-audit command uses the same sampling helper.

## Longer provider-consistent history

Yahoo 15-minute history is bounded at approximately 60 days. Increasing its
lookback parameter cannot recover an unavailable year. Request up to a year of
Alpaca history explicitly as follows.

```bash
BOT_ENV=live /usr/bin/flock -n -E 75 /tmp/trading-bot-model-training.lock \
  ./venv/bin/python3 -u -m train_model.compare_intraday_candidates \
  --history-source alpaca --history-days 365 --feed sip --feature-set compact
```

The SIP request ends 30 minutes before now so it does not request real-time SIP
bars. Access still depends on the account and provider response. The downloader
uses the SDK's paginated iterator and does not truncate to the initial page or
an inference lookback. Both ABBV and SPY use the same feed, date window, and
split/dividend adjustment. Overnight bars outside the established session
windows are excluded. API access errors are visible; there is no silent fallback
to shorter Yahoo data or another feed.

The command writes a dated raw snapshot, prepared dataset, and JSON report.
COMPARISON HISTORY reports actual date ranges, session counts, and row coverage
for both symbols. A 365-day request is not proof of 365 days of returned data.
For provider-neutral before/after comparisons, first rerun the compact model on
the existing raw audit snapshot. A separate Alpaca run changes the provider as
well as the history length, so its score difference cannot be attributed solely
to the larger training window. No new subscription is purchased by these commands.

## Analyze saved losses without retraining

The saved comparison JSON contains all scored forecasts, fold entry thresholds,
movement probabilities, movement thresholds and forward returns. Analyze that
file directly. The command performs no fitting, market access, broker access or
model installation.

```bash
./venv/bin/python3 -m train_model.analyze_intraday_losses \
  --report logs/intraday_comparison/ABBV_intraday_mom_20261230T144014Z.json
```

The analyzer writes a JSON breakdown and per-candidate horizon/trade CSV files
under logs/intraday_loss_analysis. It first reconstructs the original simulation
and requires its return and trade count to match the saved aggregate. Fold,
session, fold/session and selected-entry-threshold groups partition the original
weighted PnL contributions, so each grouping sums to the reported return. Costs
remain on the original entry rows. Group contribution is a fraction of the
original one-unit starting equity, not an independently compounded subgroup
return. The ledger contains simulated horizon returns, not broker fills or
account dollar PnL.

Movement-gate diagnostics report blocked direction-eligible opportunities.
Standalone horizon returns deduct one round-trip cost per opportunity and are
not additive held-position returns. Direction probability can be recovered from
older reports as joint probability divided by movement probability. Where that
is undefined and no direction probability was saved, the value remains unknown
and counterfactual results are omitted.

The report compares the original policy with gate-disabled and fixed-threshold
scenarios. These reuse evaluation outcomes and are diagnostic only. They must
not select a deployable threshold, alter promotion gates or establish a claimed
out-of-sample improvement. Confirm changes on later untouched data.

The original scorer charges one cost allowance for consecutive positive signals
within a fold. The analyzer preserves this behavior and flags simulated trades
spanning session dates, session types or gaps longer than the target horizon.
These flags reveal accounting assumptions that may need a separate evaluation
fix. No missing price path or actual overnight holding return is reconstructed.
