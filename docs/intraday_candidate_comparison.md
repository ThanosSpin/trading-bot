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

## Evaluation version 11 — independent horizons and abstention

Intraday walk-forward calibration and test scoring now treat each selected,
non-overlapping target window as its own completed trade. Every selected horizon
pays one configured round-trip cost. Consecutive BUY forecasts do not share an
entry cost or become a position held across sessions or missing forecasts. The
same accounting applies to fold, aggregate, session and compatible-champion
comparison metrics. Drawdown includes losses from the initial unit of equity.
Legacy report analysis continues to reproduce the accounting saved in that
report; old and new trade counts/profit factors are not directly comparable.
Daily walk-forward scoring retains its held-position accounting.

When no calibration threshold meets the existing evidence and economic checks,
the fold abstains. Its threshold is represented by 1.01, above every valid
probability, with trade_enabled=False and threshold_eligible=False. All scored
forecasts remain present for Brier/baseline comparisons, but produce zero trades
and zero strategy return. The best unsupported attempt and its metrics remain
in best_attempted_threshold/best_attempted_metrics for diagnosis. Artifact
threshold aggregation uses supported folds only. If none qualify, the aggregate
threshold also abstains. The existing promotion checks remain authoritative.

The loss analyzer understands both contracts and preserves abstention in its
counterfactuals for version-11 reports. After a rerun, independent-horizon trades
should each contain one horizon, with no spanning-session/gap trade flags.

Reuse the prepared dataset from the original report to compare identical data
without downloading a new history window. This repeats model fitting and
calibration using the saved features/labels; it does not install models.

```bash
cd ~/trading-bot
set -o pipefail
dataset=$(./venv/bin/python3 -c 'import json; print(json.load(open("logs/intraday_comparison/ABBV_intraday_mom_20261230T144014Z.json"))["dataset"])')
stamp=$(date -u +%Y%m%dT%H%M%SZ)
BOT_ENV=live /usr/bin/flock -n -E 75 /tmp/trading-bot-model-training.lock \
  ./venv/bin/python3 -u -m train_model.compare_intraday_candidates \
  --dataset "$dataset" --feature-set compact \
  2>&1 | tee "logs/intraday_comparison/accounting_${stamp}.log"
```

## Target audit and larger calibration-window research

Run compare_intraday_targets on the saved prepared ABBV dataset. This uses the
same 12 fixed features and identical chronological test timestamps for every
successful arm. It never fetches history, installs artifacts, selects a winner
or loads the reserved final holdout. The saved momentum-regime universe remains
the scope; this experiment does not add other regimes or more history.

The predefined matrix has 18 arms, combining both estimator families with three
target variants and three pre-test calibration profiles.

- current_two_stage preserves the saved meaningful-up evaluation event,
  conditional direction labels and meaningful-move labels.
- economic_single_stage predicts whether the 60-minute forward return exceeds
  the saved round-trip transaction cost (10 bps means return > 0.001). Every
  eligible row has a direction label and there is no movement gate.
- economic_two_stage predicts the identical economic-positive event through
  P(abs(return) > cost) multiplied by P(return > cost | abs(return) > cost).
  Its direction estimator trains only on economically meaningful moves.
  Positive outcomes are necessarily inside its movement event. Returns exactly
  equal to the cost are not net-positive. This cost is the simulation's trading
  allowance, not an investor performance fee.

Brier scores for the two economic variants refer to the same event and can be
compared within matching calibration profiles. The current-target control has a
different event and its Brier score must not be ranked against economic-target
Brier scores. Financial simulations retain identical horizons and costs.

Profiles legacy15, larger30 and larger45 respectively use 15%, 30% and 45% of
each pre-test training window, with minimum source-row counts of 20, 60 and 100.
These are source rows, not independent samples. Reports expose actual retained
direction-calibration rows and timestamp-sampled threshold-calibration counts.
Increasing calibration consumes earlier fit history. Folds preserve their
existing embargo/test boundaries. Infeasible arms report an error without
shrinking windows or discarding their difficult test periods. The process exits
nonzero if any arm fails but still saves every arm's result/error.

Direction estimators are unweighted across research arms; saved full-data
scale_pos_weight is removed. Existing fold-local movement weighting remains in
place for XGBoost, while logistic movement fitting remains unweighted. Workers
are capped at one. Estimator settings otherwise remain fixed. This is a declared
research control and need not exactly reproduce an older weighted model.

The audit counts economic-positive opportunities that the original evaluation
labels classify negative and that conditional training excludes. These are
label/event differences, not proof the old target was incorrectly constructed.
Probability calibration and threshold optimization still share the pre-test
calibration window. All results reuse already examined historical data and need
confirmation on later untouched observations before deployment.

```bash
cd ~/trading-bot
set -o pipefail
mkdir -p logs/intraday_target_comparison
dataset=$(./venv/bin/python3 -c 'import json; print(json.load(open("logs/intraday_comparison/ABBV_intraday_mom_20261230T144014Z.json"))["dataset"])')
stamp=$(date -u +%Y%m%dT%H%M%SZ)
BOT_ENV=live /usr/bin/flock -n -E 75 /tmp/trading-bot-model-training.lock \
  ./venv/bin/python3 -u -m train_model.compare_intraday_targets \
  --dataset "$dataset" \
  2>&1 | tee "logs/intraday_target_comparison/targets_${stamp}.log"
```

## All eligible bars with session and sector features

The research command compare_intraday_universe rebuilds ABBV from the original
raw snapshot and adds XLV as the healthcare-sector reference. Supply the original
comparison report, which links the raw snapshot and prepared dataset. When XLV
is absent, only XLV is downloaded, using the original Alpaca feed and historical
range ending at the previous research cutoff. An account/provider access error
is visible; there is no silent change of source or feed. XLV bars are saved as a
new dated joblib snapshot and can be reused with --sector-snapshot on later runs.

The 15 fixed features cover volatility-scaled 15-minute returns and 60-minute
momentum, recent volatility, VWAP distance, session return, session-open gap to
the prior regular close, causal volume pace, relative SPY/XLV performance,
clock sine/cosine, and three session indicators. Session opens are the first
observed valid open in that session. Benchmark comparisons use exact timestamps,
never future/overnight fill. Sparse inputs and warmup gaps remain NaN. The
existing fold-local median imputation for logistic regression and XGBoost's
missing-value handling apply. Coverage and missing-feature counts are reported.

The raw-bar provider timestamps refer to bar starts. A feature row is assumed
available once its 15-minute bar completes. Targets compare that completed close
with the close exactly 60 minutes later. Both endpoints must remain inside the
same NYSE date-specific session. Missing endpoints, invalid OHLCV bars and closed
sessions are excluded. There is no momentum/volatility regime filter, neutral
row removal or requirement that every feature be non-null.

Every eligible row receives the economic single-stage label return > saved
round-trip transaction cost. Models are regularized logistic regression and a
predefined constrained XGBoost (150 trees, depth 2, minimum child weight 10,
learning rate .03, subsample/column fraction .8, L2 10, L1 .1, seed 42, one
worker). There is no parameter search or automatic winner selection.

The original report supplies calendar test-window boundaries and training
cutoffs. They are mapped to the wider universe with an embargo, including
removal of cross-fold forecast overlap. All arms share the same rebuilt test
dates/labels. This is a broader evaluation population, so its aggregate returns
and Brier scores are not an identical-population comparison with the old
momentum-only experiment.

Feature dates stop at the old prepared OOF cutoff. Only their required future
60-minute price endpoints are retained for labels. The reserved final holdout is
not scored. The raw source file is never overwritten. Probability calibration
uses the earlier half of the calibration window; threshold selection uses the
later half, separated by the usual embargo. The 15%, 30% and 45% profiles each
share their pre-test budget between those two tasks. Insufficient windows fail
explicitly. Independent-horizon costs and unsupported-threshold abstention
remain in force. Production defaults do not opt into these research settings.

The command writes a contract-version-3 research dataset, an XLV snapshot and a
JSON report under logs/intraday_universe_comparison. The new dataset contract
cannot be passed to the older production/target-comparison dataset loader.
Even passed session checks are research evidence, not artifact installation.
Any proposed model still requires validation on later untouched data.

```bash
cd ~/trading-bot
set -o pipefail
mkdir -p logs/intraday_universe_comparison
stamp=$(date -u +%Y%m%dT%H%M%SZ)
BOT_ENV=live /usr/bin/flock -n -E 75 /tmp/trading-bot-model-training.lock \
  ./venv/bin/python3 -u -m train_model.compare_intraday_universe \
  --reference-report logs/intraday_comparison/ABBV_intraday_mom_20261230T144014Z.json \
  2>&1 | tee "logs/intraday_universe_comparison/universe_${stamp}.log"
```
