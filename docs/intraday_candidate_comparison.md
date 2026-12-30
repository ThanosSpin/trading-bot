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
