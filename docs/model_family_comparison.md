# Research comparison of model families

The shared walk-forward evaluator supports CatBoost, calibrated RidgeClassifier,
XGBoost and Random Forest for `daily`, `intraday_mr` and `intraday_mom` datasets.
Logistic regression remains available as an existing reference.

Ridge here means binary classification with sigmoid-calibrated decision scores,
not regression of prices. All families use the same source features, labels,
chronological folds, embargo, probability calibration, threshold policy and
transaction costs. Feature selection, imputation and scaling fit within training
folds. Algorithms have fixed family-specific settings; this is a controlled
comparison, not an equal-budget hyperparameter search. Tree models and linear
models have different complexity even when their feature inputs match.

Install the optional CatBoost dependency in the existing environment:

```bash
./venv/bin/python3 -m pip install -r requirements-research.txt
```

Compare all four families on one **trusted, prepared** research dataset:

```bash
BOT_ENV=live ./venv/bin/python3 -m train_model.compare_model_families \
  --dataset /path/to/prepared_dataset.joblib
```

The dataset identifies the symbol and mode. Supported saved formats are contract
2 (prepared evaluation inputs) and contract 3 (nested `evaluation_inputs`). Raw
bar snapshots are not prepared datasets. Changing `mode` on an existing dataset
does not rebuild its features or targets; daily, MR and momentum each require
properly constructed inputs with their own horizons.

Existing ABBV research commands also accept:

```text
--families catboost ridge xgboost random_forest
```

Their default pair remains XGBoost and logistic regression. The default cost
remains 10 bps per round trip. Reports retain predictions, baseline skill,
returns, drawdown, trade counts and session approval results. Missing dependencies
or failed candidates appear explicitly as errors, and the command exits nonzero.
No active model is installed.

The agreed cohorts and pooled fitting design are implemented below. Keep daily,
MR and momentum as separate comparisons. The generic saved-dataset runner also
accepts the earlier all-bars `intraday` research mode. Development-fold rankings
alone do not authorize deployment.

## Agreed pooled benchmark

The full runner now implements the confirmed design:

| Mode | Five-symbol pooled training | Forty-symbol pooled training | Test symbols |
| --- | --- | --- | --- |
| Daily | Each of the four families | Each of the four families | Same original five |
| Intraday MR | Each of the four families | Each of the four families | Same original five |
| Intraday momentum | Each of the four families | Each of the four families | Same original five |

This produces 24 candidates, each fitted across its entire training cohort.
The broader group is exactly the 40 requested symbols, including the original
five. Sector ETFs are reference features, not additional labelled training
symbols. Daily has 14 price/volume/market/sector features. Intraday uses the 15
compact session/market/sector features, with sector references mapped per symbol.
No absolute price or symbol identifier is a feature.

This is a new research target contract, not a reconstruction of current live
signals: daily predicts next-SPY-session close return above 10 bps; intraday
predicts exact same-session 60-minute close return above 10 bps. MR and momentum
routing uses momentum magnitude or volatility above the session's 60th
percentile, estimated from a fixed earliest five-symbol routing prefix only.
This prefix never enters classifier fitting or calibration. Its thresholds are
frozen across both cohorts, families and later folds. This research routing
rule requires separate review before any production integration.

Calendar folds use the intersection of valid timestamps of the five evaluation
symbols, independently for daily and intraday. The latest 20% is reserved and
never scored. Each development fold expands its history, with 60% of the
pre-test calendar used for fitting, then 20% for probability calibration and
20% for threshold selection. All labels crossing the next window boundary are
purged for every symbol, including the additional 35. Calibration uses the fixed
five symbols and non-overlapping forecasts; thresholds are chosen separately
for each of those five on a later non-overlapping selection window. Only the
fit population changes between the two cohorts.

OHLCV feature timestamps represent when the complete bar is available:
intraday bar-start timestamps shift 15 minutes; daily bars use 16:00 New York
(conservative on early-close days). Missing reference data is not backfilled.
Daily targets require the very next SPY session, not the next available asset
bar after an arbitrary gap. Incomplete labels and missing feature rows are
excluded and row coverage is reported. Missing training symbols fail explicitly.

Per-symbol reports retain the existing absolute promotion checks, with intraday
session checks separately. These are research eligibility assessments against
fixed baselines, not incumbent replacement decisions. The matrix reports an
equal-symbol mean of individual returns and Brier scores; it does not compound
simultaneous symbols into a fictitious account return. No capital allocation,
position sizing, live strategy or active model files are changed.

### VM workflow after the code is available there

Use a new raw cache and panel path for each history request. Downloads are
read-only broker requests and are enabled explicitly. Preparing a panel can be
resumed from its raw cache with exactly the same start, end, feed and modes.
Use trusted local joblib files only.

```bash
cd ~/trading-bot
./venv/bin/python3 -m pip install -r requirements-research.txt
mkdir -p logs/pooled_model_comparison data/research_pooled
stamp=$(date -u +%Y%m%dT%H%M%SZ)
export POOLED_END=$(date -u +%Y-%m-%dT00:00:00Z)
export POOLED_START=$(./venv/bin/python3 -c \
  'import os,pandas as pd; print((pd.Timestamp(os.environ["POOLED_END"])-pd.Timedelta(days=730)).isoformat())')
set -o pipefail
BOT_ENV=live ./venv/bin/python3 -m train_model.prepare_pooled_benchmark \
  --start "$POOLED_START" --end "$POOLED_END" --feed sip --download \
  --raw-dir "data/research_pooled/raw_${stamp}" \
  --output "data/research_pooled/panel_${stamp}.joblib" \
  2>&1 | tee "logs/pooled_model_comparison/prepare_${stamp}.log"
```

Run the comparison only if panel preparation completed successfully:

```bash
BOT_ENV=live ./venv/bin/python3 -m train_model.compare_pooled_models \
  --panel "data/research_pooled/panel_${stamp}.joblib" \
  --output-dir "logs/pooled_model_comparison/results_${stamp}" \
  2>&1 | tee "logs/pooled_model_comparison/compare_${stamp}.log"
```

The runner is serial, with one worker per estimator. The full 24-candidate run
can take substantial time. Use `--modes intraday_mr intraday_mom` or `--modes daily`
for separate runs with separate output directories. `--families ridge xgboost`
can narrow a smoke run; the full default includes all four. Keep the saved panel
fixed for fair reruns and leave the final holdout untouched during development.

```bash
grep -nE '\[POOLED (CALENDAR|COMPARISON|ASSESSMENT|FAILED|REPORT)\]|Traceback|ERROR' \
  "logs/pooled_model_comparison/compare_${stamp}.log"
```
