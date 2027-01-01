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

## Reserved holdout confirmation

`train_model.test_pooled_holdout` fixes the shortlist to:

| Mode | Family/cohort | Symbol | Scope |
| --- | --- | --- | --- |
| Daily | CatBoost / 40 | PLTR | Daily |
| Momentum | Ridge / 40 | AAPL | Regular |
| Momentum | CatBoost / 40 | ABBV | Regular |
| MR | CatBoost / 5 | SPY | Regular |

Use the **original saved panel and completed benchmark**, not newly downloaded
bars. The runner verifies the original request, coverage, calendars, candidate
settings and recorded development outcomes against the panel. Original benchmark
reports predate panel fingerprints, so they cannot prove that every original
feature value is unchanged. The new holdout run fingerprints the supplied panel,
reference reports, relevant code and package versions for all later resumes.

The original routing prefix and regime thresholds stay fixed. For each candidate,
refit once using the full pre-holdout development calendar, keeping the existing
60% fit / 20% calibration / 20% threshold-selection policy. Calibration remains
on the fixed five symbols. Threshold selection remains per symbol over all
eligible sessions, exactly as in development; scoring is restricted to the
selected symbol/session. At each boundary, exclude any label whose endpoint
reaches the next window. Thresholds are chosen exclusively before the holdout
and remain constant throughout it. No model or threshold is updated within the
holdout. Cost remains 10 bps.

The report checks the same economic gates: positive net return, profit factor
at least 1, Brier at most 0.27 and better than the training-prevalence baseline,
maximum drawdown no worse than -20%, at least 20 trades for daily or 10 for MR/
momentum, plus the same intraday session sample/session counts (100 regular
samples and eight sessions). Sparse holdout trading is `insufficient_evidence`,
not permission to lower a threshold or a trade-count requirement. Economic
failures are still listed when evidence is sparse.

This is **one held-out period**; the three-fold development requirement is
satisfied by the referenced original research process, not by manufacturing
three new holdout folds. A holdout pass is a confirmation assessment, not an
automatic production promotion or incumbent comparison. Always-long on the
same evaluation rows and cash are descriptive benchmarks, not additional gates.
For intraday, always-long means an independent round trip for every sampled
forecast; it is not an account portfolio return. Daily buy-and-hold equivalence
assumes consecutive available evaluation rows. Predictions and label endpoints
are saved so gaps can be inspected.

After pulling the commit on the VM, reuse these paths from the completed run:

```bash
cd ~/trading-bot
stamp=$(date -u +%Y%m%dT%H%M%SZ)
nohup env BOT_ENV=live OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./venv/bin/python3 -u -m train_model.test_pooled_holdout \
  --panel data/research_pooled/panel_20261231T143028Z.joblib \
  --benchmark logs/pooled_model_comparison/results_resume_20261231T151816Z/benchmark.json \
  > "logs/pooled_model_comparison/holdout_${stamp}.log" 2>&1 < /dev/null &
```

This uses cached prepared inputs, with **no history download or feature rebuild**.
The output directory is fixed beside the reference benchmark as
`reserved_holdout/`. It contains `summary.csv`, per-candidate JSON/prediction CSVs,
`holdout.json` and `run.json`. The latter freezes the selection and input identity.
A lock prevents concurrent copies. A completed run cannot be silently repeated.
If interrupted, rerun the same command with `--resume`; successfully recorded
candidates are read from their reports, and only incomplete/error candidates
are retried with identical frozen settings. Do not delete the run record or
modify settings after viewing holdout results.

```bash
latest_log=$(ls -t logs/pooled_model_comparison/holdout_*.log | head -n 1)
grep -nE '\[HOLDOUT (START|RESULT|ASSESSMENT|BASELINE|FAILED|REPORT)\]|Traceback|ERROR' \
  "$latest_log"
```

## Promote the two passing regular-session CatBoost candidates

`train_model.promote_pooled_holdout` is restricted to ABBV momentum (40-symbol
training) and SPY MR (five-symbol training). It requires the passing reserved
holdout records and their recorded hashes, package versions, reference files and
original evaluation code. Validation data must be no more than seven days old.
It reconstructs the frozen **pre-holdout** classifiers and calibration, reproduces
the stored threshold and probabilities (absolute tolerance 1e-10), and refuses
installation on any mismatch. It does not refit with holdout labels or change
10 bps costs, sizing, blending, or risk-exit rules.

The artifact's `trained_at`/training-data cutoff remains the historical fit
endpoint. The passing holdout endpoint is stored separately as regular-session
validation evidence, which the existing freshness gate already supports. The
current installation date is not used to pretend old training data is new.
Existing model-age limits remain in force.

Production uses a dedicated `pooled_compact_intraday_v1` feature contract and the
same 15 feature definitions as research. The runtime requests SIP/all-adjusted
15-minute asset, SPY and sector bars, with a 60-day initial history cached under
`DATA_DIR/pooled_live_cache`. It refreshes incrementally each 15-minute clock slot
and fully each New York date. It requires completed, fresh bars, an exact current
market/sector reference and 20 previous regular observations of the clock slot
for the volume baseline. Missing/invalid features fail closed; this path does not
substitute IEX or Yahoo prices. The exact frozen pooled regime rule selects MR or
momentum; its normalized momentum threshold is not passed to the legacy router.
The 60-minute forecast may not cross regular-session close.

These two artifacts have an explicit `allowed_sessions=['regular']` restriction,
checked even if later metadata claims another session passed. Their compact
features are never fed into the old feature builder. Prediction logs use the
completed bar's availability time and closing price, deduplicate repeated polls,
and resolve the strict `return > 0.001` event from the exact SIP horizon close.
The feature path can work independently of unavailable legacy IEX history.
Legacy model handling remains the fallback when the new contract is ineligible.

The live bot still applies its existing daily/intraday blend, absolute threshold
floors, sizing, market-entry and risk rules. Consequently, standalone holdout
returns are not a backtest of the complete deployed bot.

After pulling the promotion commit, run on the VM:

```bash
cd ~/trading-bot
stamp=$(date -u +%Y%m%dT%H%M%SZ)
set -o pipefail
BOT_ENV=live OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./venv/bin/python3 -u -m train_model.promote_pooled_holdout \
  --panel data/research_pooled/panel_20261231T143028Z.joblib \
  --benchmark logs/pooled_model_comparison/results_resume_20261231T151816Z/benchmark.json \
  --apply \
  2>&1 | tee "logs/pooled_model_comparison/promote_${stamp}.log"
```

Without `--apply`, the command verifies/reconstructs without installing files.
On apply, both models are staged, serialized and loaded for a prediction parity
check before replacing either active file. Existing artifacts are copied into
`MODEL_DIR/promotion_backups/pooled_<UTC timestamp>/`, alongside a manifest of old
and new file hashes. An installation exception rolls back replacements already
made. The output prints the backup path and each installed target. The legacy
filenames are retained for loader compatibility (`ABBV_intraday_mom_xgb.pkl` and
`SPY_intraday_mr_xgb.pkl`); metadata identifies CatBoost explicitly.

Standard legacy retraining is prevented from silently overwriting a different
feature contract. Legacy champion revalidation explicitly declines these compact
artifacts rather than scoring them on the wrong features or 15-minute labels.
A future refresh needs a matching pooled SIP/sector validation workflow; this
promotion command does not claim to implement that separate workflow.

New bot invocations load these active files automatically. A continuously running
Python process must reload them or restart through its existing service workflow.
In regular hours, look for `[POOLED INFERENCE]`; unavailable data or a mismatched
regime is explained by `[POOLED INFERENCE SKIP]`. No order is placed by the
promotion command itself.
