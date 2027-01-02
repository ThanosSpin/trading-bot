# Monthly pooled model selection

This workflow compares CatBoost, Ridge, XGBoost and Random Forest trained on the
five-symbol and broader 40-symbol cohorts. Both cohorts are evaluated on NVDA,
AAPL, SPY, ABBV and PLTR, separately for daily, intraday MR and intraday momentum.
It does not add the broader training symbols to the trading universe.

## Selection and validation

The command defaults to `--validation-mode historical`. It uses up to 730 days
of history, expanding chronological development folds, and a reserved later 20%
of the calendar for final testing. Model fitting, calibration, regime selection
and entry-threshold selection finish before that holdout starts. Development
winners are selected separately for each symbol and mode, then frozen before
holdout scoring. This follows the historical holdout approach used for the
previous ABBV momentum and SPY MR promotions, without a mandatory future wait.

The existing evidence, baseline, cost and economic checks remain authoritative.
Round-trip cost stays **10 bps**. Monthly ranking favors median fold return, then
drawdown-adjusted return and Brier skill; holdout failure is final for that
campaign. A rejected winner is not replaced with the next candidate until one
happens to pass the same holdout. Repeating the command resumes frozen results.
Source-code fingerprints, package versions, data snapshots, candidate weights,
thresholds and incumbent prediction identities are checked before installation.

Monthly historical holdouts can overlap previously reviewed observations. Reports
therefore label this evidence `retrospective_rolling`, not new independent
confirmation. For prospective confirmation, explicitly use
`--validation-mode future`: freeze candidates at month start and evaluate one
fixed future month for intraday, three months for daily. Insufficient evidence
keeps the incumbent; it does not extend the window until a candidate passes.

A challenger must also improve on a compatible incumbent over matching unseen
observations, using the existing economic/calibration tolerances. An incumbent
whose feature contract or learning cutoff cannot be compared fairly is kept and
reported as incompatible. Legacy individual-symbol artifacts are not silently
migrated into a different feature contract. Missing models can be installed only
after the candidate passes the absolute checks. New approvals are **regular hours
only**; premarket and after-hours permissions remain disabled.

## Incremental data and active-model revalidation

The shared SIP cache downloads missing history plus a seven-day overlap after
its last completed endpoint. Overlapping adjusted OHLCV revisions trigger a full
refetch of the affected symbol to avoid mixing adjustment scales. Feature tails
are rebuilt with the required prior observations and SPY/sector references;
unchanged features are reused. The old raw research directory is read-only.
Initial feature construction can still take time, and all families run serially.

Existing pooled artifacts are revalidated on newer SIP/sector observations using
their frozen weights, regime and threshold. Supported passes advance validation
evidence dates, not training dates. Insufficient evidence preserves prior
permissions and dates. Supported performance failures suspend regular inference
through metadata while retaining the model weights; a later supported pass can
clear that suspension. Metadata changes and model replacements have dated backups.
The stale-intraday job routes pooled models through this revalidation once the
cache is initialized, instead of replacing them through the legacy XGBoost path.

`models` and `models_paper` have separate campaign namespaces. Live accounts that
already share `models` continue sharing those models; run the production monthly
job once, not once per live account. Omit `--apply` for report-only operation.

## First VM run

Run after pulling this commit. These seed paths refer to the earlier comparison
and promotion performed on the VM. The bootstrap benchmark verifies the original
holdout record when recovering baseline metadata for the two promoted artifacts.

```bash
cd ~/trading-bot
git pull --ff-only origin main
mkdir -p logs/monthly_pooled
stamp=$(date -u +%Y%m%dT%H%M%SZ)
nohup env BOT_ENV=live OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./venv/bin/python3 -u -m train_model.monthly_pooled \
  --validation-mode historical \
  --seed-raw-dir data/research_pooled/raw_20261231T143028Z \
  --bootstrap-benchmark logs/pooled_model_comparison/results_resume_20261231T151816Z/benchmark.json \
  --apply > "logs/monthly_pooled/run_${stamp}.log" 2>&1 < /dev/null &
```

The benchmark path is remembered in the campaign settings. Later runs use the
cache, so the two seed/bootstrap arguments can be omitted. The cutoff defaults
to the current month's first day at 00:00 UTC. Selection does not include labels
ending at or after the cutoff. The daily predictor uses completed daily SIP
features; intraday uses the matching SIP/sector feature contract.

Inspect progress and final outcomes:

```bash
cd ~/trading-bot
latest_log=$(ls -t logs/monthly_pooled/run_*.log | head -n 1)
grep -nE '\[MONTHLY POOLED (REVALIDATION|DEVELOPMENT|DEVELOPMENT ERROR|SELECTED|KEPT|CONFIRMATION|REPORT)\]|Traceback|ERROR' "$latest_log"
```

After the first successful run, replace the previous monthly training cron entry
with the following; do not run both monthly workflows concurrently. This uses the
VM's cron timezone (use UTC if a UTC month boundary is required):

```cron
0 3 1 * * cd /home/thanosspinoulas/trading-bot && BOT_ENV=live OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ./venv/bin/python3 -u -m train_model.monthly_pooled --validation-mode historical --apply >> logs/monthly_pooled_cron.log 2>&1
```

The old monthly entry point also accepts `monthly_model_retrain.py --pooled`
followed by these arguments. Its default legacy behavior is unchanged.

For a separate frozen-weight revalidation without a new model search:

```bash
BOT_ENV=live ./venv/bin/python3 -u -m train_model.monthly_pooled --revalidate-only --apply
```

Campaign and cache locks prevent overlapping writes. A nonzero exit indicates a
technical failure; a completed report containing rejected or insufficient
candidates is a normal outcome, and keeps those current models in place.
