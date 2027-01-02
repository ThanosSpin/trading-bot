# Frozen daily candidate audit

This command diagnoses the ABBV daily candidate selected by the January 2027
monthly run. It reads the saved candidate, confirmation dataset, campaign and
result files; verifies candidate/data fingerprints; reproduces the saved metrics;
and writes separate audit reports. It does not fit, calibrate, download data,
change gates, install models or modify the campaign. Load only your own trusted
joblib archives.

After pulling the change on the VM:

```bash
cd ~/trading-bot
git pull --ff-only origin main
mkdir -p logs/daily_model_audit
set -o pipefail
stamp=$(date -u +%Y%m%dT%H%M%SZ)
BOT_ENV=live OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ./venv/bin/python3 -u -m train_model.audit_daily_candidate \
  --campaign-dir logs/monthly_pooled/models/historical/202701 \
  --symbol ABBV \
  --output-dir logs/daily_model_audit \
  2>&1 | tee "logs/daily_model_audit/audit_${stamp}.log"
```

The audit loads the original frozen model directly, so it can inspect a completed
campaign after the calibration-code update. It does not rerun monthly selection or
weaken the campaign's source-code protections. If prediction metrics no longer
reproduce the saved result, it fails before writing reports.

Inspect the summaries:

```bash
latest_log=$(ls -t logs/daily_model_audit/audit_*.log | head -n 1)
grep -nE '\[DAILY AUDIT (SOURCE|SUMMARY|BENCHMARK|EPISODE|SUBPERIOD|CONCENTRATION|WARNING|REPORT)\]|Traceback|ERROR' "$latest_log"
```

Each new output directory contains `audit.json`, `daily_ledger.csv`, `episodes.csv`
and `subperiods.csv`. Returns are decimals: `0.1124` means approximately `11.24%`.
PnL contributions are changes in wealth normalized to a starting value of one,
not dollar profits from an actual account.

## Accounting and interpretation

- Consecutive invested daily intervals form one position episode. The final
  episode can be marked at the holdout boundary rather than closed by a signal;
  the report distinguishes these cases.
- The strategy retains the frozen scorer's full 10-bps round-trip cost allowance
  charged at each entry. The buy-and-hold benchmark uses the identical return
  intervals and one 10-bps round-trip allowance at its initial entry. No extra
  costs are charged at month or block boundaries. Cash earns zero.
- If saved intervals contain gaps, both paths reproduce the saved intervals,
  but the benchmark is explicitly flagged as **not continuous buy-and-hold**.
  Do not treat that comparison as evidence of market-timing value.
- Monthly periods use the return interval's ending session in New York. Three
  consecutive blocks split the observations into approximately equal lengths.
  Positions and entry costs carry across these boundaries. Period returns
  compound; normalized-wealth PnL contributions add to the full-window result.
- Concentration shows the largest episode's share of positive PnL, the largest
  day's share, and the five largest days' share. The denominator excludes negative
  contributions and is stated explicitly. These shares are undefined when there
  is no positive contribution.
- Removing the best episode is a diagnostic: its entire return/cost path becomes
  flat, and the remaining intervals are compounded again. This is not a new
  trading policy or a fresh validation test.

The comparison reports return and drawdown differences; it does not claim alpha,
statistical significance or eligibility for promotion. The existing 20-trade rule
remains unchanged while this evidence is reviewed.
