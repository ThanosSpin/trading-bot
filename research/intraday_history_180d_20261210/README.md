# Longer intraday history experiment

This experiment tests sample sufficiency using paired 60- and 180-calendar-day Alpaca SIP snapshots. Both end before December 10, 2026 in New York. SIP bars are split-adjusted and include premarket, regular and after-hours sessions. Daily snapshots are copied from the existing 3-year cache into both datasets.

The provider differs from the earlier Yahoo training run. Use the paired SIP control to assess history length. Proportional walk-forward and holdout windows have different dates for 60 and 180 days; their returns are not a controlled comparison of predictive performance. Both periods overlap previously examined history and do not supply a new independent holdout.

Calibration still reserves at least five New York dates and requires five examples of each direction class. Purging, regime filtering, model families, costs and promotion gates are unchanged. Only shadow runs can load a longer offline history. An incomplete preparation manifest blocks training.

## Reproduction

Use an unused output directory for a new download. The preparer performs market-data reads, validates coverage, and writes hashes and session counts to its manifest. It never submits orders or changes active models.

```bash
python prepare_intraday_research_data.py \
  --output-dir research/intraday_history_180d_NEW \
  --history-days 180

python monthly_model_retrain.py --shadow --no-email \
  --daily-single-stage --intraday-calibration-sessions 5 \
  --offline-data-dir research/intraday_history_180d_NEW/60d

python monthly_model_retrain.py --shadow --no-email \
  --daily-single-stage --intraday-calibration-sessions 5 \
  --intraday-history-days 180 \
  --offline-data-dir research/intraday_history_180d_NEW/180d
```

Generated parquet snapshots are excluded from Git. Source, tests, manifests and reports can be reviewed and committed.

## Results

| Metric | 60-day SIP control | 180-day SIP experiment |
|---|---:|---:|
| Intraday models evaluated | 6/10 | 9/10 |
| Training failures (all modes) | 4 | 1 |
| Candidates accepted (all modes) | 0 | 0 |
| Active models promoted | 0 | 0 |

| Intraday model | 60 days | 180 days |
|---|---|---|
| NVDA/intraday_mr | training_failed | rejected |
| NVDA/intraday_mom | rejected | rejected |
| AAPL/intraday_mr | rejected | rejected |
| AAPL/intraday_mom | rejected | rejected |
| SPY/intraday_mr | rejected | rejected |
| SPY/intraday_mom | rejected | training_failed |
| ABBV/intraday_mr | training_failed | rejected |
| ABBV/intraday_mom | training_failed | rejected |
| PLTR/intraday_mr | training_failed | rejected |
| PLTR/intraday_mom | rejected | rejected |

Longer history allowed NVDA mean reversion, both ABBV models and PLTR mean reversion to complete. SPY momentum failed with 180 days: one calibration window contained only three directional examples, all positive. It completed with 60 days, so sample sufficiency is not monotonic in history length when date windows and regimes change.

All evaluated candidates were rejected. More training history improved sample feasibility without establishing deployable predictive performance. The probability, return, trade-count and execution-validation gates remain in force.

Verification: 32 focused tests passed; all 121 active model artifact hashes remained unchanged.

Full results: `control_report.json`, `experiment_report.json`, and `comparison.json`. Snapshot sources, hashes, session counts and cutoff: `manifest.json`.
