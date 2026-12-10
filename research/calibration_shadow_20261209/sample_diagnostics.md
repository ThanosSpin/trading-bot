# Training sample diagnostics

No estimators were trained and no artifacts were replaced. Validation requirements are unchanged.

## Scope

Original run: 20261210T001041. Original raw extended-hours inputs were not retained in the available cache. Counts recovered from staged artifacts describe successful folds only. Failed-fold counts cannot be reconstructed exactly from this cache.

The cached analysis uses local 60d/15m snapshots and the current feature code. These inputs differ from the original run, so results are diagnostic, not a before/after performance comparison. No network data was fetched.

## Flat candles

The feature code now sets body and wick ratios to zero only for equal, positive OHLC values. Previously their zero denominator produced NaNs. Missing or inconsistent zero-range OHLC remains invalid. A regression test verifies retention of a valid flat candle and exclusion of missing OHLC.

ABBV local cache: 1,560 regular-hours bars, August 7–October 30, 2026; no flat candles. This cache cannot measure how many extended-hours rows the fix would recover in the PDF run.

## Cached folds

Fit/calibration/policy counts are after label purging and regime routing. Direction counts exclude neutral labels. Passing these sample checks does not imply good predictive performance.

| Model | Fold | Fit | Calibration | Policy | Calibration direction 0 / 1 | Sample issues |
|---|---:|---:|---:|---:|---|---|
| NVDA/intraday_mr | 1 | 80 | 16 | 34 | 0 / 0 | Insufficient calibration evidence: direction |
| NVDA/intraday_mr | 2 | 110 | 47 | 38 | 0 / 0 | Insufficient calibration evidence: direction |
| NVDA/intraday_mr | 3 | 131 | 46 | 19 | 0 / 0 | None |
| NVDA/intraday_mr | 4 | 160 | 21 | 27 | 0 / 0 | Insufficient calibration evidence: direction |
| NVDA/intraday_mom | 1 | 60 | 34 | 6 | 0 / 0 | None |
| NVDA/intraday_mom | 2 | 80 | 3 | 8 | 0 / 0 | Too few rows after purging/regime routing; Insufficient calibration evidence: direction; Insufficient calibration evidence: movement |
| NVDA/intraday_mom | 3 | 99 | 14 | 31 | 0 / 0 | Insufficient calibration evidence: direction |
| NVDA/intraday_mom | 4 | 120 | 39 | 33 | 0 / 0 | None |
| AAPL/intraday_mr | 1 | 75 | 15 | 14 | 0 / 0 | Insufficient calibration evidence: direction; Insufficient calibration evidence: movement |
| AAPL/intraday_mr | 2 | 96 | 22 | 34 | 0 / 0 | Insufficient calibration evidence: direction |
| AAPL/intraday_mr | 3 | 120 | 50 | 32 | 0 / 0 | None |
| AAPL/intraday_mr | 4 | 144 | 33 | 38 | 0 / 0 | Insufficient calibration evidence: direction |
| AAPL/intraday_mom | 1 | 65 | 35 | 26 | 0 / 0 | None |
| AAPL/intraday_mom | 2 | 94 | 28 | 12 | 0 / 0 | None |
| AAPL/intraday_mom | 3 | 110 | 10 | 18 | 0 / 0 | Insufficient calibration evidence: direction; Insufficient calibration evidence: movement |
| AAPL/intraday_mom | 4 | 136 | 27 | 22 | 0 / 0 | Insufficient calibration evidence: direction |
| SPY/intraday_mr | 1 | 77 | 38 | 26 | 0 / 0 | None |
| SPY/intraday_mr | 2 | 106 | 20 | 15 | 0 / 0 | Insufficient calibration evidence: direction |
| SPY/intraday_mr | 3 | 124 | 17 | 23 | 0 / 0 | Insufficient calibration evidence: direction |
| SPY/intraday_mr | 4 | 146 | 30 | 6 | 0 / 0 | None |
| SPY/intraday_mom | 1 | 63 | 12 | 11 | 0 / 0 | Insufficient calibration evidence: direction; Insufficient calibration evidence: movement |
| SPY/intraday_mom | 2 | 84 | 30 | 25 | 0 / 0 | Insufficient calibration evidence: direction |
| SPY/intraday_mom | 3 | 106 | 43 | 27 | 0 / 0 | Insufficient calibration evidence: direction |
| SPY/intraday_mom | 4 | 124 | 30 | 62 | 0 / 0 | Insufficient calibration evidence: direction; Insufficient calibration evidence: movement |
| ABBV/intraday_mr | 1 | 68 | 27 | 23 | 0 / 0 | None |
| ABBV/intraday_mr | 2 | 94 | 27 | 18 | 0 / 0 | None |
| ABBV/intraday_mr | 3 | 114 | 25 | 22 | 0 / 0 | None |
| ABBV/intraday_mr | 4 | 141 | 27 | 27 | 0 / 0 | Insufficient calibration evidence: direction |
| ABBV/intraday_mom | 1 | 72 | 23 | 17 | 0 / 0 | None |
| ABBV/intraday_mom | 2 | 96 | 23 | 28 | 0 / 0 | Insufficient calibration evidence: direction |
| ABBV/intraday_mom | 3 | 116 | 35 | 28 | 0 / 0 | None |
| ABBV/intraday_mom | 4 | 139 | 33 | 33 | 0 / 0 | None |
| PLTR/intraday_mr | 1 | 79 | 23 | 35 | 0 / 0 | None |
| PLTR/intraday_mr | 2 | 104 | 40 | 32 | 0 / 0 | None |
| PLTR/intraday_mr | 3 | 125 | 38 | 32 | 0 / 0 | None |
| PLTR/intraday_mr | 4 | 152 | 39 | 49 | 0 / 0 | None |
| PLTR/intraday_mom | 1 | 61 | 27 | 5 | 0 / 0 | None |
| PLTR/intraday_mom | 2 | 86 | 10 | 14 | 0 / 0 | Insufficient calibration evidence: direction; Insufficient calibration evidence: movement |
| PLTR/intraday_mom | 3 | 105 | 22 | 18 | 0 / 0 | None |
| PLTR/intraday_mom | 4 | 128 | 21 | 11 | 0 / 0 | None |

## Next step

Use fresh extended-hours inputs for a shadow run and retain the new per-fold diagnostics. Do not lower calibration minimums or promote candidates based on these sample counts.

Full counts, source hashes and original successful-fold counts: `sample_diagnostics.json`. Reproduce from the repository root with `python research/calibration_shadow_20261209/diagnose_training_counts.py`.
