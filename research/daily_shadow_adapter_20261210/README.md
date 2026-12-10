# Prospective daily virtual shadow experiment

Two frozen next-day CatBoost candidates run independently: pooled_five_catboost and pooled_broad_catboost. Training universes differ; eligible simulated trades remain NVDA, AAPL, SPY, ABBV and PLTR. Checkpoint hashes come from the frozen_candidates/manifest.json in the daily broad-training report. Live models and broker orders are untouched.

Each virtual portfolio starts at $100,000. Forecasts are expected returns, with the frozen 15-basis-point entry threshold and per-symbol tuning qualification. At most two qualifying symbols receive 50% budget each, including entry costs. Unused capital stays in cash. Fractional simulated positions enter at the following regular open and exit at that session's regular close. Reported costs are 10 bps round trip and a separate 20 bps stress portfolio. Daily OHLC fills are a simulation, not evidence of executable broker fills; overnight cash has zero yield. These candidates have no automatic promotion path.

Completed feature-session data becomes available the following calendar day at 00:20 New York time. Both candidates' forecasts commit atomically before 09:25 New York on the entry day. Settlement waits until 00:20 New York on the following calendar day. Exchange calendars handle weekends, holidays, daylight saving and early closes. Changed artifacts or feature implementations, stale input, late forecasts and backwards machine clocks stop recording. Missed windows are logged without backfilling. Ordered settlements prevent portfolio-state races.

The SQLite event journal uses update/delete rejection triggers, unique event keys and a verified SHA-256 chain. Input snapshots are content-addressed, hash checked and made read-only. This is application-level append-only logging with tamper detection: it trusts the machine clock and is not externally timestamped or protected against a machine owner rewriting the entire store. Back up the entire logs/daily_shadow directory separately. Mutable heartbeat files and exported reports are derived operational views, not the event journal.

## Commands

Run from the project directory using tradingbot_env:

```sh
python daily_shadow_adapter.py init
python daily_shadow_adapter.py start
python daily_shadow_adapter.py status
python daily_shadow_adapter.py export
python daily_shadow_adapter.py stop
```

The worker reads historical SIP daily bars and maintains virtual portfolios only. It polls every 60 seconds and fetches bars only when a forecast or settlement is due. The detached worker requires the computer to stay awake; no reboot/startup service is installed. `start` prevents duplicate workers using a process lock. Restart after a reboot with the same store and checkpoints.

For one synchronous pass use `python daily_shadow_adapter.py run`. Manual `record --asof YYYY-MM-DD` and `settle --trade-date YYYY-MM-DD` enforce the same timing rules. `preview --asof YYYY-MM-DD --data-dir research/daily_panel_2016_20261209` produces an explicitly historical, unlogged preview; it cannot backfill prospective evidence. Offline data provenance is recorded explicitly.

## Initial schedule

Initialized December 10, 2026, with zero forecast batches and zero outcomes. First feature session: December 10; first simulated trade session: December 11. The forecast window is December 11, 07:20–16:25 Athens time (00:20–09:25 New York); simulated entry is 16:30 Athens and exit 23:00 Athens. Settlement becomes eligible December 12 at 07:20 Athens. Check status for worker health and errors. A running worker is not a guarantee of data availability.

Validation: nine dedicated tests cover atomic candidate batches, duplicate protection, stale/changed inputs, late commit rejection, settlement timing and ordering, calendar transitions, journal tampering and cash-only outcomes. Related daily/intraday research and validation tests are also run. Historical research remains retrospective and does not establish prospective profitability.
