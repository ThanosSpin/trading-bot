# Daily shadow VM handoff

Use branch `research/daily-shadow-vm` in a separate checkout. The live bot checkout, model directory, scheduler and Python environment must stay on their existing versions. This branch also preserves the preceding daily/intraday research, diagnostic fixes and tests; do not merge it into the live checkout as a deployment shortcut.

## Isolated environment

Use Python 3.10 (frozen run: 3.10.16), create a dedicated venv outside the repository and install `requirements-daily-shadow.txt`. The feature fingerprint pins relevant package versions; mismatches fail closed. No retraining is required. Copying checkpoints preserves their SHA-256 identities.

```sh
python3.10 -m venv ~/venvs/daily-shadow
~/venvs/daily-shadow/bin/python -m pip install -r requirements-daily-shadow.txt
~/venvs/daily-shadow/bin/python -m unittest tests.test_daily_shadow tests.test_daily_broad_training tests.test_daily_portfolio_nav tests.test_daily_training_mix
```

Historical data reads use the existing Alpaca broker configuration loaded from `.env`. Provision credentials through the VM's existing secure configuration; never put `.env` in Git or the handoff bundle. The broker module currently validates all three configured account credentials at import, although the shadow adapter uses only the selected account's historical data API. The shadow has no order submission calls.

## Preserve the existing experiment

At the FINAL cutover, stop the laptop worker and package a fresh, quiescent store:

```sh
python daily_shadow_adapter.py stop
python daily_shadow_handoff.py package --bundle logs/daily-shadow-vm-final
```

Packaging refuses an active worker. If it reports that the worker is still stopping, wait for the lock to release and retry. The bundle contains a SQLite backup, all referenced input snapshots, the two hash-pinned checkpoints, requirements and transport checksums. No credentials or worker PID files are included. Keep it outside Git. Transfer it securely to a new directory on the VM. Never overwrite an existing authoritative VM journal. A test bundle is only a checkpoint; if the laptop resumes, make a NEW final bundle at cutover.

On the VM, from the isolated checkout (replace `BUNDLE` with the actual absolute directory):

```sh
python daily_shadow_handoff.py verify --bundle BUNDLE
python daily_shadow_adapter.py health --store BUNDLE/store --artifact-dir BUNDLE/artifacts --check-data
python daily_shadow_adapter.py status --store BUNDLE/store --artifact-dir BUNDLE/artifacts
python daily_shadow_adapter.py start --store BUNDLE/store --artifact-dir BUNDLE/artifacts
python daily_shadow_adapter.py status --store BUNDLE/store --artifact-dir BUNDLE/artifacts
```

Always use the dedicated environment's Python. `--artifact-dir` relocates checkpoint lookup while preserving original journal entries and candidate hashes. Historical absolute paths remain audit metadata; input snapshots are resolved from the transferred store by content hash. No event is rewritten or backfilled. A changed environment or feature fingerprint requires resolving the mismatch, not editing the journal.

Verify a fresh heartbeat, `worker_healthy: true`, no `last_error`, successful SIP health check and an identical transferred journal head. Keep only the VM worker authoritative after cutover. `start` launches a detached process; it does not install a reboot/startup service. Add service management only after verifying the manual deployment.

To stop the VM worker, use the same arguments with `stop`. If deployment fails before the VM starts, restart the laptop with `python daily_shadow_adapter.py start`. If the VM has already recorded new events, stop it and transfer its latest store back before resuming the laptop; do not discard or splice journals.

## Checkpoint validation

84 focused research/validation tests passed locally, including hash-preserving relocation, transport checksum tampering, active-worker backup refusal, prospective deadlines, duplicate protection and chronological settlement. Frozen model binaries, journals, downloaded parquet snapshots, credentials and the uploaded training PDF are excluded from Git. Research source, tests, reports and manifests are included.

A live test snapshot can be prepared without stopping the source:

```sh
python daily_shadow_handoff.py package --snapshot --bundle logs/daily-shadow-vm-checkpoint-20261211
```

This uses SQLite's atomic backup API and inventories the backed-up event head. It is marked `live_snapshot: true` and is for verification only. The laptop remains authoritative. Never start a second worker on this snapshot while the laptop continues; a final stopped-source bundle is required for cutover.
