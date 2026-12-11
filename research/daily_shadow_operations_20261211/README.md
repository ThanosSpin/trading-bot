# Unattended daily shadow operations

The existing VM journal remains authoritative. This operational release preserves the currently deployed frozen checkout, its two candidate binaries, feature fingerprint and all journal entries. No live trading checkout, production Python environment, scheduler or production models are updated.

## Installation

From the laptop project directory, in a normal Terminal with the verified SSH session:

```sh
python3 connect_daily_shadow_vm.py --connect
python3 install_daily_shadow_services.py
```

The installer reads the successful deployment report in `logs/vm-deploy-*/deployment.json`, checks that the laptop worker is stopped, verifies the VM journal and frozen artifacts, and prepares hash-checked operational scripts under `~/.local/share/tradingbot-daily-shadow-ops/`. It validates unit syntax on the VM before replacing the detached shadow worker. Passwordless sudo is required only to install/manage the three named systemd units. Unmanaged units with the same names are not overwritten. Production services are untouched. VM installation is complete only after `SHADOW SERVICES VERIFIED` and a saved `logs/service-install-TIMESTAMP/service-install.json` receipt.

The installer verifies that the prior journal hash-chain prefix is preserved and that both the worker service and monitoring timer are enabled and active. If conversion fails, keep the laptop stopped and inspect the VM; do not create a second authoritative worker or replace the journal from an older handoff.

## Automatic operation

- `tradingbot-daily-shadow.service` starts at VM boot and restarts the isolated worker after a crash, with a 30-second delay. A lightweight supervisor also ends a child whose heartbeat fails to progress for 15 minutes, allowing systemd to restart it. Operator `systemctl stop` is respected.
- `tradingbot-daily-shadow-monitor.timer` checks every five minutes and catches up after downtime. The monitor uses only the standard library, avoiding another loaded ML process on the 1GB VM.
- Worker and monitor run as the existing VM user, at lower CPU/I/O priority. Filesystem writes are restricted to the shadow store. Model artifacts and source remain read-only to the service.
- The monitor verifies the journal chain, pinned candidate hashes, forecast/settlement links and prospective timestamps. It reports stale heartbeats, worker errors, missed forecasts and overdue settlements. API errors are reported and retried by the original worker; they are not hidden by repeated forced restarts.

Operational outputs live under the VM store's `reports/ops/`: `health.json`, `health_alerts.jsonl`, and review checkpoint files. Changed health findings and recovery are logged; this does not send email or chat notifications. The monitor calendar spans 400 calendar days from the experiment start, and flags exhaustion if the experiment continues beyond that range.

## Review after 60 NYSE sessions

The experiment began with the December 11, 2026 session. The pinned NYSE calendar puts session 60 on **March 10, 2027**; settlement/review becomes eligible **March 11, 2027 at 07:20 Athens time**. The monitor generates the checkpoint once the outcomes arrive, allowing a 30-minute grace period before publishing an explicitly incomplete scheduled-session review. Weekends and NYSE holidays do not count as sessions.

`first_60_scheduled_sessions.json` covers the first 60 scheduled sessions and explicitly lists missed forecasts or unsettled outcomes. A separate `first_60_settled_sessions.json` is created only after 60 prospective sessions have actually settled. Missing sessions never become synthetic evidence. Review files are atomically created without overwriting prior checkpoints; source snapshots are hash-verified before creation. Each report includes virtual returns, close drawdowns, cost stress, entry counts, evidence counts and the journal head.

Review is a manual checkpoint, not a promotion decision. Sparse trades or gaps can require a longer test. The worker continues after session 60; it neither stops automatically nor promotes candidates.

## Status and maintenance

Fetch current health and any review files back to the laptop:

```sh
python3 install_daily_shadow_services.py --status
```

This is read-only on the VM and saves `logs/service-status-TIMESTAMP.json`. It also flags a monitor report older than ten minutes. The SSH session is needed only for installation/status retrieval, not for ongoing VM operation.

On the VM:

```sh
sudo systemctl status tradingbot-daily-shadow.service
sudo systemctl status tradingbot-daily-shadow-monitor.timer
journalctl -u tradingbot-daily-shadow.service -n 40 --no-pager
journalctl -u tradingbot-daily-shadow-monitor.service -n 40 --no-pager
```

Use `sudo systemctl stop tradingbot-daily-shadow.service` for an intentional stop; use `sudo systemctl start tradingbot-daily-shadow.service` to resume. Keep the laptop worker stopped. Monitor alerts do not backfill missed forecasts. Initial cutover and subsequent service-installation receipts are retained separately, preserving their historical meaning.

## Validation and limits

Targeted tests cover read-only hash-chain verification, tampering, missing-session accounting, exchange holidays/DST, 59-versus-60 settlement windows, immutable review writes, supervisor child identity/progress, real child crashes and stuck-child termination, journal preservation and unit configuration boundaries. The actual Linux units are validated with `systemd-analyze verify` during installation. A VM reboot is not performed automatically because it would interrupt production.

Automatic restart does not guarantee broker data availability or continued VM availability. No external notification destination or off-VM journal backup is configured by this change. Operational scripts do not write forecast or settlement events; those remain the responsibility of the frozen shadow adapter.

References: https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html and https://www.freedesktop.org/software/systemd/man/latest/systemd.timer.html .
