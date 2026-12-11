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

## Normal-Terminal deployment launcher

When the agent workspace cannot access SSH authentication or control sockets, run the prepared launcher from a normal laptop Terminal:

```sh
python3 deploy_daily_shadow_vm.py
```

It requires the user-authenticated, host-fingerprint-pinned SSH master at `/tmp/daily-shadow-vm-session/control` and the prepared source Git bundle at `logs/daily-shadow-vm-code.bundle`. The origin branch and bundle commit must agree. The launcher transfers a hash-checked source bundle, avoiding a need to add GitHub credentials on the VM. It clones into `~/trading-bot-daily-shadow-COMMIT`, installs a dedicated venv under `~/.venvs/`, runs the 19 daily-shadow tests and checks SIP access using a symlink to the existing VM `.env`. Use `--vm-env-file /existing/path/.env` if the credential file cannot be located unambiguously. Nothing copies credentials from the laptop.

The launcher first tests a live snapshot, then stops the laptop worker and transfers a fresh final journal. It starts the VM only after final verification, waits for a healthy heartbeat and writes the observed VM status to `logs/vm-deploy-TIMESTAMP/deployment.json`. It refuses an existing VM shadow worker. If pre-activation cutover fails, it restarts the previous laptop worker when safe. After any VM activation attempt, it leaves the laptop stopped if the result is uncertain, avoiding two authoritative workers. It never updates the production checkout, production Python environment or existing schedulers. No reboot service is installed.

Use `python3 deploy_daily_shadow_vm.py --preflight-only` to install and test without stopping the laptop or starting a VM worker. Four deployment safety tests additionally cover shared-session failure without fallback, source-stop failure, exact transport and rejection of overwrites and symlinks.

### VM interpreter discovery

The launcher probes interpreter versions and `venv`/`ensurepip` support before choosing a runtime. It searches common bot environments, Conda environments and Python 3.10–3.13 executables; unsupported system Python is never selected merely because the file exists. `--vm-python /absolute/path/python` explicitly selects an existing interpreter and fails if it is unsuitable.

If no supported interpreter exists, the launcher installs Python 3.10 into `~/.local/share/tradingbot-shadow-python` using pinned uv 0.9.18 from its SHA-256-verified PyPI Linux wheel. The uv binary, cache and optional executable links stay in the shadow bootstrap's private directories; no shell profile, system Python, production environment or global PATH is modified. This fallback requires outbound HTTPS to PyPI and Astral's Python distribution host. Use `--no-managed-python` to report the inventory and stop instead. The download receipt records the uv wheel/binary hashes and Python path. Discovery/bootstrap failures occur before source-worker cutover.

References: https://docs.astral.sh/uv/guides/install-python/ and https://docs.astral.sh/uv/reference/storage/ .

### SSH failures and resumable installation

Exit 255 identifies SSH transport failure; it is not itself a model-validation failure. Before another deployment attempt run `python3 deploy_daily_shadow_vm.py --diagnose-only`. This read-only command writes `logs/vm-diagnostics-TIMESTAMP.json` with available memory/swap, free disk, load, filtered kernel OOM events when readable, and recent installer/test log tails. It runs before installation or source-worker cutover. Reopen the verified temporary SSH session if its control connection has expired.

New attempts retain `install.log`, `tests.log` and phase `.exitcode` files under the printed VM handoff directory. An absent exit-code file means phase completion is unconfirmed; never infer success from partial package output. Tests run sequentially in separate processes with one math-library thread and lower CPU priority. A conservative memory-headroom guard stops before tests when both available RAM and free swap are low. It does not resize the VM or change swap/services.

The launcher automatically reuses only `~/.venvs/daily-shadow-*` environments whose installed direct dependency versions exactly match `requirements-daily-shadow.txt`. Use `--vm-venv /home/USER/.venvs/daily-shadow-COMMIT` to select one explicitly. Fresh environments still require 3GiB free disk; reusing a matching environment requires 512MiB working space. No production environment can be selected through this reuse option. Three additional tests cover persistent phase failure status, exact-pin environment reuse and filtered OOM diagnostics.

### Durable connection helper

Use `python3 connect_daily_shadow_vm.py --connect` in a normal laptop Terminal. It uses the caller's normal Cloud SDK profile, verifies the owner's confirmed ED25519 fingerprint, and opens/reuses the one-hour SSH master with keepalives. It never copies credential databases or relies on a temporary SDK profile. SDK failures are displayed directly rather than hidden behind `CalledProcessError`. The old `/tmp/daily_shadow_vm_ssh.py` command forwards to this project helper while that compatibility file exists.

If `gcloud` reports no active account, inspect your normal SDK profile first. A missing temporary copy is not evidence that the owner's actual login was lost. After connecting, run `python3 deploy_daily_shadow_vm.py --diagnose-only` before retrying an interrupted deployment. Three connection tests cover fingerprint rejection, preservation of the caller's SDK configuration and display of underlying SDK errors.
