# Read-only pyramid volume diagnosis

Run in the laptop checkout on research/daily-shadow-vm after pulling the diagnostic commit:

```sh
python3 connect_daily_shadow_vm.py --connect
python3 diagnose_pyramid_volume.py --symbol NVDA --env live
```

The collector sends a standard-library reader over the authenticated SSH session. It reads existing signal/guard CSV rows, bounded production log tails, relevant production service journals and source identities from the production checkout, default `/home/thanosspinoulas/trading-bot`. It never imports production code, runs inference/main.py, calls broker APIs, changes configuration, writes on the VM or submits orders. No VM checkout update is needed. A private local report is saved under ignored `logs/pyramid-diagnostics-ENV-SYMBOL-TIMESTAMP.json`.

Match timestamps to the reported HOLD. Missing CSV columns mean missing instrumentation, not proof of missing underlying data. A blank recorded volume field plus a stale-model/absent-model status is consistent with the normal feature-export path being skipped and no accepted metrics fallback. It does not show that actual trading volume was below the pyramid threshold. Recent rows may differ from an earlier decision; numeric values are not automatically used to explain older HOLDs.

The source trace shows volume context is exported in the normal intraday model path or accepted metrics fallback. Production thresholds and confirmation rules are unchanged. The actual incident's upstream cause remains unconfirmed until current VM evidence is collected. Five focused tests cover read-only operation, secret exclusion, old schemas, timestamp caution, symbol filtering and absence of evidence.
