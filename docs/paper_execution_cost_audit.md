# Paper execution spread and slippage audit

The command reads individual Alpaca paper FILL activities, each linked order's
broker submitted_at timestamp and historical SIP quotes. It never submits,
cancels or replaces an order and does not change strategy configuration. Local
trades_*.csv timestamps/prices are insufficient to establish quote-relative
execution costs and are not silently substituted for broker records. Locally
simulated symbol trades without Alpaca fills are outside this audit.

Online execution requires BOT_ENV=paper, the existing expected paper account-ID
verification and the paper endpoint. The default window is the preceding 90
days, ending 30 minutes ago, so historical SIP requests avoid the real-time
subscription window. FILL activities are paginated/deduplicated by activity ID;
partial fills retain their individual quantities, prices and transaction times.
Quotes are requested descending at or before submission/fill time, without an
IEX or Yahoo fallback. Entitlement failures, missing/stale/crossed/zero-size
quotes and invalid timestamps remain visible. Missing costs are null, not zero.

The default maximum quote age is two seconds. A latest quote is never drawn
from after the benchmark timestamp, including nanosecond differences. Prices
are unadjusted contemporaneous fills/quotes, not split-adjusted historical bar
prices. Submission means broker submitted_at, not the strategy's decision time;
pre-submission decision delay cannot be reconstructed by this command.

## Measures

- Quoted full spread = 10,000 * (ask-bid) / midpoint, in basis points.
- Signed one-way midpoint cost = 10,000 * side * (fill-midpoint) / midpoint,
  with side +1 for buys and -1 for sells.
- Beyond-touch slippage uses the ask for buys and bid for sells as reference,
  with the same midpoint denominator. One-way midpoint cost already includes
  the half-spread; adding the spread again would double-count it.
- Submission-reference costs include movement during the order's lifetime.
  Fill-reference costs use the contemporaneous quote. Signed midpoint movement
  is reported separately. Resting limit orders therefore appear in separate
  symbol/session/order-type cohorts and do not calibrate immediate market cost.
- Negative cost values represent observed price improvement and are retained.

Observed buy/sell flow is matched FIFO by symbol and quantity within the chosen
window. These are execution-cost matches, not tax lots, position PnL or proven
flat-to-flat cycles. Unmatched inventory is excluded and counted. Partial fills
and matched portions are not independent trades. The primary simulation cohort
requires both orders to be market orders in the same regular session, each with
submission-to-fill within 30 seconds in that session, and a 30–90 minute holding
interval. This excludes queued/overnight market orders from the arrival-cost
estimate. Other fills remain in their cohort summaries and CSV evidence.

Matched round-trip cash cost is

    qty * ((buy_fill - buy_reference_mid) + (sell_reference_mid - sell_fill))

and basis-point cost divides that amount by qty * buy_reference_mid, then
multiplies by 10,000. The primary reference is the broker-submission midpoint on
each leg. Weighted round-trip means use buy-reference notional. Coverage counts
portions with both arrival quotes and also reports their buy-fill-notional
coverage. Distribution quantiles are unweighted across matched portions and
should not be interpreted as an independent-trade confidence interval.

The evidence screen requires 30 distinct exit orders, five exit sessions and
90% measurable comparable portions/notional. Smaller samples are still reported
as limited paper evidence. This screen is not a statistical confidence guarantee.
Commission, regulatory and other fees are not measured. Alpaca paper execution
omits live effects such as latency slippage, queue position and market impact.
A paper execution estimate below 10 bps does not establish that a live all-in
10-bp allowance is excessive. No fee/cost setting is automatically changed.
See [Alpaca paper execution assumptions](https://docs.alpaca.markets/us/docs/paper-trading)
and [historical SIP access](https://docs.alpaca.markets/us/docs/market-data-faq).

## Run and replay

```bash
cd ~/trading-bot
set -o pipefail
mkdir -p logs_paper/execution_cost_audit
stamp=$(date -u +%Y%m%dT%H%M%SZ)
BOT_ENV=paper /usr/bin/flock -n -E 75 /tmp/trading-bot-paper-cost-audit.lock \
  ./venv/bin/python3 -u -m checks.paper_execution_costs \
  --symbols ABBV --days 90 \
  2>&1 | tee "logs_paper/execution_cost_audit/audit_${stamp}.log"
```

Optional --start and --end accept UTC dates or timezone-aware ISO timestamps.
End is exclusive and must be at least 16 minutes old. --symbols accepts multiple
symbols; --max-quote-age-seconds changes the declared freshness rule, and
--assumed-round-trip-bps changes only the comparison number. Limits are not
silently relaxed when coverage is poor. All account fills for selected symbols,
including manual orders, are included without model attribution.

The output directory contains a summary JSON, raw audit snapshot JSON, per-fill
measurements CSV and FIFO-match CSV. The snapshot includes only required fill,
order and quote evidence, with no API credentials. It can be replayed offline
with --snapshot PATH_TO_SNAPSHOT_JSON. Live accounts are rejected in online
mode. The original source files, trading behavior and model promotion gates
remain unchanged.
