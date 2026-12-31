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

## Rejected quote ages, condition metadata and fixed-policy cost sensitivity

The paper_cost_sensitivity command reads the saved paper audit snapshot and
latest universe comparison report. It reports quote-age bands by symbol,
session, submission/fill reference and rejection reason. Age bands are future,
0–0.5s, 0.5–1s, 1–2s, 2–5s, 5–15s, 15–60s, >60s and unknown. Fill references,
distinct orders and unique quote-reference keys are counted separately so that
partial fills are not mistaken for independent observations. It reports which
age-rejected quotes pass the other numeric price/size checks without accepting
those quotes or widening the two-second default.

Older snapshots did not retain condition codes, exchange identifiers or tape.
Future audit snapshots now retain those fields. --enrich-conditions uses the
verified paper API to request the same historical SIP quote at/before each saved
reference time. Metadata is added only when timestamp (including nanoseconds),
bid/ask prices and sizes exactly match the saved quote. Price/timestamp/size
fields are never replaced. Provider revisions/mismatches and access failures
remain explicit unknowns. The enriched snapshot is saved separately; the
original audit snapshot is not modified. Missing quotes are not backfilled.

Condition names are fetched from the official quote-condition metadata endpoint
for the quote's matching tape A/B/C. Unknown codes/tapes remain unmapped. A
single condition applies to both sides; a two-code list refers to bid then ask.
No fuzzy interpretation or new condition-acceptance gate is introduced. A quote
classified numerically OK by the old audit can still carry a condition needing
review. Age alone does not establish that the last displayed quote expired, and
this evidence does not justify silently relaxing quote freshness.
See [Alpaca historical quote fields](https://docs.alpaca.markets/us/reference/stockquotesingle-1)
and [condition-code mappings](https://docs.alpaca.markets/us/reference/stockmetaconditions-1).

The predefined cost grid is 5, 7.5, 10 and 15 bps. This is frozen-policy repricing,
not model fitting. Features, probabilities, target labels, selected timestamps,
per-fold thresholds and unsupported-fold abstentions remain unchanged. Every
selected horizon pays the specified round-trip cost. The 10-bps control must
reproduce the saved report's return, trade count, profit factor and drawdown.
Per-session returns compound independently and are not additive contributions.
Probability scores refer to the unchanged original event at every cost level.
No alternative-cost promotion check or winner selection is performed. Original
10-bps research checks are retained as source evidence; production settings and
promotion gates are unchanged. Uniform extended-hours cost scenarios remain
hypothetical because the paper audit has not established those execution costs.

Run against the existing evidence files as follows. Only condition enrichment
uses online account reads, and no new fills/history/model fitting are required.
It can take several minutes because of historical quote request limits.

```bash
cd ~/trading-bot
set -o pipefail
mkdir -p logs_paper/execution_cost_sensitivity
stamp=$(date -u +%Y%m%dT%H%M%SZ)
BOT_ENV=paper /usr/bin/flock -n -E 75 /tmp/trading-bot-paper-cost-audit.lock \
  ./venv/bin/python3 -u -m checks.paper_cost_sensitivity \
  --audit-snapshot logs_paper/execution_cost_audit/paper_costs_20261230T204838Z_snapshot.json \
  --comparison-report logs/intraday_universe_comparison/ABBV_universe_20261230T192658Z.json \
  --enrich-conditions \
  2>&1 | tee "logs_paper/execution_cost_sensitivity/sensitivity_${stamp}.log"
```

Omit --enrich-conditions for completely offline analysis. Legacy snapshots will
then report unknown conditions while still supplying quote ages and costs.
Outputs are a combined JSON report, quote-reference CSV, model/scenario CSV and,
when enrichment is requested, a separate enriched snapshot for offline replay.
A passed-looking alternative-cost scenario is descriptive evidence and never an
automatic recommendation to lower the default or deploy a model.
