# Market data quality and access audit

Scope: saved 180-day SIP research inputs plus bounded read-only market-data probes. No models were fitted, no orders submitted, no subscriptions changed and no active artifacts replaced.

## Findings

1. The NVDA execution interval is corroborated by raw trades, one-minute OHLC and the saved 15-minute bar. The 16:40 New York minute on December 9 reached $123, with identical raw and split-adjusted prices. A five-share $125.05 print matches the reported fill price/size within 0.6 ms. Public trade IDs do not prove an order linkage. A close-sampled line chart can omit an intraminute low; Yahoo-specific chart construction was not independently inspected. The exact bot limit-price source remains unproven without its execution logs.

2. The large daily-vs-intraday price differences were largely a comparison-basis problem. The cached Yahoo daily loader uses auto_adjust=True; the SIP research snapshot is split-only and its last regular intraday close also differs from a daily closing-auction convention. Comparing fully adjusted daily bars on both sides leaves maximum differences below 0.3 bps for every symbol. Raw-vs-split prices agree during this six-month period; this does not establish that historical split handling is unnecessary.

3. Historical quotes/trades and sector bars are accessible with the existing connection. The recent-SIP request was rejected by the subscription. Historical research can proceed without a purchase; a live SIP quote feature would require an explicit entitlement decision or a separately trained and verified alternative feed. The account plan name/billing was not inspected.

4. Regular-hours bar coverage is complete in this sample. ABBV extended-hours observations and quote updates are sparse. Four sampled missing ABBV bars re-query as absent while only odd-lot trades are returned, consistent with condition-based OHLC eligibility. This does not establish the cause of every missing slot. Never turn these gaps into synthetic zero-return or zero-volume observations automatically.

## Local integrity and calendar coverage

The expected grid uses 04:00 through regular close plus four hours. The November 27 early-close session ends at 17:00, corroborated by Nasdaq ETA2026-69 and NYSE schedules. The previous naive 20:00 grid counted twelve non-trading slots as missing for each symbol. This correction is audit-only; production session code was not changed. The scope excludes overnight sessions; an outside-scope label does not mean all markets were closed.

| Symbol | Rows | Invalid OHLC | Duplicate times | Missing regular | Missing premarket | Missing after-hours | Intrabar ranges >5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVDA | 7924 | 0 | 0 | 0 | 0 | 0 | 9 |
| AAPL | 7924 | 0 | 0 | 0 | 0 | 0 | 3 |
| SPY | 7924 | 0 | 0 | 0 | 0 | 0 | 0 |
| ABBV | 4952 | 0 | 0 | 0 | 1669 | 1303 | 2 |
| PLTR | 7916 | 0 | 0 | 0 | 8 | 0 | 9 |

All five source snapshot hashes match preparation. No missing cells, nonpositive prices, negative volumes or off-grid timestamps were found. Large ranges are review flags, not automatic exclusions: removing genuine extreme events would bias the evaluation. See flagged_bars.csv.

## Price-basis reconciliation

| Symbol | Raw/split maximum difference (bps) | Raw/all-adjusted maximum difference (bps) | Fully adjusted daily vs Yahoo maximum difference (bps) |
|---|---:|---:|---:|
| NVDA | 0.0000 | 27.367 | 0.2896 |
| AAPL | 0.0000 | 16.355 | 0.1728 |
| SPY | 0.0000 | 50.378 | 0.0698 |
| ABBV | 0.0000 | 131.452 | 0.1915 |
| PLTR | 0.0000 | 0.000 | 0.0005 |

Do not mix raw historical quotes with split/dividend-adjusted price levels. Dimensionless quote spread and size imbalance avoid some scaling issues, but price/size units and corporate-action bases still need explicit validation before joining features.

## Account-access probes

| Input | Observed result | Limits of the check |
|---|---|---|
| SIP historical quotes | NVDA samples returned for 2016, 2021 and 2024; all five symbols returned December 9 samples across regular/extended sessions after expanding sparse windows | Sparse pilot samples do not establish continuous history |
| SIP historical trades | 2021 samples returned for all five symbols; December 9 NVDA fill tape corroborated | Not a complete trade/correction audit |
| Older intraday bars | 2021 15-minute bars returned for all five symbols | One sampled day; no claim of uninterrupted multi-year coverage |
| Sector bars | XLK, XLV and SMH returned across the requested 180-day interval | Extended-session coverage differs by instrument |
| Recent SIP quote | failed | subscription does not permit querying recent SIP data |
| Latest IEX quote | ok | Timestamp/freshness recorded in audit.json; access is not assurance of fresh extended-hours quotes |

Official individual-account pricing checked for this audit: Basic is free, Algo Trader Plus is listed at $99/month; stock/ETF historical data is listed since 2016, with a latest-15-minute restriction on Basic. No paid change was made. Historical SIP success does not prove a paid plan.

## Pilot quote spreads

These are quote-event medians in short, capped samples, not time-weighted full-session spread estimates or executable cost forecasts. Four empty five-second windows were expanded to the preceding five minutes; those samples are labelled. Quote age must be included in any later feature design.

| Symbol | Session | Sample | Quotes | Median spread (bps) | 95th percentile (bps) |
|---|---|---|---:|---:|---:|
| NVDA | premarket | 5 seconds | 9 | 3.80 | 5.32 |
| NVDA | regular | 5 seconds | 673 | 1.50 | 1.50 |
| NVDA | after_hours | 5 seconds | 50 | 12.66 | 17.86 |
| AAPL | premarket | trailing 5 min | 42 | 8.50 | 11.90 |
| AAPL | regular | 5 seconds | 70 | 1.28 | 2.84 |
| AAPL | after_hours | trailing 5 min | 15 | 8.83 | 11.96 |
| SPY | premarket | 5 seconds | 445 | 0.83 | 1.11 |
| SPY | regular | 5 seconds | 1000 | 0.28 | 0.41 |
| SPY | after_hours | 5 seconds | 2 | 5.24 | 5.24 |
| ABBV | premarket | 5 seconds | 2 | 76.29 | 85.71 |
| ABBV | regular | 5 seconds | 12 | 6.06 | 10.72 |
| ABBV | after_hours | 5 seconds | 1 | 15.45 | 15.45 |
| PLTR | premarket | trailing 5 min | 158 | 27.47 | 32.49 |
| PLTR | regular | 5 seconds | 61 | 3.73 | 5.33 |
| PLTR | after_hours | trailing 5 min | 88 | 19.91 | 26.55 |

Several extended-session pilot spreads exceed the previous universal 10-bps research cost allowance. Do not extrapolate these short samples into a complete cost model, but do not assume 10 bps is adequate for every symbol/session either. No model results were recalculated here.

## Sector proxy coverage

Proposed fixed research proxies: NVDA -> SMH, AAPL/PLTR -> XLK, ABBV -> XLV; SPY remains the broad-market reference. These are broad industry/sector choices, not reconstructed historical classifications or historical ETF membership.

| Asset | Proxy | Premarket exact-bar coverage | Regular exact-bar coverage | After-hours exact-bar coverage |
|---|---|---:|---:|---:|
| NVDA | SMH | 99.1% | 100.0% | 98.0% |
| AAPL | XLK | 81.7% | 100.0% | 77.9% |
| ABBV | XLV | 77.9% | 100.0% | 73.3% |
| PLTR | XLK | 81.8% | 100.0% | 77.9% |

Raw ETF downloads also include out-of-scope overnight bars. Coverage above intersects only existing stock-session timestamps. Any future feature must use completed benchmark bars at or before decision time; missing benchmark rows must not be filled from the future or silently encoded as neutral.

## Inputs available for the next experiment

- Sector-relative returns/volatility: directly feasible from the downloaded ETF bars, with strongest exact-bar coverage in regular hours.
- Historical spread, quote age and displayed bid/ask size imbalance: feasible to collect. These are top-of-book observations, not full order-book depth. Validate size units; do not infer queue position or market impact from them.
- Trade count and VWAP: present in historical Alpaca bar responses but discarded by the existing five-column research snapshot preparer. They can support average-trade-size and execution-context research with consistent adjustment units.
- Multi-year intraday inputs: access probes succeeded on 2021 samples. Full coverage, corporate actions and ticker history still require a staged download/audit before training. PLTR cannot have pre-IPO history merely because the provider offers data since 2016.

Recommended scope for a later bounded feature test: regular-session sector-relative features first, holding estimators and evaluation design fixed. Quote features remain research-accessible, but their live feed/entitlement and realistic cost handling must be resolved before operational use. No new feature experiment or subscription purchase was performed in this audit.

## Evidence and sources

- audit.json: integrity counts, raw/split/all comparisons, bounded probe results and exceptions.
- NVDA_incident_1m_raw.csv / NVDA_incident_1m_split.csv / NVDA_fill_trade_sample.csv: incident evidence.
- *_aligned_daily_comparison.csv / *_all_adjustment_effect.csv: price-basis reconciliation.
- quotes_*.csv / trades_*_2021_sample.csv: access/spread samples.
- sector_*_180d.csv: sector snapshots, including outside-model-session observations.
- ABBV_missing_slot_*: sampled gap re-queries.

- [alpaca_plans](https://docs.alpaca.markets/us/docs/about-market-data-api)
- [historical_quotes](https://docs.alpaca.markets/us/reference/stockquotesingle-1)
- [thanksgiving_hours](https://www.nasdaqtrader.com/TraderNews.aspx?id=ETA2026-69)
- [nyse_hours](https://www.nyse.com/trade/hours-calendars)
- [sector_definitions](https://www.ssga.com/us/en/intermediary/capabilities/equities/sector-investing/select-sector-etfs)
- [semiconductor_proxy](https://www.vaneck.com/us/en/investments/semiconductor-etf-smh)

Verification: four audit tests passed. All five research snapshot hashes match preparation, and all 121 active model hashes match the pre-experiment snapshot. No model was retrained and no subscription was changed. See verification.json.

Reproduce into an unused directory:

```bash
python audit_research_market_data.py --output-dir research/market_data_audit_NEW
```
