# Intraday quote and execution replay

Frozen pooled Ridge/CatBoost one-hour signals were evaluated using historical SIP bid/ask quotes. No new intraday model was fitted and no live orders were submitted. This tests execution economics of existing research policies; it does not establish that adding quotes improves a forecasting model.

## Fixed replay design

Only previously qualified regular-session entries are included. A decision is taken at the completed bar timestamp; a fixed one-second execution delay is imposed. Entry uses the last available ask at or before that execution time, and exit the last available bid at or before the planned one-hour exit plus one second. Quote age must be 0-2 seconds and prices positive/non-crossed. Exits falling outside the regular session after latency are excluded before replay.

Pre-decision quote spread, age and displayed-size imbalance are recorded separately. A fixed <=10bps spread diagnostic uses only the prior quote. It removes selected trades without substituting other signals, so it is not a full alternate-policy backtest. The selected-signal dataset cannot train an unbiased general predictor.

The quote spread is already included in ask-to-bid returns. Additional 0/2/10bps round-trip costs are assumptions, not an actual Alpaca fee schedule. Historical best quotes do not guarantee fills, sufficient displayed size, firm-quote eligibility, queue position or lack of impact. The frozen bar-close and quoted outcomes are compared on the same valid quote pairs. Missing or stale pairs are reported as censored, never filled with zero returns.

Historical SIP data access is available, but the recent-SIP entitlement probe failed. A one-second live implementation requires a suitable real-time source/entitlement. This historical research changes no subscriptions.

## Results

| Model | Symbol | Period | Selected entries | Valid pairs | Bar-close less 10bps | Ask-to-bid less 2bps | Ask-to-bid less 10bps |
|---|---|---|---:|---:|---:|---:|---:|
| pooled_catboost | AAPL | walk_forward | 3 | 3 | -0.09% | +0.11% | -0.13% |
| pooled_catboost | AAPL | historical_test | 5 | 5 | +0.09% | +0.30% | -0.10% |
| pooled_catboost | NVDA | walk_forward | 3 | 3 | +3.76% | +4.01% | +3.76% |
| pooled_catboost | NVDA | historical_test | 41 | 41 | -18.83% | -16.82% | -19.52% |
| pooled_catboost | PLTR | walk_forward | 4 | 3 | +0.55% | +0.68% | +0.44% |
| pooled_catboost | PLTR | historical_test | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_ridge | AAPL | walk_forward | 2 | 2 | -0.36% | -0.19% | -0.35% |
| pooled_ridge | AAPL | historical_test | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_ridge | ABBV | walk_forward | 5 | 5 | -2.67% | -2.74% | -3.13% |
| pooled_ridge | ABBV | historical_test | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_ridge | NVDA | walk_forward | 9 | 9 | -2.15% | -1.52% | -2.23% |
| pooled_ridge | NVDA | historical_test | 0 | 0 | +0.00% | +0.00% | +0.00% |
| pooled_ridge | PLTR | walk_forward | 11 | 10 | -5.92% | -5.68% | -6.43% |
| pooled_ridge | PLTR | historical_test | 0 | 0 | +0.00% | +0.00% | +0.00% |

Total: 83 selected entries, 81 valid entry/exit pairs, 2 unavailable/stale pairs. Returns are separate symbol policies; they must not be added as a portfolio return.

## Interpretation

Quote-based execution does not rescue the losing NVDA policy in this sample. The positive AAPL result has only five later-period trades. Neither establishes a dependable intraday candidate. A uniform 10bps cost can overstate costs for some liquid regular-session observations and understate extended-session costs; this replay is evidence to improve a cost model, not to choose a lower cost after seeing profits.

Original qualification was learned using the older all-session, fixed-cost pipeline. It was not reselected using quote outcomes. Quote-aware training/tuning requires an unbiased decision-time dataset, including non-signal rows, separately sampled preceding tuning data and new held-out or forward observations. This pilot is insufficient to train that model.

Keep the intraday candidates in research. The next modeling dataset should combine completed bars/trade counts with causal quote snapshots and an execution-aware target/cost policy. No claim is made that the current live intraday classifier was exhaustively replayed: these are the two saved pooled-return research candidates.

## Files and reproduction

- protocol.json: frozen prediction source hash, latency, quote age and diagnostic rules.
- quote_cache.json: 237 unique as-of snapshots, reusable after interrupted requests.
- entries.csv / entries.json: all selected entries, liquidity observations, failures and quote returns.
- results.json: paired comparisons and cost stress.
- verification.json: causal quote timestamps, active model and source checks.

```bash
python replay_intraday_quotes.py --resume --retry-errors
```

The replay resumes its existing output directory and retries only failed requests. Fresh runs require an unused --output-dir. No orders are submitted.

Verification: 71 focused tests passed. All 121 active model hashes remain unchanged. Detailed causality, source and accounting checks are recorded in verification.json.
