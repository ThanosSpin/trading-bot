# Qualified-threshold shadow replay

The candidate rule refuses entry if the preceding tuning window did not produce an eligible threshold. Scores and thresholds are frozen. Missing or malformed qualification metadata also refuses entry. Qualification does not depend on evaluation outcomes.

This is an opt-in research rule. It has not been enabled in live inference or monthly retraining defaults. No models were fitted and no market data was downloaded.

The replay compares identical prediction rows. It re-simulates position occupancy after removing unqualified entry signals, so an earlier blocked trade can free capacity for a later qualified trade. Session results attribute globally simulated entries to their entry session. They are not independent session-only strategies.

## 180-day intraday out-of-fold comparison

All returns assume 10 basis points per round-trip entry. Models with zero trades do not demonstrate a profitable edge. Each row is a separate research policy; returns must not be added as a portfolio return.

| Model | Family | Original trades | Qualified trades | Original return | Qualified return | Qualified return at 20 bps |
|---|---|---:|---:|---:|---:|---:|
| AAPL/intraday_mom | xgb | 17 | 13 | -1.17% | -1.34% | -2.61% |
| AAPL/intraday_mom | shallow_xgb | 50 | 17 | -7.79% | -1.80% | -3.46% |
| AAPL/intraday_mom | logistic | 16 | 11 | -0.94% | +0.50% | -0.60% |
| AAPL/intraday_mom | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |
| AAPL/intraday_mr | xgb | 0 | 0 | +0.00% | +0.00% | +0.00% |
| AAPL/intraday_mr | shallow_xgb | 23 | 21 | -2.15% | -1.57% | -3.61% |
| AAPL/intraday_mr | logistic | 12 | 8 | -1.49% | -1.46% | -2.25% |
| AAPL/intraday_mr | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |
| ABBV/intraday_mom | xgb | 13 | 12 | -0.61% | -0.23% | -1.42% |
| ABBV/intraday_mom | shallow_xgb | 45 | 29 | -3.38% | -2.23% | -5.02% |
| ABBV/intraday_mom | logistic | 12 | 12 | -2.40% | -2.40% | -3.57% |
| ABBV/intraday_mom | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |
| ABBV/intraday_mr | xgb | 16 | 0 | -0.40% | +0.00% | +0.00% |
| ABBV/intraday_mr | shallow_xgb | 31 | 5 | -1.26% | +0.62% | +0.12% |
| ABBV/intraday_mr | logistic | 25 | 0 | +0.10% | +0.00% | +0.00% |
| ABBV/intraday_mr | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |
| NVDA/intraday_mom | xgb | 96 | 96 | -12.33% | -12.33% | -20.37% |
| NVDA/intraday_mom | shallow_xgb | 77 | 74 | -7.13% | -6.68% | -13.34% |
| NVDA/intraday_mom | logistic | 8 | 8 | -2.35% | -2.35% | -3.13% |
| NVDA/intraday_mom | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |
| NVDA/intraday_mr | xgb | 11 | 11 | -2.29% | -2.29% | -3.36% |
| NVDA/intraday_mr | shallow_xgb | 13 | 8 | -2.08% | -1.41% | -2.20% |
| NVDA/intraday_mr | logistic | 8 | 4 | +0.11% | -0.16% | -0.56% |
| NVDA/intraday_mr | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |
| PLTR/intraday_mom | xgb | 36 | 33 | -3.20% | -3.17% | -6.32% |
| PLTR/intraday_mom | shallow_xgb | 53 | 53 | -10.33% | -10.33% | -14.97% |
| PLTR/intraday_mom | logistic | 46 | 39 | -11.00% | -8.74% | -12.24% |
| PLTR/intraday_mom | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |
| PLTR/intraday_mr | xgb | 37 | 0 | -3.47% | +0.00% | +0.00% |
| PLTR/intraday_mr | shallow_xgb | 44 | 44 | -4.09% | -4.09% | -8.23% |
| PLTR/intraday_mr | logistic | 18 | 17 | -1.10% | -0.91% | -2.58% |
| PLTR/intraday_mr | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |
| SPY/intraday_mr | xgb | 0 | 0 | +0.00% | +0.00% | +0.00% |
| SPY/intraday_mr | shallow_xgb | 15 | 15 | -1.71% | -1.71% | -3.17% |
| SPY/intraday_mr | logistic | 2 | 2 | -0.21% | -0.21% | -0.41% |
| SPY/intraday_mr | constant | 0 | 0 | +0.00% | +0.00% | +0.00% |

## XGBoost saved holdout comparison (180 days)

Only XGBoost final holdout predictions and threshold qualification metadata were retained. No guarded holdout claims are made for other families.

| Model | Original trades | Qualified trades | Original return | Qualified return |
|---|---:|---:|---:|---:|
| AAPL/daily | 19 | 19 | -6.66% | -6.66% |
| AAPL/intraday_mom | 0 | 0 | +0.00% | +0.00% |
| AAPL/intraday_mr | 8 | 8 | -1.15% | -1.15% |
| ABBV/daily | 0 | 0 | +0.00% | +0.00% |
| ABBV/intraday_mom | 0 | 0 | +0.00% | +0.00% |
| ABBV/intraday_mr | 14 | 14 | -0.13% | -0.13% |
| NVDA/daily | 77 | 77 | -35.30% | -35.30% |
| NVDA/intraday_mom | 51 | 51 | -19.57% | -19.57% |
| NVDA/intraday_mr | 0 | 0 | +0.00% | +0.00% |
| PLTR/daily | 56 | 56 | +16.99% | +16.99% |
| PLTR/intraday_mom | 11 | 0 | -1.42% | +0.00% |
| PLTR/intraday_mr | 26 | 0 | -4.66% | +0.00% |
| SPY/daily | 0 | 0 | +0.00% | +0.00% |
| SPY/intraday_mr | 6 | 0 | -1.17% | +0.00% |

## Interpretation

The guard enforces the meaning of threshold qualification; it is not guaranteed to improve returns. Removing an unqualified historical trade may remove a winner or a loser. Forecast quality is unchanged. An absence of trades is an abstention result, not evidence that the underlying forecasts improved.

The 180-day AAPL momentum logistic policy has a small positive out-of-fold guarded return on few trades, but its saved final holdout probabilities were worse than baseline and its guarded holdout cannot be reconstructed. This does not justify selecting or promoting that family.

Previously inspected historical data remains research data. The 60-day and 180-day intraday out-of-fold dates do not overlap; this replay compares original and guarded policies within each history. Available matched-date XGBoost holdout diagnostics are separately identified by scope in the CSV.

Next: keep promotion gates intact. Before any operational adoption, persist this explicit abstention decision with the artifact and verify the full paper execution path on new forward observations. No live change or promotion is justified by this replay.

## Verification and files

All 121 active artifact hashes remained unchanged. No guarded entry originated from unqualified tuning. Unit tests cover missing/malformed eligibility, preserved probabilities and qualified entries, walk-forward aggregation, and occupancy across session boundaries.

- qualification_comparison.csv: all histories, families and available holdout comparisons; 0/10/20-bps results.
- qualification_sessions.csv: original versus guarded trades and returns by entry session.
- qualification_results.json: frozen rule and replay results.
- analysis.json: complete probability metrics, source hashes and 0/5/10/20-bps policy results.
- family_audit.md: accompanying model-family audit.

Final verification: 47 focused tests passed, including classifier and return-regressor evaluations. All 121 active model hashes match the pre-experiment snapshot.

Reproduce into an unused directory:

```bash
python evaluate_threshold_qualification.py --output-dir research/qualified_threshold_replay_NEW
```
