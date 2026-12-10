# Saved-model prediction and policy audit

No models were fitted, thresholds retuned, market data downloaded or active artifacts changed.

## Findings

The saved comparisons do not establish a model family suitable for promotion. Probability improvement is sporadic; returns after costs and later-period evidence do not consistently support it.

AAPL momentum is a research lead, not a selected winner: logistic regression has modest positive out-of-fold Brier skill in the 180-day run, but negative net return at 10 bps. Its saved holdout Brier skill is negative. Regular-session probability quality is better than extended-session quality in this example, yet the regular-session trades still lose after costs.

The evaluator can simulate entries from a fold even when no tuning threshold qualified. This materially affects some reported results. The qualified-tuning-only calculation is labelled post-hoc and is not an approved replacement policy.

## Comparison method

Every family within a history/model combination is evaluated on exactly the same timestamp intersection. Labels, label endpoints and forward returns must match. These are comparisons of full pipelines: feature selection and learned thresholds can differ by family.

The five intraday models available in both history runs have no shared out-of-fold timestamps. Their 60-day out-of-fold dates begin after the 180-day out-of-fold dates finish. Consequently there is no matched-date intraday family comparison across history lengths in these artifacts. Within-history family comparisons remain valid. Matched-date XGBoost holdout diagnostics are available separately in analysis.json and the CSVs.

Only XGBoost individual holdout predictions were serialized. Other families have aggregate holdout metrics, so their individual holdout dates and session breakdown cannot be independently re-aligned. These previously examined historical periods do not constitute fresh independent validation.

Brier skill is improvement over the saved fit-only base-rate forecast; positive is better. Joint event probabilities are scored independently of the gated entry decision. Returns are fixed-horizon, non-overlapping research simulations, not portfolio execution replay.

## 180-day intraday probabilities

| Model | XGBoost skill | Shallow XGBoost skill | Logistic skill | Constant skill |
|---|---:|---:|---:|---:|
| AAPL/intraday_mom | +1.17% | -8.60% | +2.74% | +0.00% |
| AAPL/intraday_mr | -2.85% | +0.21% | -0.50% | +0.00% |
| ABBV/intraday_mom | -2.29% | -6.95% | -7.54% | +0.00% |
| ABBV/intraday_mr | -9.23% | -16.39% | -14.08% | +0.00% |
| NVDA/intraday_mom | -3.16% | -2.06% | +1.14% | +0.00% |
| NVDA/intraday_mr | -4.91% | -3.26% | +0.70% | +0.00% |
| PLTR/intraday_mom | -0.98% | -1.46% | -4.67% | +0.00% |
| PLTR/intraday_mr | -4.26% | -3.47% | -4.50% | +0.00% |
| SPY/intraday_mr | -5.02% | -3.75% | -3.12% | +0.00% |

## 180-day intraday policy results

Costs are assumed round-trip costs per entry. Zero trades means no evidence of a tradable advantage.

| Model | Family | Trades | Before costs | After 10 bps | After 20 bps | Entries from unqualified tuning | Qualified-only trades | Qualified-only return |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AAPL/intraday_mom | xgb | 17 | +0.53% | -1.17% | -2.83% | 4 | 13 | -1.34% |
| AAPL/intraday_mom | shallow_xgb | 50 | -3.06% | -7.79% | -12.30% | 33 | 17 | -1.80% |
| AAPL/intraday_mom | logistic | 16 | +0.66% | -0.94% | -2.51% | 5 | 11 | +0.50% |
| AAPL/intraday_mom | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| AAPL/intraday_mr | xgb | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| AAPL/intraday_mr | shallow_xgb | 23 | +0.13% | -2.15% | -4.37% | 2 | 21 | -1.57% |
| AAPL/intraday_mr | logistic | 12 | -0.30% | -1.49% | -2.67% | 4 | 8 | -1.46% |
| AAPL/intraday_mr | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| ABBV/intraday_mom | xgb | 13 | +0.69% | -0.61% | -1.90% | 1 | 12 | -0.23% |
| ABBV/intraday_mom | shallow_xgb | 45 | +1.07% | -3.38% | -7.63% | 16 | 29 | -2.23% |
| ABBV/intraday_mom | logistic | 12 | -1.22% | -2.40% | -3.57% | 0 | 12 | -2.40% |
| ABBV/intraday_mom | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| ABBV/intraday_mr | xgb | 16 | +1.21% | -0.40% | -1.98% | 16 | 0 | +0.00% |
| ABBV/intraday_mr | shallow_xgb | 31 | +1.84% | -1.26% | -4.28% | 26 | 5 | +0.62% |
| ABBV/intraday_mr | logistic | 25 | +2.64% | +0.10% | -2.37% | 25 | 0 | +0.00% |
| ABBV/intraday_mr | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| NVDA/intraday_mom | xgb | 96 | -3.48% | -12.33% | -20.37% | 0 | 96 | -12.33% |
| NVDA/intraday_mom | shallow_xgb | 77 | +0.31% | -7.13% | -14.02% | 3 | 74 | -6.68% |
| NVDA/intraday_mom | logistic | 8 | -1.57% | -2.35% | -3.13% | 0 | 8 | -2.35% |
| NVDA/intraday_mom | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| NVDA/intraday_mr | xgb | 11 | -1.21% | -2.29% | -3.36% | 0 | 11 | -2.29% |
| NVDA/intraday_mr | shallow_xgb | 13 | -0.79% | -2.08% | -3.34% | 5 | 8 | -1.41% |
| NVDA/intraday_mr | logistic | 8 | +0.91% | +0.11% | -0.69% | 4 | 4 | -0.16% |
| NVDA/intraday_mr | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| PLTR/intraday_mom | xgb | 36 | +0.35% | -3.20% | -6.63% | 3 | 33 | -3.17% |
| PLTR/intraday_mom | shallow_xgb | 53 | -5.44% | -10.33% | -14.97% | 0 | 53 | -10.33% |
| PLTR/intraday_mom | logistic | 46 | -6.80% | -11.00% | -15.01% | 7 | 39 | -8.74% |
| PLTR/intraday_mom | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| PLTR/intraday_mr | xgb | 37 | +0.17% | -3.47% | -6.98% | 37 | 0 | +0.00% |
| PLTR/intraday_mr | shallow_xgb | 44 | +0.22% | -4.09% | -8.23% | 0 | 44 | -4.09% |
| PLTR/intraday_mr | logistic | 18 | +0.70% | -1.10% | -2.86% | 1 | 17 | -0.91% |
| PLTR/intraday_mr | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| SPY/intraday_mr | xgb | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |
| SPY/intraday_mr | shallow_xgb | 15 | -0.22% | -1.71% | -3.17% | 0 | 15 | -1.71% |
| SPY/intraday_mr | logistic | 2 | -0.01% | -0.21% | -0.41% | 0 | 2 | -0.21% |
| SPY/intraday_mr | constant | 0 | +0.00% | +0.00% | +0.00% | 0 | 0 | +0.00% |

## AAPL momentum session example (180 days)

Entries are simulated globally before attributing trades to their entry session. These are attribution results, not a simulation of disabling all other sessions. A position may finish in a later session.

| Family | Session | Scored rows | Brier skill | Trades | Return after 10 bps |
|---|---|---:|---:|---:|---:|
| xgb | after_hours | 59 | -3.71% | 3 | +0.62% |
| xgb | premarket | 281 | -0.16% | 3 | -0.58% |
| xgb | regular | 142 | +4.93% | 11 | -1.20% |
| logistic | after_hours | 59 | +2.34% | 4 | -0.01% |
| logistic | premarket | 281 | -0.44% | 8 | -0.01% |
| logistic | regular | 142 | +8.49% | 4 | -0.92% |

## Daily family comparisons (180-day run artifacts)

Daily inputs are identical between the paired runs. These are native daily out-of-fold results, not intraday returns.

NVDA daily logistic illustrates temporal instability: a large positive out-of-fold policy return coexists with negative Brier skill and a strongly negative saved holdout return. Positive backtest return alone does not establish a reliable forecast.

| Model | Family | Brier skill | Trades | Net return (10 bps) |
|---|---|---:|---:|---:|
| AAPL/daily | xgb | -2.17% | 115 | +4.75% |
| AAPL/daily | shallow_xgb | -7.84% | 45 | +25.90% |
| AAPL/daily | logistic | +0.96% | 119 | +6.53% |
| AAPL/daily | constant | +0.00% | 136 | +13.82% |
| ABBV/daily | xgb | -0.59% | 103 | +7.75% |
| ABBV/daily | shallow_xgb | -0.09% | 88 | -3.55% |
| ABBV/daily | logistic | -1.14% | 137 | -0.35% |
| ABBV/daily | constant | +0.00% | 68 | -6.54% |
| NVDA/daily | xgb | -4.22% | 160 | +15.25% |
| NVDA/daily | shallow_xgb | -8.87% | 101 | +24.08% |
| NVDA/daily | logistic | -8.24% | 122 | +85.89% |
| NVDA/daily | constant | +0.00% | 136 | -6.85% |
| PLTR/daily | xgb | -0.11% | 94 | -41.99% |
| PLTR/daily | shallow_xgb | -2.01% | 103 | -35.77% |
| PLTR/daily | logistic | -10.56% | 164 | +53.92% |
| PLTR/daily | constant | +0.00% | 136 | -23.42% |
| SPY/daily | xgb | -7.29% | 124 | -2.80% |
| SPY/daily | shallow_xgb | +0.28% | 109 | -0.61% |
| SPY/daily | logistic | +0.83% | 69 | -4.02% |
| SPY/daily | constant | +0.00% | 136 | -4.44% |

## Saved 180-day holdout aggregates (all families)

These are the existing aggregate results, not newly aligned family holdout predictions. Small positive returns with very few trades do not establish a reliable edge.

| Model | Family | Brier skill | Trades | Net return (10 bps) |
|---|---|---:|---:|---:|
| AAPL/daily | xgb | -6.80% | 19 | -6.66% |
| AAPL/daily | shallow_xgb | -2.62% | 139 | +0.68% |
| AAPL/daily | logistic | -3.60% | 101 | +0.37% |
| AAPL/daily | constant | +0.00% | 139 | +0.68% |
| AAPL/intraday_mom | xgb | -2.42% | 0 | +0.00% |
| AAPL/intraday_mom | shallow_xgb | -1.47% | 7 | +0.21% |
| AAPL/intraday_mom | logistic | -10.26% | 5 | -0.48% |
| AAPL/intraday_mom | constant | +0.00% | 0 | +0.00% |
| AAPL/intraday_mr | xgb | -7.05% | 8 | -1.15% |
| AAPL/intraday_mr | shallow_xgb | +0.37% | 0 | +0.00% |
| AAPL/intraday_mr | logistic | -0.64% | 3 | +0.18% |
| AAPL/intraday_mr | constant | +0.00% | 0 | +0.00% |
| ABBV/daily | xgb | -3.98% | 0 | +0.00% |
| ABBV/daily | shallow_xgb | -3.66% | 11 | +3.16% |
| ABBV/daily | logistic | -3.81% | 32 | +4.57% |
| ABBV/daily | constant | +0.00% | 0 | +0.00% |
| ABBV/intraday_mom | xgb | -0.71% | 0 | +0.00% |
| ABBV/intraday_mom | shallow_xgb | -0.11% | 0 | +0.00% |
| ABBV/intraday_mom | logistic | -0.58% | 0 | +0.00% |
| ABBV/intraday_mom | constant | +0.00% | 0 | +0.00% |
| ABBV/intraday_mr | xgb | -7.60% | 14 | -0.13% |
| ABBV/intraday_mr | shallow_xgb | -16.70% | 14 | -2.56% |
| ABBV/intraday_mr | logistic | -5.98% | 0 | +0.00% |
| ABBV/intraday_mr | constant | +0.00% | 0 | +0.00% |
| NVDA/daily | xgb | +2.29% | 77 | -35.30% |
| NVDA/daily | shallow_xgb | +1.85% | 44 | +8.21% |
| NVDA/daily | logistic | -18.94% | 106 | -42.35% |
| NVDA/daily | constant | +0.00% | 139 | -47.18% |
| NVDA/intraday_mom | xgb | -9.82% | 51 | -19.57% |
| NVDA/intraday_mom | shallow_xgb | -1.62% | 141 | -28.04% |
| NVDA/intraday_mom | logistic | -6.81% | 98 | -27.68% |
| NVDA/intraday_mom | constant | +0.00% | 0 | +0.00% |
| NVDA/intraday_mr | xgb | -1.43% | 0 | +0.00% |
| NVDA/intraday_mr | shallow_xgb | +10.15% | 0 | +0.00% |
| NVDA/intraday_mr | logistic | +14.28% | 2 | -0.98% |
| NVDA/intraday_mr | constant | +0.00% | 0 | +0.00% |
| PLTR/daily | xgb | +1.75% | 56 | +16.99% |
| PLTR/daily | shallow_xgb | +1.95% | 0 | +0.00% |
| PLTR/daily | logistic | +2.09% | 3 | +12.78% |
| PLTR/daily | constant | +0.00% | 0 | +0.00% |
| PLTR/intraday_mom | xgb | -10.27% | 11 | -1.42% |
| PLTR/intraday_mom | shallow_xgb | -2.13% | 33 | -14.61% |
| PLTR/intraday_mom | logistic | -7.24% | 83 | -14.17% |
| PLTR/intraday_mom | constant | +0.00% | 0 | +0.00% |
| PLTR/intraday_mr | xgb | -4.77% | 26 | -4.66% |
| PLTR/intraday_mr | shallow_xgb | -6.64% | 37 | -6.75% |
| PLTR/intraday_mr | logistic | -7.77% | 50 | -6.49% |
| PLTR/intraday_mr | constant | +0.00% | 0 | +0.00% |
| SPY/daily | xgb | -0.46% | 0 | +0.00% |
| SPY/daily | shallow_xgb | -0.79% | 0 | +0.00% |
| SPY/daily | logistic | -48.29% | 126 | -12.57% |
| SPY/daily | constant | +0.00% | 0 | +0.00% |
| SPY/intraday_mr | xgb | +2.86% | 6 | -1.17% |
| SPY/intraday_mr | shallow_xgb | +4.96% | 4 | -0.17% |
| SPY/intraday_mr | logistic | +0.79% | 10 | -1.78% |
| SPY/intraday_mr | constant | +0.00% | 0 | +0.00% |

## Recommended next action

Keep every promotion gate in force. First make an explicitly tested policy choice about refusing entries when no tuning threshold qualifies, then replay that change without choosing thresholds on these evaluation outcomes. Do not select a model from the best observed session or a handful of profitable trades.

If a subsequent feature or session experiment is pursued, predeclare it and evaluate on reserved dates or new forward observations. Do not treat repeated inspection of this history as fresh validation.

## Files and verification

- family_comparison.csv: within-history and available common-date comparisons, cost sensitivity and qualified-only counterfactuals.
- session_diagnostics.csv: probability quality and global-entry session attribution.
- holdout_family_aggregates.csv: saved aggregate holdout results for all four families.
- analysis.json: complete metrics, source artifact hashes, date ranges and limitations.

The constant baseline can vary across folds as training base rates change; its pooled AUC need not equal 0.5. Profit factor is undefined when there are no losses, including no-trade cases.

Verification: 34 focused tests passed. Recomputed Brier scores, trade counts and 10-bps net returns reproduce all 125 original native evaluations to numerical precision. All 121 active model hashes remain unchanged. See verification.json.
