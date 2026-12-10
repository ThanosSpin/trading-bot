# Daily training-mix ablation

Exploratory historical results; frozen shadow and live models unchanged. See protocol.json for predeclared groups, weights and limitations.

| Candidate | Period | Net 10bps | Drawdown | Net 20bps | Entries |
|---|---|---:|---:|---:|---:|
| broad | development | 31.26% | -10.58% | 20.49% | 171 |
| broad | historical_test | 13.80% | -26.62% | 6.75% | 128 |
| broad_target_weight_2 | development | 36.57% | -9.00% | 28.15% | 127 |
| broad_target_weight_2 | historical_test | 5.91% | -27.33% | 0.05% | 114 |
| broad_target_weight_5 | development | 22.31% | -10.26% | 13.92% | 142 |
| broad_target_weight_5 | historical_test | -3.34% | -20.88% | -7.45% | 87 |
| five | development | 41.40% | -4.73% | 30.77% | 156 |
| five | historical_test | 49.03% | -11.80% | 43.53% | 75 |
| sector | development | 49.58% | -17.83% | 27.39% | 321 |
| sector | historical_test | 35.23% | -14.68% | 28.77% | 98 |

## Individual chronological folds

| Candidate | Fold | Net 10bps | Drawdown | Net 20bps | Entries |
|---|---|---:|---:|---:|---:|
| broad | fold_1 | 3.82% | -3.98% | 2.53% | 25 |
| broad | fold_2 | -1.24% | -4.46% | -1.73% | 10 |
| broad | fold_3 | 9.01% | -8.12% | 3.74% | 99 |
| broad | fold_4 | 17.44% | -6.51% | 15.28% | 37 |
| broad | historical_test | 13.80% | -26.62% | 6.75% | 128 |
| broad_target_weight_2 | fold_1 | 0.00% | 0.00% | 0.00% | 0 |
| broad_target_weight_2 | fold_2 | 4.35% | -0.61% | 3.88% | 9 |
| broad_target_weight_2 | fold_3 | 13.13% | -9.00% | 8.15% | 90 |
| broad_target_weight_2 | fold_4 | 15.68% | -3.80% | 14.07% | 28 |
| broad_target_weight_2 | historical_test | 5.91% | -27.33% | 0.05% | 114 |
| broad_target_weight_5 | fold_1 | 0.00% | 0.00% | 0.00% | 0 |
| broad_target_weight_5 | fold_2 | -1.46% | -4.07% | -1.95% | 10 |
| broad_target_weight_5 | fold_3 | 6.59% | -8.83% | 1.95% | 89 |
| broad_target_weight_5 | fold_4 | 16.44% | -3.58% | 13.96% | 43 |
| broad_target_weight_5 | historical_test | -3.34% | -20.88% | -7.45% | 87 |
| five | fold_1 | 22.94% | -4.05% | 20.43% | 41 |
| five | fold_2 | 10.58% | -4.07% | 8.06% | 46 |
| five | fold_3 | 6.13% | -4.73% | 3.51% | 50 |
| five | fold_4 | -1.99% | -3.42% | -2.92% | 19 |
| five | historical_test | 49.03% | -11.80% | 43.53% | 75 |
| sector | fold_1 | 17.43% | -14.77% | 9.66% | 137 |
| sector | fold_2 | 5.16% | -4.64% | 3.49% | 32 |
| sector | fold_3 | 17.31% | -7.74% | 10.42% | 121 |
| sector | fold_4 | 3.25% | -1.95% | 1.66% | 31 |
| sector | historical_test | 35.23% | -14.68% | 28.77% | 98 |

Both original CatBoost controls reproduce prior predictions and qualification exactly within numerical tolerance. These are previously examined retrospective periods, not a reserved test. Correlated stocks are not independent samples. Sector groupings are fixed current classifications; SPY uses the broad pool. No candidate is promoted.

## Interpretation

Target weighting does not improve the later historical period: 2x is nearly flat at 20bps and 5x loses money. Sector training has positive net returns in every chronological window at both cost assumptions, but its aggregate development drawdown and later-period drawdown are worse than the five-symbol control. It is an exploratory alternative, not a demonstrated replacement. Preserve both existing prospective candidates unchanged; this comparison provides no basis for live promotion. Eight focused tests passed; all 40 input snapshot hashes were verified, and existing live and frozen checkpoint hashes were unchanged.
