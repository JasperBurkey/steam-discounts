# Model search: which structural model fits? (pipeline/34, 35)

## Result

**Selection on demand + Steam's sale calendar** (`selection+calendar`) is the chosen model.
It is the only kind of model that passes the overidentification test, and it does so on the
full sample and on both held-out samples:

| Sample | J | df | p |
|---|---|---|---|
| All sales | 9.0 | 8 | 0.34 |
| Without Winter Sale 2025 | 8.9 | 8 | 0.36 |
| Without Autumn Sale 2026 | 8.8 | 8 | 0.36 |

Targets (15 moments, `moments_all.csv`, busier games, full ensemble settings): ATTs of
discounting on reviews in five windows (week before through weeks 5-6 after), ATTs by
recency (last discount within 42 days or longer; sale and weeks 1-2), the ATT of each depth
group *for the games that chose it*, and the ATE of each depth group (every game at that
depth).

## Why the earlier models failed: a fact in the data, not in the model

| During the sale | 1-33% | 34-60% | 61%+ |
|---|---|---|---|
| ATE: every game at this depth | 0.18 | 0.26 | 0.60 |
| ATT: games that chose this depth | 0.29 | 0.31 | 0.31 |

The steep depth gradient that the one- and two-type models could not fit (33) exists only
in the ATE, which asks what would happen if *every* game cut that deep. Among the games that
actually choose each depth, the sale spike is the same, about 0.30. Games are sorted into
depths, so no model with one kind of game can match both rows.

## Comparison (same 15 moments, all sales)

| Model | Extra parameters | J | df | p |
|---|---|---|---|---|
| selection + calendar | eta, eta0 | 9.0 | 8 | 0.34 |
| selection | eta, eta0 | 9.3 | 8 | 0.32 |
| classes (rare/middle/habitual price processes) | none | 34.7 | 10 | <0.001 |
| base (one type, 31/33) | none | 37.0 | 10 | <0.001 |
| attention (extra arrivals on discount) | alpha | 37.0 | 9 | <0.001 (alpha -> 0) |
| deal (transaction utility) | gamma | 37.0 | 9 | <0.001 (gamma -> 0) |
| calendar (sale lengths) alone | none | 37.2 | 10 | <0.001 |

Quick fits on the original ATE targets (`fit_tests_all.csv`, one start each) told the same
story: nothing that changes how buyers respond to price (attention, deal utility, noisier
choices, buyer types, class-specific valuations) gets below J = 23.

## Selection model parameters (all sales)

| Parameter | Estimate | SE |
|---|---|---|
| mu (mean log valuation, games choosing 1-33%) | -2.84 | 2.96 |
| sigma | 2.78 | 1.00 |
| delta (weekly chance of losing interest) | 0.092 | 0.110 |
| pi (share who know the sale price a week ahead) | 0.54 | 0.16 |
| phi (review lag carry-over) | 0.78 | 0.05 |
| eta (valuation shift per unit of chosen cut) | 8.4 | 5.0 |
| eta0 (valuation shift, non-discounters) | 2.5 | 5.6 |

The individual valuation parameters are weakly identified (large SEs: mu, sigma and eta
trade off against each other). What the data pin down is their joint implication: the
effect of a depth on a game depends on which depth that game chose. Forecasts and
counterfactuals therefore use confidence-set bands (draws within the 90% chi-squared
region of the criterion), not the point estimates alone.

Numerics: Newton-Kantorovich solution of the logit Bellman equation (Rust's polyalgorithm;
6x faster than value iteration when buyers rarely leave, checked against value iteration
and quantecon `DiscreteDP` in tests/test_models.py); quantecon `MarkovChain` stationary
distributions for starting states. 200 simulated paths per type in estimation
(`N_SIM=200`), 3,000 for forecasts.

Caveats: moments treated as independent in the weighting matrix (ATTs and ATEs share
treated units, so J is approximate); the holdout "without Autumn Sale 2026" reuses
`moments_all.csv`, which already excludes that sale (its weeks 3-6 are not observed yet);
holdout moments used one cross-fitting repeat.
