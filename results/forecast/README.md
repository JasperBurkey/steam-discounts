# Forecasting a sale with the structural model (pipeline/36, 37)

The model (`selection+calendar`, see results/estimation/models) is used to forecast a sale
before it happens. The same code was run on two past sales, with the model re-estimated
without them, before being locked for the Winter Sale 2026.

## Locked forecast: Winter Sale 2026 (Dec 17, 2026 to Jan 4, 2027)

Locked in `Winter_Sale_2026/` before the sale (`lock.json` has the time, the parameters and
a hash of the per-game models; the git commit is the timestamp). Busier games:

| Forecast | Value | 90% band (parameters) |
|---|---|---|
| Share discounting | 0.87 | |
| Depth mix of discounters: 1-33% / 34-60% / 61%+ | 0.19 / 0.34 / 0.47 | |
| Effect on reviews, week before | -0.06 | [-0.11, -0.03] |
| Effect on reviews, during the sale | +0.31 | [+0.24, +0.41] |
| Effect on reviews, weeks 1-2 after | +0.19 | [+0.11, +0.26] |
| Effect on reviews, weeks 3-4 after | +0.07 | [+0.01, +0.12] |
| Sale effect for games choosing 1-33% / 34-60% / 61%+ | +0.22 / +0.33 / +0.33 | |

Effects are log changes vs the game's baseline (ATT). Bands cover parameter uncertainty
only. A single sale's measured effect also has sampling error: a sale has only 60-120
busier games that don't discount, so its own ATT has a standard error of about 0.15 (37).
Across the 15 past sales, the effects vary no more than that sampling error explains
(between-sale SD estimated at 0), so the honest range for what Winter 2026 will *show* is
roughly +0.31 +/- 0.3. The aggregate test can catch only a gross error; the per-game test
below has far more power.

Files: `ex_ante_forecast.csv` (above), `effect_table.csv` (effect by depth chosen, recency,
depth and window, with bands), `publisher_forecast.csv` (each game's chance of discounting
and of each depth), `depth_counterfactuals.csv` (each type of game at every depth),
`game_models.pkl` (per-game outcome models trained on sales before the target).

## Dry runs on past sales

### Publishers' choices (habits, no structural model)
| Held-out sale | Brier score | Brier of a constant | Depth group correct |
|---|---|---|---|
| Winter Sale 2025 | 0.062 | 0.134 | 82% |
| Autumn Sale 2026 | 0.079 | 0.149 | 83% |

### Per game: RMSE of predicted log reviews vs baseline (discounted games)
| Predictor | W25 during | W25 weeks 1-2 | A26 during | A26 weeks 1-2 |
|---|---|---|---|---|
| Machine learning (boosting, depth as a feature) | **0.437** | **0.444** | 0.717 | **0.370** |
| ML baseline + structural effect | 0.465 | 0.458 | 0.733 | 0.377 |
| ML baseline + past doubly robust effect | 0.488 | 0.470 | 0.767 | 0.397 |

With the same baseline, the structural model's effects beat the reduced-form average
effects in both sales and every window after the sale starts: the model's effect by depth
chosen and recency carries real information. Pure machine learning predicts individual
games best; a structural model is not the tool for that, and the paper should say so.
(Autumn 2026 had an unusually low level of reviews in the sale for all games, which every
predictor missed; "no effect" happens to score best there.)

### Aggregate (single-sale doubly robust effects)
Both held-out sales came out above the model and the past average (W25 during: 0.44-0.48
vs 0.29 predicted; A26: 0.52-0.56 vs 0.26), but within about 1.2-1.8 of the single-sale
standard errors from 37. The full-ensemble single-sale SEs in `score_aggregate.csv` are
smaller (0.07-0.10) and probably too optimistic with so few non-discounting games.

## Scoring Winter 2026 (after the sale)

1. On the PC, after weeks 1-2 after the sale have passed (about Jan 19, 2027; weeks 5-6
   about Feb 16), rebuild the events (04b) with the new review data so `events.parquet`
   has Winter Sale 2026, and update `sale_calendar.csv` if needed.
2. `python 36_forecast.py score --target "Winter Sale 2026"` (aggregate moments of the sale
   itself are computed on first run; windows not yet observed are skipped).
3. `LEARNER=boost CF_REPEATS=1 python 37_sale_variation.py` for the sale's ATT with the
   more conservative standard errors.
Do not re-run `lock` for Winter 2026: it would overwrite the preregistered forecast.
