# Two buyer types (pipeline/33_two_types.py)

Question: does letting buyers differ (fans vs sale hunters) make the buy-or-wait model fit,
once it also has to match pent-up demand by time since the last discount (33a)?

## Fit tests (12 moments, same for both models)

| Model | Parameters | J | df | p |
|---|---|---|---|---|
| One type | 5 | 28.7 | 7 | <0.001 |
| Two types | 8 | 19.9 | 4 | 0.001 |
| Difference | 3 | 8.7 | 3 | 0.033 |

**Still rejected.** The second type improves fit (significant at 5%) but not enough.

## What the second type does

The valuation gap collapses to zero (mu_H = mu_L = 0.37): the two types differ only in
how quickly they lose interest. 85% of arrivals are "impatient" (delta 0.25); 15% almost
never leave (delta 0.005). Most parameters are not separately identified (large SEs).

## Where the misfit is

- Recency moments fit well in **both** models (|t| < 1.4): the model gets pent-up demand
  right. Data: recent-discount games +0.26 during, longer gap +0.43.
- The misfit is the **depth gradient**. Deep cuts (61%+) spike +0.61 in the data, the model
  gives ~0.53 (t = -2.4); the overall spike is overstated (t = 2.3). Shallow cuts improved
  with two types (t from -3.1 to -0.9).
- Untargeted revenue moment during the sale is still too negative (t = -2.8); net revenue fits.

Reading: the response to deep discounts is steeper than a price-only demand model produces,
which points to something that scales with depth beyond price (e.g. placement or attention
for big cuts), not to buyer heterogeneity in valuations.

Recency data moments: ../recency_moments.csv
