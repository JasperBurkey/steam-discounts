"""Step 33a: data moments by time since the last discount, for the two-type model (33).

The buy-or-wait model says a discount sells more when the pool of waiting buyers has had
time to refill. These moments measure that directly: doubly robust ATEs for busier games
(the sample of the model's other targets, 15_buy_or_wait.TARGETS), within two groups of
days since the game's last discount ended:
  recent    1-42 days     (discounted in the last six weeks; 64% of busier game-events)
  longer    43+ days or never discounted before (36%)
(Three groups were tried; the model's estimated price process produces too few paths with
long gaps, under 3% beyond 13 weeks against 11% in the data, so a third group could not be
matched.)
Outcomes: reviews during the sale, and in weeks 1-2 after (log, vs the game's baseline).

  python 33a_recency_moments.py      (full settings for the targets)
Output: results/estimation/recency_moments.csv
"""

import config
import dml_core as M
import numpy as np
import pandas as pd

OUT = config.ROOT.parent / "results" / "estimation"
GROUPS = {
    "recent (1-42 days)": (0, 42),
    "longer (43+ days or never)": (42, np.inf),
}
OUTCOMES = {"y_during": "during the sale", "y_after": "weeks 1-2 after"}


def main():
    ev = pd.read_parquet(config.EVENTS_PARQUET)
    busy = ev[ev["analysis_sample"] & (ev["base_rate"] >= config.BUSY_MIN)].dropna(
        subset=["y_during", "y_after", "pre_trend"]
    )
    days = busy["days_since_discount"].fillna(np.inf)
    rows = []
    for g, (lo, hi) in GROUPS.items():
        d = busy[(days > lo) & (days <= hi)].reset_index(drop=True)
        res = M.aipw(d, list(OUTCOMES))[0]
        for y, lab in OUTCOMES.items():
            est, se = res[y]["ATE"]
            rows.append(
                {
                    "group": g,
                    "outcome": lab,
                    "ATE": est,
                    "se": se,
                    "n": len(d),
                    "discounted": d["discounted"].mean(),
                }
            )
        print(f"  {g} done ({len(d):,} game-events)", flush=True)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "recency_moments.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
