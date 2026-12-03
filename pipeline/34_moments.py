"""Step 34: all data moments of the structural models, for any subset of sales.

Used to (a) re-estimate the model without a held-out sale and (b) measure what the model
must predict for that sale. Moments (busier games, >= BUSY_MIN reviews/day before the sale):
  windows    doubly robust ATEs of discounting on log reviews: week before, sale, weeks
             1-2, 3-4, 5-6 after (vs the game's baseline)
  depth      ATE of each depth group vs not discounting on reviews during the sale (multiarm)
  recency    sale and weeks 1-2 ATEs, by days since the last discount (<= 42 vs longer)
  untargeted revenue proxy ATT during and net
  ATT versions of every moment (effects for the game-events that discounted, or that chose
  each depth), stored with targeted = False; 35 can target them instead (--att)
Same estimators as 07/09/33a, so on all sales this reproduces 15_buy_or_wait.TARGETS (up
to cross-fitting noise).

  python 34_moments.py all                   all sales
  python 34_moments.py without "Winter Sale 2025"
  python 34_moments.py only "Winter Sale 2025"
Output: results/estimation/models/moments_<mode>_<sale>.csv
"""

import sys
import time

import config
import dml_core as M
import numpy as np
import pandas as pd

OUT = config.ROOT.parent / "results" / "estimation" / "models"
WINDOWS = {
    "y_pre_week": "week before the sale",
    "y_during": "during the sale",
    "y_after": "weeks 1-2 after",
    "y_wk3_4": "weeks 3-4 after",
    "y_wk5_6": "weeks 5-6 after",
}
REC = {"recent (1-42 days)": (0, 42), "longer (43+ days or never)": (42, np.inf)}
REC_Y = {"y_during": "during the sale", "y_after": "weeks 1-2 after"}


def busy_sample(sales=None, exclude=None):
    ev = pd.read_parquet(config.EVENTS_PARQUET)
    b = ev[ev["analysis_sample"] & (ev["base_rate"] >= config.BUSY_MIN)]
    if sales is not None:
        b = b[b["sale"].isin(sales)]
    if exclude is not None:
        b = b[~b["sale"].isin(exclude)]
    # windows not yet observed for this subset (e.g. the latest sale) are left out
    avail = [w for w in WINDOWS if b[w].notna().any()]
    rev = [r for r in ["r_during", "r_net"] if b[r].notna().any()]
    return b.dropna(subset=avail + rev + ["pre_trend", "depth_bin"]).reset_index(
        drop=True
    )


def compute(b, log=print):
    rows = []
    t0 = time.time()
    wins = {y: lab for y, lab in WINDOWS.items() if b[y].notna().all()}
    revs = [r for r in ["r_during", "r_net"] if b[r].notna().all()]
    res = M.aipw(b, list(wins) + revs)[0]
    for y, lab in wins.items():
        rows.append((lab, *res[y]["ATE"], True))
    for y, lab in wins.items():
        rows.append((f"{lab} (ATT)", *res[y]["ATT"], False))
    log(f"  windows done [{time.time() - t0:.0f}s]")
    r = M.multiarm(
        b, "y_during", "depth_bin", config.DEPTH_ARMS, "none", return_att=True
    )
    eff, att = r[0], r[4]
    for a in config.DEPTH_ARMS[1:]:
        rows.append((f"during, {a}", *eff[a], True))
    for a in config.DEPTH_ARMS[1:]:
        rows.append((f"during, {a} (ATT: games that chose it)", *att[a], False))
    log(f"  depth done [{time.time() - t0:.0f}s]")
    days = b["days_since_discount"].fillna(np.inf)
    for g, (lo, hi) in REC.items():
        d = b[(days > lo) & (days <= hi)].reset_index(drop=True)
        r = M.aipw(d, list(REC_Y))[0]
        for y, lab in REC_Y.items():
            rows.append((f"{lab}, last discount {g}", *r[y]["ATE"], True))
            rows.append((f"{lab}, last discount {g} (ATT)", *r[y]["ATT"], False))
    log(f"  recency done [{time.time() - t0:.0f}s]")
    for r, lab in [("r_during", "during"), ("r_net", "net")]:
        if r in revs:
            rows.append((f"revenue proxy, {lab} (ATT)", *res[r]["ATT"], False))
    return pd.DataFrame(rows, columns=["moment", "data", "se", "targeted"]).assign(
        n=len(b), games=b["app_id"].nunique(), discounted=b["discounted"].mean()
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    sale = sys.argv[2] if len(sys.argv) > 2 else None
    b = {
        "all": lambda: busy_sample(),
        "without": lambda: busy_sample(exclude=[sale]),
        "only": lambda: busy_sample(sales=[sale]),
    }[mode]()
    print(f"{mode} {sale or ''}: {len(b):,} game-events", flush=True)
    out = compute(b, log=lambda s: print(s, flush=True))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = mode if sale is None else f"{mode}_{sale.replace(' ', '_')}"
    out.to_csv(OUT / f"moments_{tag}.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
