"""Step 37: how much do discount effects vary from one sale to the next?

A forecast of one sale's effect has two sources of error: uncertainty about the model's
parameters, and sale-specific shocks (Steam traffic, holidays, which games join) that no
model with fixed parameters can foresee. This measures the second: the doubly robust ATT
of discounting on reviews in each sale separately (busier games), and the between-sale
standard deviation from a random-effects decomposition (DerSimonian-Laird):
    tau^2 = max(0, (Q - (k - 1)) / (sum w - sum w^2 / sum w)),  w = 1 / se^2.

  LEARNER=boost CF_REPEATS=1 python 37_sale_variation.py
Output: results/forecast/sale_variation.csv, sale_variation_summary.csv
"""

import config
import dml_core as M
import numpy as np
import pandas as pd

OUT = config.ROOT.parent / "results" / "forecast"
YS = {"y_during": "during the sale", "y_after": "weeks 1-2 after"}


def dl(est, se):
    w = 1 / se**2
    mu = (w * est).sum() / w.sum()
    Q = (w * (est - mu) ** 2).sum()
    k = len(est)
    t2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    ws = 1 / (se**2 + t2)
    return mu, np.sqrt(t2), (ws * est).sum() / ws.sum()


def main():
    ev = pd.read_parquet(config.EVENTS_PARQUET)
    b = ev[ev["analysis_sample"] & (ev["base_rate"] >= config.BUSY_MIN)]
    rows = []
    for s, d in b.groupby("sale"):
        d = d.dropna(subset=list(YS) + ["pre_trend"]).reset_index(drop=True)
        r = M.aipw(d, list(YS))[0]
        for y, lab in YS.items():
            rows.append(
                {
                    "sale": s,
                    "season": d["season"].iloc[0],
                    "outcome": lab,
                    "ATT": r[y]["ATT"][0],
                    "se": r[y]["ATT"][1],
                    "n": len(d),
                    "not discounted": int((~d["discounted"].astype(bool)).sum()),
                }
            )
        print(f"  {s} done", flush=True)
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "sale_variation.csv", index=False)
    summ = []
    for lab, g in res.groupby("outcome"):
        for name, gg in [
            ("all sales", g),
            ("winter sales", g[g["season"] == "winter"]),
        ]:
            mu_fe, sd, mu_re = dl(gg["ATT"].to_numpy(), gg["se"].to_numpy())
            summ.append(
                {
                    "outcome": lab,
                    "sales": name,
                    "k": len(gg),
                    "pooled (fixed effect)": mu_fe,
                    "pooled (random effects)": mu_re,
                    "between-sale SD": sd,
                    "mean within-sale se": gg["se"].mean(),
                }
            )
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "sale_variation_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
