"""Step 36: forecasting a sale with the structural model, and scoring the forecast.

Two parts, both written BEFORE the target sale's outcomes are seen (`lock`), scored after
(`score`). The same code runs the dry run on a past sale (Winter Sale 2025, model estimated
without it) and the real forecast (Winter Sale 2026).

A. Publisher choices (no structural model; habits, results/rejoin): for every game in the
   last sale before the target, the chance it discounts and its most likely depth group,
   from the history's transition rates between consecutive sales (depth group in the last
   sale -> depth group in the next). Score: accuracy, Brier score.

B. Demand response (structural model, busier games). Locked: the model's effect of each
   depth group, by window (week before, sale, weeks 1-2, 3-4, 5-6 after), by recency
   group, and by discount class when the model has classes. Scored two ways:
   1. aggregate: the doubly robust moments of the target sale alone (34_moments.py) vs
      the model's predictions at the target sale's realized depth/recency/class mix;
      benchmark: the reduced-form "same as the past average" (history moments).
   2. per game: predicted log reviews vs baseline, y = m0(X) + tau, where m0 is a
      gradient-boosting model of the no-discount outcome trained on the history, and
      tau is the structural effect for the game's realized depth, recency and class.
      Benchmarks: m0 + the reduced-form depth effect; and a pure machine-learning model
      (gradient boosting on the history with depth as a feature).

  python 36_forecast.py lock  --target "Winter Sale 2025" --model classes+attention --tag without_Winter_Sale_2025
  python 36_forecast.py score --target "Winter Sale 2025"
Outputs: results/forecast/<target>/
"""

import argparse
import hashlib
import importlib
import json
import pickle
import time

import config
import dml_core as Mc
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

M = importlib.import_module("35_models")
MO = importlib.import_module("34_moments")
B = M.B
ROOT = config.ROOT.parent / "results" / "forecast"
WIN_Y = {
    "y_pre_week": "week before the sale",
    "y_during": "during the sale",
    "y_after": "weeks 1-2 after",
    "y_wk3_4": "weeks 3-4 after",
    "y_wk5_6": "weeks 5-6 after",
}
REC_EDGES = (42,)  # days: recent (<= 42) vs longer
N_TABLE = 3000  # simulated paths per class for the effect table


def out_dir(target):
    d = ROOT / target.replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    return d


def sale_start(name):
    cal = pd.read_csv(config.ROOT / "sale_calendar.csv").set_index("sale")
    return pd.Timestamp(cal.loc[name, "start"])


def events():
    ev = pd.read_parquet(config.EVENTS_PARQUET)
    cal = pd.read_csv(config.ROOT / "sale_calendar.csv")
    ev = ev.merge(cal[["sale", "start"]], on="sale", how="left")
    ev["start"] = pd.to_datetime(ev["start"])
    return ev


# ------------------------------------------------------------------ A. publishers
def publisher_forecast(ev, target):
    """Transition rates between consecutive sales' depth groups (all analysis-sample
    games), applied to each game's depth group in the last sale before the target."""
    t0 = sale_start(target)
    h = ev[ev["analysis_sample"] & (ev["start"] < t0)].sort_values(["app_id", "start"])
    h = h.assign(nxt=h.groupby("app_id")["depth_bin"].shift(-1)).dropna(
        subset=["nxt", "depth_bin"]
    )
    arms = config.DEPTH_ARMS
    tr = (
        pd.crosstab(h["depth_bin"], h["nxt"], normalize="index")
        .reindex(index=arms, columns=arms)
        .fillna(0)
    )
    last_sale = ev[ev["start"] < t0].sort_values("start")["sale"].iloc[-1]
    last = ev[ev["analysis_sample"] & (ev["sale"] == last_sale)][
        ["app_id", "depth_bin", "cut"]
    ]
    rows = []
    for r in last.itertuples():
        p = tr.loc[r.depth_bin].to_numpy()
        rows.append(
            {
                "app_id": r.app_id,
                "last_depth": r.depth_bin,
                "last_cut": r.cut,
                "p_discount": 1 - p[0],
                **{f"p_{a}": p[i] for i, a in enumerate(arms)},
                "predicted_depth": arms[int(np.argmax(p))],
            }
        )
    return pd.DataFrame(rows), tr, last_sale


# ------------------------------------------------------------------ B. effect table
def effect_table(model, z, env, season, n=None):
    """tau(group, recency group, depth, window) from the structural model. group: the
    discount class (classes models), the depth the publisher chose (selection model:
    'type:<depth>'), or 'all'. Sale length from the target's season (calendar models)."""
    feats = M.MODELS[model]
    th = M.unpack(np.array(z), feats)
    L = M.SEASON_WEEKS[season] if "calendar" in feats else 1
    if "classes" in feats:
        procs = [
            (CLS_NAME[c], env.P_cls[c], dict(th, mu=th["mu"] + th.get(f"dmu{c}", 0.0)))
            for c in range(3)
        ]
    elif "selection" in feats:
        procs = []
        for t in range(B.D):
            mu_t = th["mu"] + (
                th["eta"] * (env.cut[t] - env.cut[1]) if t else th["eta0"]
            )
            procs.append((f"type:{config.DEPTH_ARMS[t]}", env.P_all, dict(th, mu=mu_t)))
    else:
        procs = [("all", env.P_all, th)]
    rows = []
    for key, P, th_g in procs:
        draws = M.make_draws(n or N_TABLE, config.SEED + 100, P)
        by_L, T0, rec = M.simulate_class(th_g, P, env, draws, (L,))
        arms = by_L[L]
        for g, (lo, hi) in {**M.REC_GROUPS, "all": (0, np.inf)}.items():
            mask = (rec > lo) & (rec <= hi)
            ef = M.window_effects(arms, T0, mask, L)
            for k in range(1, B.D):
                for w in list(B.WINDOWS)[:5]:
                    rows.append(
                        {
                            "group": key,
                            "recency": g,
                            "depth": B.GROUPS[k],
                            "window": w,
                            "tau": ef[k][w],
                            "share_of_paths": float(mask.mean()),
                            "sale_weeks": L,
                        }
                    )
    return pd.DataFrame(rows)


N_BAND = int(__import__("os").environ.get("N_BAND", 150))


def add_bands(tab, model, est, env, season, tag):
    """90% bands for every effect: the range over parameter draws inside the confidence
    set (draws from the normal approximation whose criterion is within the chi-squared
    90% critical value, k degrees of freedom, of the minimum), as in 31."""
    from scipy.stats import chi2

    feats = M.MODELS[model]
    base_tag = tag.removesuffix("_sel").removesuffix("_att")
    att = "sel" if tag.endswith("_sel") else tag.endswith("_att")
    targets, _ = M.load_targets(base_tag, att)
    prob = M.Problem(feats, env, targets, n_sim=200)
    z = np.array(est["z"])
    _, Vz = M.param_se(prob, z)
    rng = np.random.default_rng(config.SEED + 11)
    crit = chi2.ppf(0.90, len(z))
    Jmin = prob.crit(z)
    keep = []
    for zz in rng.multivariate_normal(z, Vz, N_BAND):
        if prob.crit(zz) <= Jmin + crit:
            keep.append(zz)
    print(f"  bands: {len(keep)} of {N_BAND} draws in the confidence set", flush=True)
    sims = [
        effect_table(model, zz, env, season, n=600)["tau"].to_numpy() for zz in keep
    ]
    if sims:
        arr = np.vstack(sims + [tab["tau"].to_numpy()])
        tab["low"], tab["high"] = arr.min(0), arr.max(0)
    tab.attrs["n_band"] = len(keep)
    return tab


def depth_counterfactuals(model, z, env, season):
    """Selection model: for games that chose each depth (types), the model's effect of
    every depth on reviews during the sale, net reviews (week before to weeks 3-4 after)
    and the net revenue proxy. Off-diagonal cells are the counterfactuals: what a game
    that chose 34-60% would have gained at 61%+."""
    feats = M.MODELS[model]
    if "selection" not in feats:
        return None
    th = M.unpack(np.array(z), feats)
    L = M.SEASON_WEEKS[season] if "calendar" in feats else 1
    rows = []
    draws = M.make_draws(N_TABLE, config.SEED + 100, env.P_all)
    for t in range(B.D):
        mu_t = th["mu"] + (th["eta"] * (env.cut[t] - env.cut[1]) if t else th["eta0"])
        by_L, T0, _ = M.simulate_class(dict(th, mu=mu_t), env.P_all, env, draws, (L,))
        ef = M.window_effects(by_L[L], T0, None, L)
        for k in range(1, B.D):
            rows.append(
                {
                    "games that chose": config.DEPTH_ARMS[t],
                    "depth": B.GROUPS[k],
                    "reviews during": ef[k]["during the sale"],
                    "reviews net": ef[k]["net"],
                    "revenue proxy net": ef[k]["proxy net"],
                }
            )
    return pd.DataFrame(rows)


CLS_NAME = {0: "rare", 1: "middle", 2: "habitual"}


def game_classes(env):
    """app_id -> discount class, as in 35 (terciles of the share of weeks discounted)."""
    return env.busy.drop_duplicates("app_id").set_index("app_id")["cls"].map(CLS_NAME)


# ------------------------------------------------------------------ per-game models
def X(df, cols=None):
    x = pd.DataFrame(index=df.index)
    for c in Mc.BASE_FEATURES:
        v = pd.to_numeric(df[c], errors="coerce").astype(float)
        if c in Mc.LOG_FEATURES:
            v = np.log1p(v.clip(lower=0))
        x[c] = v
    for s in ["spring", "summer", "autumn", "winter"]:
        x["season_" + s] = (df["season"] == s).astype(float)
    if cols is not None:
        x = x.reindex(columns=cols)
    return x


def gbm():
    return HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        random_state=0,
    )


def train_game_models(hist):
    models = {}
    xa = X(hist)
    cols = list(xa.columns)
    dep = (
        pd.get_dummies(hist["depth_bin"])
        .reindex(columns=config.DEPTH_ARMS, fill_value=0)
        .astype(float)
    )
    for y in WIN_Y:
        ok = hist[y].notna().to_numpy()
        nd = ok & ~hist["discounted"].astype(bool).to_numpy()
        models[("m0", y)] = gbm().fit(xa[nd], hist.loc[nd, y])
        xs = pd.concat([xa, dep], axis=1)
        models[("ml", y)] = gbm().fit(xs[ok], hist.loc[ok, y])
    return models, cols


# ------------------------------------------------------------------ lock / score
def busy(ev):
    return ev[ev["analysis_sample"] & (ev["base_rate"] >= config.BUSY_MIN)]


def lock(target, model, tag):
    t = time.time()
    d = out_dir(target)
    ev = events()
    t0 = sale_start(target)
    pubs, tr, last_sale = publisher_forecast(ev, target)
    pubs.to_csv(d / "publisher_forecast.csv", index=False)
    tr.to_csv(d / "publisher_transition.csv")
    print(
        f"A. publisher forecast for {len(pubs):,} games (last sale: {last_sale})",
        flush=True,
    )

    est = json.loads((M.OUT / f"estimates_{tag}.json").read_text())[model]
    exclude = [target] if tag.startswith("without_") else None
    env = M.Env(exclude)
    season = (
        ev.loc[ev["sale"] == target, "season"].iloc[0]
        if (ev["sale"] == target).any()
        else target.split()[0].lower()
    )
    tab = effect_table(model, est["z"], env, season)
    if N_BAND > 0:
        tab = add_bands(tab, model, est, env, season, tag)
    tab.to_csv(d / "effect_table.csv", index=False)
    # ex ante (before the sale): forecast depth mix x the model's effect for games that
    # choose each depth (selection: type = chosen depth; recency pooled)
    ex = []
    feats = M.MODELS[model]
    sel = "selection" in feats
    bz = set(busy(ev)["app_id"])
    pb = pubs[pubs["app_id"].isin(bz)]
    mixf = np.array([pb[f"p_{a}"].sum() for a in config.DEPTH_ARMS[1:]])
    mixf = mixf / mixf.sum()
    tall = tab[tab["recency"] == "all"]
    for w in list(B.WINDOWS)[:5]:
        vals, lows, highs = [], [], []
        for k, a in enumerate(config.DEPTH_ARMS[1:]):
            grp = f"type:{a}" if sel else tall["group"].iloc[0]
            r = tall[
                (tall["group"] == grp) & (tall["depth"] == a) & (tall["window"] == w)
            ].iloc[0]
            vals.append(r["tau"])
            lows.append(r.get("low", np.nan))
            highs.append(r.get("high", np.nan))
        ex.append(
            {
                "window": w,
                "predicted ATT": float(mixf @ vals),
                "low": float(mixf @ lows),
                "high": float(mixf @ highs),
            }
        )
    for k, a in enumerate(config.DEPTH_ARMS[1:]):
        grp = f"type:{a}" if sel else tall["group"].iloc[0]
        r = tall[
            (tall["group"] == grp)
            & (tall["depth"] == a)
            & (tall["window"] == "during the sale")
        ].iloc[0]
        ex.append(
            {
                "window": f"during, {a} (ATT: games that chose it)",
                "predicted ATT": r["tau"],
                "low": r.get("low", np.nan),
                "high": r.get("high", np.nan),
            }
        )
    ex.append(
        {
            "window": "busier games forecast to discount (share)",
            "predicted ATT": float(pb["p_discount"].mean()),
            "low": np.nan,
            "high": np.nan,
        }
    )
    for k, a in enumerate(config.DEPTH_ARMS[1:]):
        ex.append(
            {
                "window": f"forecast depth mix: {a}",
                "predicted ATT": float(mixf[k]),
                "low": np.nan,
                "high": np.nan,
            }
        )
    pd.DataFrame(ex).to_csv(d / "ex_ante_forecast.csv", index=False)
    cf = depth_counterfactuals(model, est["z"], env, season)
    if cf is not None:
        cf.to_csv(d / "depth_counterfactuals.csv", index=False)
    cls = game_classes(env)
    pd.DataFrame({"app_id": cls.index, "class": cls.values}).to_csv(
        d / "game_classes.csv", index=False
    )
    print(f"B. effect table ({len(tab)} rows)  [{time.time() - t:.0f}s]", flush=True)

    hist = busy(ev[ev["start"] < t0]).reset_index(drop=True)
    models, cols = train_game_models(hist)
    blob = pickle.dumps({"models": models, "cols": cols})
    (d / "game_models.pkl").write_bytes(blob)
    base_tag = tag.removesuffix("_sel").removesuffix("_att")
    hist_m = pd.read_csv(M.OUT / f"moments_{base_tag}.csv")
    hist_m.to_csv(d / "history_moments.csv", index=False)
    meta = {
        "target": target,
        "model": model,
        "estimates": tag,
        "z": est["z"],
        "J": est["J"],
        "params": est["params"],
        "history_sales_through": last_sale,
        "game_models_sha256": hashlib.sha256(blob).hexdigest(),
        "locked_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    (d / "lock.json").write_text(json.dumps(meta, indent=1))
    print(f"locked in {d}  [{time.time() - t:.0f}s]", flush=True)


def tau_lookup(tab, df, model):
    """Structural effect for each game-event at its realized cell (0 if not discounted)."""
    feats = M.MODELS[model]
    days = df["days_since_discount"].fillna(np.inf)
    rec = np.where(
        days <= REC_EDGES[0], "recent (1-42 days)", "longer (43+ days or never)"
    )
    if "classes" in feats:
        grp = df["class"].fillna("middle")
    elif "selection" in feats:
        grp = "type:" + df["chosen"].fillna(df["depth_bin"])
    else:
        grp = pd.Series("all", index=df.index)
    key = tab.set_index(["group", "recency", "depth", "window"])["tau"]
    out = {}
    for y, w in WIN_Y.items():
        vals = []
        for gname, r, dp in zip(grp, rec, df["depth_bin"]):
            vals.append(0.0 if dp == "none" else key.get((gname, r, dp, w), np.nan))
        out[y] = np.array(vals)
    return out


def score(target):
    d = out_dir(target)
    meta = json.loads((d / "lock.json").read_text())
    model = meta["model"]
    ev = events()
    tg = (
        busy(ev[ev["sale"] == target])
        .dropna(subset=["y_during", "pre_trend", "depth_bin"])
        .reset_index(drop=True)
    )
    if tg.empty:
        raise SystemExit(
            f"no events for {target} yet: rebuild events.parquet after the sale"
        )
    tab = pd.read_csv(d / "effect_table.csv")
    cls = pd.read_csv(d / "game_classes.csv").set_index("app_id")["class"]
    tg["class"] = tg["app_id"].map(cls)
    tg["chosen"] = tg["depth_bin"]
    res = {}

    # A. publishers (all analysis-sample games of the target sale)
    pubs = pd.read_csv(d / "publisher_forecast.csv")
    act = ev[ev["analysis_sample"] & (ev["sale"] == target)][
        ["app_id", "depth_bin", "discounted"]
    ]
    a = pubs.merge(act, on="app_id")
    y = a["discounted"].astype(float)
    res["publishers"] = {
        "games": len(a),
        "discount rate: predicted": float(a["p_discount"].mean()),
        "discount rate: actual": float(y.mean()),
        "Brier score": float(((a["p_discount"] - y) ** 2).mean()),
        "Brier score of a constant (actual rate)": float(((y.mean() - y) ** 2).mean()),
        "depth group correct": float((a["predicted_depth"] == a["depth_bin"]).mean()),
        "depth group correct, same-as-last rule": float(
            (a["last_depth"] == a["depth_bin"]).mean()
        ),
    }

    # B1. aggregate: target-sale DR moments vs predictions
    tm_file = M.OUT / f"moments_only_{target.replace(' ', '_')}.csv"
    if not tm_file.exists():
        MO.compute(MO.busy_sample(sales=[target])).to_csv(tm_file, index=False)
    tm = pd.read_csv(tm_file).set_index("moment")
    hm = pd.read_csv(d / "history_moments.csv").set_index("moment")
    taus = tau_lookup(tab, tg, model)
    disc = tg["depth_bin"] != "none"
    pred = {}
    # windows: average tau over the target's discounted game-events (realized mix), which
    # is the ATT-weighted analogue; depth: average over all game-events of the cell taus
    for y, w in WIN_Y.items():
        pred[w] = float(np.nanmean(taus[y][disc]))
    for dp in config.DEPTH_ARMS[1:]:
        # depth ATE: every game-event at depth dp (games keep their own type/class)
        t2 = tau_lookup(tab, tg.assign(depth_bin=dp), model)
        pred[f"during, {dp}"] = float(np.nanmean(t2["y_during"]))
        own = tg["depth_bin"] == dp
        pred[f"during, {dp} (ATT: games that chose it)"] = float(
            np.nanmean(taus["y_during"][own])
        )
    days = tg["days_since_discount"].fillna(np.inf)
    for g, m_ in [
        ("recent (1-42 days)", days <= 42),
        ("longer (43+ days or never)", days > 42),
    ]:
        sub = tg[m_]
        for dp_y, w in [
            ("y_during", "during the sale"),
            ("y_after", "weeks 1-2 after"),
        ]:
            vals = []
            for dp in config.DEPTH_ARMS[1:]:
                share = (sub.loc[sub["depth_bin"] != "none", "depth_bin"] == dp).mean()
                vals.append(
                    share
                    * np.nanmean(tau_lookup(tab, sub.assign(depth_bin=dp), model)[dp_y])
                )
            pred[f"{w}, last discount {g}"] = float(np.sum(vals))
            sd = sub["depth_bin"] != "none"
            pred[f"{w}, last discount {g} (ATT)"] = float(
                np.nanmean(tau_lookup(tab, sub, model)[dp_y][sd.to_numpy()])
            )
    for y, w in WIN_Y.items():
        pred[f"{w} (ATT)"] = pred[w]
    rows = []
    for k in tm.index:
        if k not in pred and k not in hm.index:
            continue
        rows.append(
            {
                "moment": k,
                "actual (DR, target sale)": tm.loc[k, "data"],
                "se": tm.loc[k, "se"],
                "structural": pred.get(k, np.nan),
                "past average": hm.loc[k, "data"] if k in hm.index else np.nan,
            }
        )
    agg = pd.DataFrame(rows)
    agg["structural z"] = (agg["structural"] - agg["actual (DR, target sale)"]) / agg[
        "se"
    ]
    agg["past average z"] = (
        agg["past average"] - agg["actual (DR, target sale)"]
    ) / agg["se"]
    agg.to_csv(d / "score_aggregate.csv", index=False)
    tgt = agg[agg["structural"].notna()]
    res["aggregate"] = {
        "moments": len(tgt),
        "structural: sum of z^2": float((tgt["structural z"] ** 2).sum()),
        "past average: sum of z^2": float((tgt["past average z"] ** 2).sum()),
    }

    # B2. per game
    gm = pickle.loads((d / "game_models.pkl").read_bytes())
    xs = X(tg, gm["cols"])
    dep = (
        pd.get_dummies(tg["depth_bin"])
        .reindex(columns=config.DEPTH_ARMS, fill_value=0)
        .astype(float)
    )
    per = []
    for y, w in WIN_Y.items():
        ok = tg[y].notna().to_numpy()
        if ok.sum() == 0:
            continue
        m0 = gm["models"][("m0", y)].predict(xs)
        ml = gm["models"][("ml", y)].predict(pd.concat([xs, dep], axis=1))
        # past doubly robust effect for games like these: ATT of the chosen depth (sale
        # window) or the ATT of discounting (other windows)
        rf = np.array(
            [
                0.0
                if dp == "none"
                else hm.loc[f"during, {dp} (ATT: games that chose it)", "data"]
                if y == "y_during"
                else hm.loc[f"{w} (ATT)", "data"]
                for dp in tg["depth_bin"]
            ]
        )
        dep0 = dep * 0
        dep0["none"] = 1.0
        ml0 = gm["models"][("ml", y)].predict(pd.concat([xs, dep0], axis=1))
        cand = {
            "ML baseline + structural effect": ml0 + np.nan_to_num(taus[y]),
            "ML baseline + past DR effect": ml0 + rf,
            "structural (m0 + model effect)": m0 + np.nan_to_num(taus[y]),
            "reduced form (m0 + past DR effect)": m0 + rf,
            "machine learning (boosting with depth)": ml,
            "no effect (m0 only)": m0,
        }
        yy = tg[y].to_numpy()
        for name, p in cand.items():
            for sub, msk in [("discounted", ok & disc.to_numpy()), ("all", ok)]:
                e = p[msk] - yy[msk]
                per.append(
                    {
                        "window": w,
                        "games": sub,
                        "predictor": name,
                        "n": int(msk.sum()),
                        "RMSE": float(np.sqrt(np.mean(e**2))),
                        "mean error": float(np.mean(e)),
                        "corr": float(np.corrcoef(p[msk], yy[msk])[0, 1]),
                    }
                )
    per = pd.DataFrame(per)
    per.to_csv(d / "score_per_game.csv", index=False)
    (d / "score.json").write_text(json.dumps(res, indent=1))
    pd.set_option("display.width", 220)
    print(json.dumps(res, indent=1))
    print(agg.round(3).to_string(index=False))
    print(per.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lock", "score"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--model", default="classes+attention")
    ap.add_argument("--tag", default="all")
    a = ap.parse_args()
    if a.cmd == "lock":
        lock(a.target, a.model, a.tag)
    else:
        score(a.target)


if __name__ == "__main__":
    main()
