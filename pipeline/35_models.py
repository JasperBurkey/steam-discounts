"""Step 35: candidate structural models, one estimation framework.

The two-type model (33) showed that the buy-or-wait model's remaining misfit is the depth
gradient: deep cuts (61%+) sell more than a model where buyers respond only to price can
produce. Here several extensions of the one-type model of 31/33 are estimated on the same
12 moments (and, for the out-of-sample test, without a held-out sale):

  base        one type (mu, sigma, delta, pi, phi), as 31/33
  attention   + alpha: a discounted week brings extra arrivals, 1 + alpha * cut (cut as a
              share of the regular price). Buyers who were not looking notice the game
              when it is on sale (store pages, sale lists, wishlist e-mails); the extra
              arrivals then decide like everyone else, so some wait.
  deal        + gamma: transaction utility (Thaler 1985): a purchase on discount pays
              v - p + gamma * cut, so a deep cut is worth more than its price saving.
  taste       + lam estimated instead of fixed (scale of the logit taste shocks: how
              noisy buy-or-wait choices are)
  classes     game heterogeneity with no new parameters: games are split into rare,
              middle and habitual discounters (terciles of the share of weeks
              discounted); each class has its own estimated price process, and buyers of
              a game know its class. Model moments average over classes with the data's
              class shares and depth mixes.
  classval    (with classes) + dmu0, dmu2: the mean log valuation of rare and habitual
              discounters' buyers relative to middle ones (games differ in demand, not
              only in how often they discount)
  selection   + eta, eta0: selection on demand. Games are typed by the depth their
              publisher chose; buyers of games cut deeper have mean log valuation shifted
              by eta per unit of cut, non-discounters by eta0. Fits ATT moments (each game
              at its own depth) and depth ATEs (every game at every depth) together.
  calendar    Steam's sale lengths, no new parameters: spring and autumn sales last one
              week, summer two, winter 18 days (three model weeks). The game stays at its
              sale depth for the whole sale, and each data window is matched to the model
              weeks it covers (the sale window spans L weeks; "weeks 1-2 after" starts when
              the sale ends). Model moments average over seasons with the data's shares.
              Matters for reviews: they lag purchases, so a longer sale window catches more
              of its own buyers' reviews.
  and combinations (classes+attention, ...).

Numerics (QuantEcon, Sargent and Stachurski DP Vol. I):
  * the logit Bellman fixed point is solved by Rust's (1987) polyalgorithm: a few
    successive approximations, then Newton-Kantorovich steps, which converge
    quadratically; checked against successive approximation and, as lam -> 0, against
    quantecon.markov.DiscreteDP (tests/test_models.py). This removes the slow
    convergence of value iteration when buyers rarely lose interest.
  * price processes: quantecon.markov.MarkovChain (stationary distribution for the
    starting states of the simulated paths).

  python 35_models.py fit [model ...]           estimate on all sales
  python 35_models.py fit --without "Winter Sale 2025" [model ...]
  add --att to target the ATT moments (games that discounted) instead of ATEs
Outputs: results/estimation/models/
"""

import argparse
import importlib
import json
import os
import time

import config
import numpy as np
import pandas as pd
from quantecon.markov import MarkovChain
from scipy.optimize import minimize
from scipy.stats import chi2

E = importlib.import_module("31_estimate_buy_or_wait")
B = E.B
OUT = config.ROOT.parent / "results" / "estimation" / "models"
BETA = 0.995
LAM = 0.05
N_SIM = int(os.environ.get("N_SIM", 400))
REC_GROUPS = {  # weeks since the last discounted week -> data group
    "recent (1-42 days)": (0, 6),
    "longer (43+ days or never)": (6, np.inf),
}
REC_WINDOWS = ["during the sale", "weeks 1-2 after"]
CLASSES = ["rare", "middle", "habitual"]
# sale length in weeks by season (round(days / 7): 7, 14, 7 and 18 days)
SEASON_WEEKS = {"spring": 1, "summer": 2, "autumn": 1, "winter": 3}
lg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
lgt = lambda p: np.log(p / (1 - p))  # noqa: E731

MODELS = {
    "base": [],
    "attention": ["attention"],
    "deal": ["deal"],
    "taste": ["taste"],
    "classes": ["classes"],
    "classes+attention": ["classes", "attention"],
    "classes+deal": ["classes", "deal"],
    "attention+taste": ["attention", "taste"],
    "classes+attention+taste": ["classes", "attention", "taste"],
    "classes+classval": ["classes", "classval"],
    "calendar+classes+classval": ["calendar", "classes", "classval"],
    "selection": ["selection"],
    "selection+calendar": ["selection", "calendar"],
    "selection+attention": ["selection", "attention"],
    "selection+deal": ["selection", "deal"],
    "calendar": ["calendar"],
    "calendar+attention": ["calendar", "attention"],
    "calendar+deal": ["calendar", "deal"],
    "calendar+classes": ["calendar", "classes"],
    "calendar+classes+attention": ["calendar", "classes", "attention"],
}


# ------------------------------------------------------------------ solver
def solve_newton(P, price, v, rho, lam, tol=1e-11, warm=None):
    """Logit Bellman fixed point V = lam log(exp(now/lam) + exp(rho V P'/lam)), all
    valuations at once. Successive approximations, then Newton-Kantorovich: for each
    valuation, (I - rho diag(1 - pb) P) dV = -(V - T V)."""
    now = v[:, None] - price[None, :]
    n = P.shape[0]
    V = np.maximum(now, 0) if warm is None else warm.copy()
    eye = np.eye(n)[None]

    def T(V):
        cont = rho * V @ P.T
        m = np.maximum(now, cont)
        TV = m + lam * np.log(np.exp((now - m) / lam) + np.exp((cont - m) / lam))
        pb = 1 / (1 + np.exp(np.clip((cont - now) / lam, -700, 700)))
        return TV, pb, cont

    for _ in range(10):
        V = T(V)[0]
    for _ in range(50):
        TV, pb, _ = T(V)
        R = V - TV
        if np.abs(R).max() < tol:
            break
        A = eye - rho * (1 - pb)[:, :, None] * P[None]
        V = V - np.linalg.solve(A, R[:, :, None])[:, :, 0]
    TV, pb, cont = T(V)
    return TV, pb, cont


# ------------------------------------------------------------------ environment
class Env:
    """Price processes and data-side weights (class shares, depth mixes)."""

    def __init__(self, exclude=None):
        ev = pd.read_parquet(config.EVENTS_PARQUET)
        busy = ev[ev["analysis_sample"] & (ev["base_rate"] >= config.BUSY_MIN)]
        if exclude:
            busy = busy[~busy["sale"].isin(exclude)]
        apps = sorted(busy["app_id"].unique())
        hist = (
            pd.read_parquet(config.PRICE_HISTORY_PARQUET)
            if config.PRICE_HISTORY_PARQUET.exists()
            else pd.read_parquet(B.COMPACT / "price_history.parquet")
        )
        hist["ts"] = pd.to_datetime(hist["ts"], utc=True)
        hist = hist.sort_values(["app_id", "ts"])
        s, e, _, w = B.week_grid()
        games, g, mean_cut = B.weekly_states(hist, apps, s, e)
        if exclude:  # price process estimated only from weeks before the held-out sale
            cal = pd.read_csv(config.ROOT / "sale_calendar.csv").set_index("sale")
            first = min(pd.Timestamp(cal.loc[x, "start"], tz="UTC") for x in exclude)
            keep = s < int(first.timestamp()) - 7 * 86400
            g, w = g[:, keep], w[keep]
        self.pg = 1 - mean_cut / 100
        self.cut = mean_cut / 100
        self.price = np.tile(self.pg, B.W)
        self.cut_s = np.tile(self.cut, B.W)
        self.P_all = B.transition(g, w)
        known = g >= 0
        share = ((g > 0) & known).sum(1) / np.maximum(known.sum(1), 1)
        lo, hi = np.quantile(share, [1 / 3, 2 / 3])
        cls = np.where(share <= lo, 0, np.where(share >= hi, 2, 1))
        self.P_cls = [B.transition(g, w, cls == c) for c in range(3)]
        app_cls = dict(zip(games, cls))
        busy = busy.assign(cls=busy["app_id"].map(app_cls)).dropna(subset=["cls"])
        self.busy = busy
        lens = busy["season"].map(SEASON_WEEKS).value_counts(normalize=True)
        self.L_share = {int(L): float(v) for L, v in lens.sort_index().items()}
        disc = busy[busy["discounted"]]
        mix = disc["depth_bin"].value_counts(normalize=True)
        self.mix_all = np.array([mix.get(B.GROUPS[k], 0) for k in range(1, B.D)])
        self.cls_share = np.array([(busy["cls"] == c).mean() for c in range(3)])
        tb = busy["depth_bin"].value_counts(normalize=True)
        self.type_share = np.array(
            [tb.get(B.GROUPS[k] if k else "none", 0) for k in range(B.D)]
        )
        self.cls_share_disc = np.array([(disc["cls"] == c).mean() for c in range(3)])
        self.cls_given_depth = {
            k: np.array(
                [
                    (disc.loc[disc["depth_bin"] == B.GROUPS[k], "cls"] == c).mean()
                    for c in range(3)
                ]
            )
            for k in range(1, B.D)
        }
        self.cls_mix = []
        for c in range(3):
            m = disc.loc[disc["cls"] == c, "depth_bin"].value_counts(normalize=True)
            self.cls_mix.append(
                np.array([m.get(B.GROUPS[k], 0) for k in range(1, B.D)])
            )
        # share of each depth group's game-events in each class (for depth ATEs, which
        # average over all game-events, the class share is used)


# ------------------------------------------------------------------ parameters
def names(feats):
    n = ["mu", "sigma", "delta", "pi", "phi"]
    if "attention" in feats:
        n.append("alpha")
    if "deal" in feats:
        n.append("gamma")
    if "taste" in feats:
        n.append("lam")
    if "classval" in feats:
        n += ["dmu0", "dmu2"]
    if "selection" in feats:
        n += ["eta", "eta0"]
    return n


def unpack(z, feats):
    th = dict(zip(["mu", "sigma", "delta", "pi", "phi"], B.unpack(z[:5])))
    i = 5
    for f, key in [("attention", "alpha"), ("deal", "gamma"), ("taste", "lam")]:
        if f in feats:
            th[key] = float(np.exp(z[i]))
            i += 1
    if "classval" in feats:
        th["dmu0"], th["dmu2"] = float(z[i]), float(z[i + 1])
    if "selection" in feats:
        j = i + (2 if "classval" in feats else 0)
        th["eta"], th["eta0"] = float(z[j]), float(z[j + 1])
    th.setdefault("alpha", 0.0)
    th.setdefault("gamma", 0.0)
    th.setdefault("lam", LAM)
    return th


def pack(th, feats):
    z = list(B.pack([th[k] for k in ["mu", "sigma", "delta", "pi", "phi"]]))
    for f, key in [("attention", "alpha"), ("deal", "gamma"), ("taste", "lam")]:
        if f in feats:
            z.append(np.log(th[key]))
    if "classval" in feats:
        z += [th.get("dmu0", 0.0), th.get("dmu2", 0.0)]
    if "selection" in feats:
        z += [th.get("eta", 0.0), th.get("eta0", 0.0)]
    return np.array(z)


# ------------------------------------------------------------------ simulation
def make_draws(n, seed, P):
    """Starting states from the chain's stationary distribution at the sale week."""
    rng = np.random.default_rng(seed)
    st = MarkovChain(P).stationary_distributions[0][: B.D]
    st = st / st.sum()
    T0 = B.W * B.PRE_CYCLES
    return (
        rng.choice(B.D, n, p=st),
        rng.random((n, T0 - 1)),
        rng.random((n, 52 - 1)),
    )


def run_flows(path, pb, delta, arr, mass):
    """Weekly purchases along paths; arr[path] are arrivals in each state."""
    n, T = path.shape
    q = np.zeros((n, T))
    nv = pb.shape[0]
    for t in range(T):
        mass = mass + arr[path[:, t]][:, None] / nv
        b = pb[:, path[:, t]].T
        q[:, t] = (mass * b).sum(1)
        mass = mass * (1 - b) * (1 - delta)
    return q, mass


def simulate_class(th, P, env, draws, Ls=(1,)):
    """One price process: arms k = 0..3 (sale depth), purchases, reviews, prices, for
    each sale length L in weeks (the game stays at depth k for L weeks; buyers' choices in
    sale weeks use the sale-week state), and weeks since the last discount before the sale.
    Returns ({L: arms}, T0, rec)."""
    beta, lam = BETA, th["lam"]
    delta, pi = th["delta"], th["pi"]
    v = B.valuations(th["mu"], th["sigma"])
    price = env.price
    pe = price - th["gamma"] * env.cut_s  # perceived price (transaction utility)
    arr = 1 + th["alpha"] * env.cut_s
    rho = beta * (1 - delta)
    V, pb, _ = solve_newton(P, pe, v, rho, lam)
    start, u_pre, u_post = draws
    n = len(start)
    T0 = B.W * B.PRE_CYCLES
    pre = B.simulate_paths(P, start, u_pre)
    q_pre, mass = run_flows(pre[:, :-1], pb, delta, arr, np.zeros((n, B.N_V)))
    wk1 = pre[:, -1]
    by_L = {L: {} for L in Ls}
    for k in range(B.D):
        # week before: informed buyers know the sale state k (sale week: w = 0, depth k)
        cont_inf = rho * V[:, k][None, :]
        now1 = v[None, :] - pe[wk1][:, None]
        p_inf = 1 / (1 + np.exp(np.clip((cont_inf - now1) / lam, -700, 700)))
        p_un = pb[:, wk1].T
        a1 = arr[wk1][:, None] / B.N_V
        mi = pi * mass + pi * a1
        mu_ = (1 - pi) * mass + (1 - pi) * a1
        q1 = (mi * p_inf).sum(1) + (mu_ * p_un).sum(1)
        m1 = (mi * (1 - p_inf) + mu_ * (1 - p_un)) * (1 - delta)
        tail = B.simulate_paths(P, np.full(n, k), u_post)
        for L in Ls:
            cont = np.hstack([np.full((n, L - 1), k), tail]).astype(int)
            q, _ = run_flows(cont, pb, delta, arr, m1)
            qq = np.hstack([q_pre, q1[:, None], q])
            pp = np.hstack([price[pre[:, :-1]], price[wk1][:, None], price[cont]])
            by_L[L][k] = (qq, B.lagged(qq, th["phi"]), pp)
    disc = (pre % B.D) > 0
    last = np.where(disc.any(1), T0 - 1 - np.argmax(disc[:, ::-1], axis=1), -(10**6))
    return by_L, T0, T0 - last


def windows_for(L):
    """Model weeks of each data window for a sale lasting L weeks."""
    s = L - 1
    return {
        "week before the sale": [-1],
        "during the sale": list(range(L)),
        "weeks 1-2 after": [s + 1, s + 2],
        "weeks 3-4 after": [s + 3, s + 4],
        "weeks 5-6 after": [s + 5, s + 6],
        "net": [-1] + list(range(L)) + [s + 1, s + 2, s + 3, s + 4],
    }


def window_effects(arms, T0, mask=None, L=1):
    """Per depth k: mean log ratio of reviews (and revenue proxy) by window, over paths."""
    qc, rc, pc = arms[0]
    sel = slice(None) if mask is None else mask
    out = {}
    for k in range(1, B.D):
        qt, rt, pt = arms[k]
        o = {}
        for name, weeks in windows_for(L).items():
            cols = [T0 + x for x in weeks]
            o[name] = np.mean(B._lr(rt[sel][:, cols].sum(1), rc[sel][:, cols].sum(1)))
            o["proxy " + name] = np.mean(
                B._lr(
                    (rt[sel][:, cols] * pt[sel][:, cols]).sum(1),
                    (rc[sel][:, cols] * pc[sel][:, cols]).sum(1),
                )
            )
        out[k] = o
    return out


def model_moments(th, feats, env, draws_by):
    if "selection" in feats:
        return model_moments_sel(th, feats, env, draws_by)
    return model_moments_cls(th, feats, env, draws_by)


def model_moments_sel(th, feats, env, draws_by):
    """Selection on demand: games are typed by the depth their publisher chose (none,
    1-33%, 34-60%, 61%+). A type-k game's buyers have mean log valuation
        mu_k = mu + eta (cut_k - cut_1)   (k >= 1),     mu_0 = mu + eta0,
    so publishers of games with weaker remaining demand can choose deeper cuts. ATT
    moments use each type at its own depth; depth ATEs average a depth's effect over all
    types (the data's shares of game-events), which is the extrapolation the reduced-form
    ATE makes."""
    lens = env.L_share if "calendar" in feats else {1: 1.0}
    c = env.cut
    ks = range(1, B.D)
    eff = {}  # type -> list of (sL, effects, recency effects)
    for t in range(B.D):
        mu_t = th["mu"] + (th["eta"] * (c[t] - c[1]) if t else th["eta0"])
        by_L, T0, rec = simulate_class(
            dict(th, mu=mu_t), env.P_all, env, draws_by["all"], tuple(lens)
        )
        eff[t] = []
        for L, sL in lens.items():
            arms = by_L[L]
            recef = {}
            for g, (lo, hi) in REC_GROUPS.items():
                mask = (rec > lo) & (rec <= hi)
                recef[g] = (
                    mask.mean(),
                    window_effects(arms, T0, mask, L) if mask.sum() >= 5 else None,
                )
            eff[t].append((sL, window_effects(arms, T0, L=L), recef))
    mix = env.mix_all / env.mix_all.sum()
    m = {}

    def own(t, key):  # type t at its own depth
        return sum(sL * ef[t][key] for sL, ef, _ in eff[t])

    for name in list(B.WINDOWS)[:5]:
        m[name + " (ATT)"] = sum(mix[k - 1] * own(k, name) for k in ks)
    for k in ks:
        m[f"during, {B.GROUPS[k]} (ATT: games that chose it)"] = own(
            k, "during the sale"
        )
        m[f"during, {B.GROUPS[k]}"] = sum(
            env.type_share[t]
            * sum(sL * ef[k]["during the sale"] for sL, ef, _ in eff[t])
            for t in range(B.D)
        )
    for g in REC_GROUPS:
        for name in REC_WINDOWS:
            num = den = 0.0
            for k in ks:
                for sL, _, recef in eff[k]:
                    sh, e = recef[g]
                    if e is None:
                        continue
                    w = mix[k - 1] * sL * sh
                    num += w * e[k][name]
                    den += w
            m[f"{name}, last discount {g} (ATT)"] = num / den if den > 0 else np.nan
    for nm, key in [("during", "proxy during the sale"), ("net", "proxy net")]:
        m[f"revenue proxy, {nm} (ATT)"] = sum(mix[k - 1] * own(k, key) for k in ks)
    return m


def model_moments_cls(th, feats, env, draws_by):
    """Moments averaged over classes (or the pooled process) and sale lengths. ATE-type
    moments weight classes by their share of all game-events; ATT-type moments (suffix
    "(ATT)") by their share of discounted game-events, or of those choosing each depth."""
    parts = []  # (class, sale-length weight, depth mix, effects, recency effects)
    procs = (
        [(c, env.P_cls[c]) for c in range(3)]
        if "classes" in feats
        else [("all", env.P_all)]
    )
    lens = env.L_share if "calendar" in feats else {1: 1.0}
    for key, P in procs:
        th_c = dict(th, mu=th["mu"] + th.get(f"dmu{key}", 0.0))
        by_L, T0, rec = simulate_class(th_c, P, env, draws_by[key], tuple(lens))
        mix = env.cls_mix[key] if key != "all" else env.mix_all
        for L, sL in lens.items():
            arms = by_L[L]
            ef = window_effects(arms, T0, L=L)
            recef = {}
            for g, (lo, hi) in REC_GROUPS.items():
                mask = (rec > lo) & (rec <= hi)
                recef[g] = (
                    mask.mean(),
                    window_effects(arms, T0, mask, L) if mask.sum() >= 5 else None,
                )
            parts.append((key, sL, mix / mix.sum(), ef, recef))

    def wt(key, kind, k=None):
        if key == "all":
            return 1.0
        if kind == "ate":
            return env.cls_share[key]
        if kind == "att":
            return env.cls_share_disc[key]
        return env.cls_given_depth[k][key]

    ks = range(1, B.D)
    m = {}
    for kind, suf in [("ate", ""), ("att", " (ATT)")]:
        for name in list(B.WINDOWS)[:5]:
            m[name + suf] = sum(
                wt(c, kind) * sL * np.dot(mx, [ef[k][name] for k in ks])
                for c, sL, mx, ef, _ in parts
            )
        for g in REC_GROUPS:
            for name in REC_WINDOWS:
                num = den = 0.0
                for c, sL, mx, _, recef in parts:
                    sh, e = recef[g]
                    if e is None:
                        continue
                    w = wt(c, kind) * sL * sh
                    num += w * np.dot(mx, [e[k][name] for k in ks])
                    den += w
                m[f"{name}, last discount {g}{suf}"] = num / den if den > 0 else np.nan
    for k in ks:
        m["during, " + B.GROUPS[k]] = sum(
            wt(c, "ate") * sL * ef[k]["during the sale"] for c, sL, _, ef, _ in parts
        )
        m[f"during, {B.GROUPS[k]} (ATT: games that chose it)"] = sum(
            wt(c, "depth", k) * sL * ef[k]["during the sale"]
            for c, sL, _, ef, _ in parts
        )
    for nm, key in [("during", "proxy during the sale"), ("net", "proxy net")]:
        m[f"revenue proxy, {nm} (ATT)"] = sum(
            wt(c, "att") * sL * np.dot(mx, [ef[k][key] for k in ks])
            for c, sL, mx, ef, _ in parts
        )
    return m


# ------------------------------------------------------------------ estimation
def load_targets(tag, att=False):
    """Targeted moments: results/estimation/models/moments_<tag>.csv if present, else the
    published targets (15 + 33a). att: target the ATT versions instead (effects for the
    game-events that discounted, or that chose each depth)."""
    f = OUT / f"moments_{tag}.csv"
    if f.exists():
        d = pd.read_csv(f)
        if att:
            is_att = d["moment"].str.contains(r"\(ATT") & ~d["moment"].str.startswith(
                "revenue"
            )
            is_depth_ate = d["moment"].str.match(r"^during, [0-9]") & ~d[
                "moment"
            ].str.contains("ATT")
            d["targeted"] = is_att | (is_depth_ate if att == "sel" else False)
        t = {r["moment"]: (r["data"], r["se"]) for _, r in d[d["targeted"]].iterrows()}
        u = {r["moment"]: (r["data"], r["se"]) for _, r in d[~d["targeted"]].iterrows()}
        return t, u
    t = dict(B.TARGETS)
    rec = pd.read_csv(
        config.ROOT.parent / "results" / "estimation" / "recency_moments.csv"
    )
    for _, r in rec.iterrows():
        t[f"{r['outcome']}, last discount {r['group']}"] = (r["ATE"], r["se"])
    return t, dict(B.UNTARGETED)


class Problem:
    def __init__(self, feats, env, targets, n_sim=N_SIM, seed=config.SEED):
        self.feats, self.env = feats, env
        self.tg = list(targets)
        self.tv = np.array([targets[k][0] for k in self.tg])
        self.ts = np.array([targets[k][1] for k in self.tg])
        self.draws = {"all": make_draws(n_sim, seed, env.P_all)}
        if "classes" in feats:
            for c in range(3):
                self.draws[c] = make_draws(n_sim, seed + 1 + c, env.P_cls[c])

    def moments(self, z):
        return model_moments(unpack(z, self.feats), self.feats, self.env, self.draws)

    def vec(self, z):
        m = self.moments(z)
        return np.array([m[k] for k in self.tg])

    def crit(self, z):
        try:
            m = self.vec(z)
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            return 1e6
        if not np.all(np.isfinite(m)):
            return 1e6
        return float((((m - self.tv) / self.ts) ** 2).sum())


def estimate(prob, starts, maxiter=2500, log=print):
    best = None
    for s0 in starts:
        r = minimize(
            prob.crit,
            s0,
            method="Nelder-Mead",
            options={
                "maxiter": maxiter,
                "xatol": 1e-4,
                "fatol": 1e-4,
                "adaptive": True,
            },
        )
        r2 = minimize(
            prob.crit, r.x, method="BFGS", options={"gtol": 1e-4, "maxiter": 200}
        )
        r = r2 if r2.fun <= r.fun else r
        log(f"    start -> J {r.fun:.2f}")
        if best is None or r.fun < best.fun:
            best = r
    return best


def param_se(prob, z, h=1e-3):
    G = np.zeros((len(prob.tg), len(z)))
    for j in range(len(z)):
        e = np.zeros(len(z))
        e[j] = h
        G[:, j] = (prob.vec(z + e) - prob.vec(z - e)) / (2 * h)
    Vz = np.linalg.pinv(G.T @ np.diag(1 / prob.ts**2) @ G)
    nm = names(prob.feats)
    f0 = np.array([unpack(z, prob.feats)[k] for k in nm])
    Jt = np.zeros((len(nm), len(z)))
    for j in range(len(z)):
        e = np.zeros(len(z))
        e[j] = 1e-5
        Jt[:, j] = (np.array([unpack(z + e, prob.feats)[k] for k in nm]) - f0) / 1e-5
    V = Jt @ Vz @ Jt.T
    return pd.DataFrame(
        {"parameter": nm, "estimate": f0, "se": np.sqrt(np.clip(np.diag(V), 0, None))}
    ), Vz


def starts_for(feats, z_base):
    th = unpack(z_base, [])
    out = []
    for extra in [
        {"alpha": 0.5, "gamma": 0.3, "lam": 0.05},
        {"alpha": 2.0, "gamma": 1.0, "lam": 0.1},
    ]:
        out.append(pack({**th, **extra}, feats))
    alt = dict(th, mu=0.3, sigma=1.0, delta=0.1, pi=0.4, phi=0.65)
    out.append(pack({**alt, "alpha": 1.0, "gamma": 0.5, "lam": 0.05}, feats))
    return out


def fit_models(models, exclude=None, log=print, quick=False, att=False):
    tag = "all" if not exclude else "without_" + exclude[0].replace(" ", "_")
    env = Env(exclude)
    targets, untargeted = load_targets(tag, att)
    tag_out = tag + {False: "", True: "_att", "sel": "_sel"}[att]
    log(f"targets: {tag_out} ({len(targets)} moments)")
    res_file = OUT / f"estimates_{tag_out}.json"
    saved = json.loads(res_file.read_text()) if res_file.exists() else {}
    z_base = np.array(
        json.loads((E.OUT / "two_types" / "estimates.json").read_text())["one type"]
    )
    t0 = time.time()
    for name in models:
        feats = MODELS[name]
        prob = Problem(feats, env, targets)
        starts = [np.array(saved[name]["z"])] if name in saved else []
        warm = os.environ.get(
            "WARM_FROM"
        )  # e.g. all_sel: start from the full-sample fit
        if warm and (OUT / f"estimates_{warm}.json").exists():
            ws = json.loads((OUT / f"estimates_{warm}.json").read_text())
            if name in ws:
                starts.insert(0, np.array(ws[name]["z"]))
        # warm starts from saved nested models (their parameters, new ones at defaults)
        for other, sv in sorted(saved.items(), key=lambda kv: kv[1]["J"]):
            if (
                other != name
                and other in MODELS
                and set(MODELS[other]) <= set(feats)
                and MODELS[other]
            ):
                th_o = unpack(np.array(sv["z"]), MODELS[other])
                starts.append(pack({"alpha": 0.5, "gamma": 0.3, **th_o}, feats))
                break
        if "base" in saved:
            zb = np.array(saved["base"]["z"])
            starts += [
                pack({**unpack(zb, []), "alpha": 0.5, "gamma": 0.3, "lam": 0.05}, feats)
            ]
        starts += starts_for(feats, z_base)
        if quick:
            starts = starts[:1]
        starts = starts[: int(os.environ.get("MAX_STARTS", 99))]
        log(f"{name}: {len(starts)} starts")
        r = estimate(
            prob,
            starts,
            log=log,
            maxiter=800 if quick else int(os.environ.get("MAXITER", 2500)),
        )
        par, _ = param_se(prob, r.x)
        m = prob.moments(r.x)
        k = len(r.x)
        df = len(prob.tg) - k
        saved[name] = {
            "z": list(map(float, r.x)),
            "J": float(r.fun),
            "k": k,
            "df": df,
            "p": float(1 - chi2.cdf(r.fun, df)),
            "params": par.to_dict("records"),
            "moments": {kk: float(v) for kk, v in m.items()},
        }
        res_file.write_text(json.dumps(saved, indent=1))
        log(
            f"  {name}: J {r.fun:.2f} (df {df}, p {saved[name]['p']:.3f})  [{(time.time() - t0) / 60:.0f} min]"
        )
        log(par.round(3).to_string(index=False))
    write_tables(tag_out, targets, untargeted, saved)
    return saved


def write_tables(tag, targets, untargeted, saved):
    rows = []
    for name, s in saved.items():
        rows.append(
            {
                "model": name,
                "parameters": s["k"],
                "J": s["J"],
                "df": s["df"],
                "p-value": s["p"],
                "AIC-like (J + 2k)": s["J"] + 2 * s["k"],
            }
        )
    pd.DataFrame(rows).sort_values("J").to_csv(
        OUT / f"fit_tests_{tag}.csv", index=False
    )
    fit = []
    for k, (t, se) in list(targets.items()) + list(untargeted.items()):
        row = {"moment": k, "targeted": k in targets, "data": t, "se": se}
        for name, s in saved.items():
            row[name] = s["moments"].get(k, np.nan)
            row[name + " t"] = (row[name] - t) / se
        fit.append(row)
    pd.DataFrame(fit).to_csv(OUT / f"fit_{tag}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit"])
    ap.add_argument("models", nargs="*", default=list(MODELS))
    ap.add_argument("--without", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--att", action="store_true", help="target ATT moments")
    ap.add_argument(
        "--sel", action="store_true", help="target ATT moments + depth ATEs"
    )
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fit_models(
        a.models,
        [a.without] if a.without else None,
        log=lambda s: print(s, flush=True),
        quick=a.quick,
        att="sel" if a.sel else a.att,
    )


if __name__ == "__main__":
    main()
