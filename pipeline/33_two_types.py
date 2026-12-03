"""Step 33: two buyer types and more moments. Does the buy-or-wait model still get
rejected?

31_estimate_buy_or_wait.py estimated a one-type model on 8 moments and its fit test rejected
it (J = 24.1, 3 df). It overshot the sale spike and missed the depth gradient: one kind of
buyer can't respond weakly to shallow cuts and strongly to deep ones while also producing
the observed spike. Here:

Two buyer types (latent classes), the standard fix in durable-goods demand (Nair 2007):
  H  "fans": higher valuations (mu_H), own attrition delta_H
  L  "sale hunters": lower valuations (mu_L < mu_H), own attrition delta_L
  common: spread of log valuations sigma, share of arrivals that are H (s_H), informed
  share pi, review lag phi; patience beta = 0.995 (the profile in 31 was flat), taste-shock
  scale lam = 0.05. Both types solve the smooth (logit) buy-or-wait problem of 31 against
  the same price process; purchases are added up before the review lag.

More moments (12): the 8 of 15/31 plus 4 that measure pent-up demand directly. Doubly
robust ATEs for busier games by days since the last discount (33a_recency_moments.py):
recent (1-42 days) and longer (43+ days or never), each for reviews during the sale and in
weeks 1-2 after. In the model, the same split uses the weeks since the last
discounted week on each simulated price path before the sale.

Both models (one type: 5 parameters; two types: 8) are estimated on the same 14 moments,
so their J statistics are comparable (7 and 4 degrees of freedom). Standard errors as in 31
(moments treated as independent). Untargeted check: the net revenue proxy.

  python 33_two_types.py      (needs results/estimation/recency_moments.csv)
Outputs: results/estimation/two_types/
"""

import importlib
import json
import time

import config
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

E = importlib.import_module("31_estimate_buy_or_wait")
B = E.B
OUT = config.ROOT.parent / "results" / "estimation" / "two_types"
BETA = 0.995
LAM = E.LAM
N_SIM = 400
REC_FILE = config.ROOT.parent / "results" / "estimation" / "recency_moments.csv"
REC_GROUPS = {  # weeks since the last discounted week -> data group
    "recent (1-42 days)": (0, 6),
    "longer (43+ days or never)": (6, np.inf),
}
REC_WINDOWS = {
    "during the sale": "during the sale",
    "weeks 1-2 after": "weeks 1-2 after",
}
lg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
lgt = lambda p: np.log(p / (1 - p))  # noqa: E731


def targets():
    t = dict(B.TARGETS)
    rec = pd.read_csv(REC_FILE)
    for _, r in rec.iterrows():
        t[f"{r['outcome']}, last discount {r['group']}"] = (r["ATE"], r["se"])
    return t


# ------------------------------------------------------------------ model
def unpack(z, two):
    if not two:
        mu, sigma, delta, pi, phi = B.unpack(z)
        return {
            "types": [(1.0, mu, delta)],
            "sigma": sigma,
            "pi": pi,
            "phi": phi,
        }
    mu_l = z[1]
    mu_h = z[1] + np.exp(z[0])
    s_h = lg(z[3])
    return {
        "types": [(s_h, mu_h, lg(z[4])), (1 - s_h, mu_l, lg(z[5]))],
        "sigma": np.exp(z[2]),
        "pi": lg(z[6]),
        "phi": lg(z[7]),
    }


def describe(z, two):
    p = unpack(z, two)
    if not two:
        (_, mu, delta) = p["types"][0]
        return {
            "mu": mu,
            "sigma": p["sigma"],
            "delta": delta,
            "pi": p["pi"],
            "phi": p["phi"],
        }
    (s_h, mu_h, d_h), (_, mu_l, d_l) = p["types"]
    return {
        "mu_H (fans)": mu_h,
        "mu_L (sale hunters)": mu_l,
        "sigma": p["sigma"],
        "s_H (share of arrivals who are fans)": s_h,
        "delta_H": d_h,
        "delta_L": d_l,
        "pi": p["pi"],
        "phi": p["phi"],
    }


def flows_share(path, pb, delta, share, mass=None):
    n, T = path.shape
    mass = np.zeros((n, pb.shape[0])) if mass is None else mass.copy()
    q = np.zeros((n, T))
    for t in range(T):
        q[:, t], mass = E.step_p(mass, pb[:, path[:, t]].T, delta, share)
    return q, mass


def simulate(z, two, P, price, draws, beta=BETA, lam=LAM):
    p = unpack(z, two)
    start, u_pre, u_post = draws
    T0 = B.W * B.PRE_CYCLES
    pre = B.simulate_paths(P, start, u_pre)
    wk1 = pre[:, -1]
    conts = {k: B.simulate_paths(P, np.full(len(start), k), u_post) for k in range(B.D)}
    qsum = {k: 0.0 for k in range(B.D)}
    for share, mu, delta in p["types"]:
        v = B.valuations(mu, p["sigma"])
        V, pb, _ = E.solve_logit(P, price, v, beta, delta, lam)
        q_pre, mass = flows_share(pre[:, :-1], pb, delta, share)
        rho = beta * (1 - delta)
        for k in range(B.D):
            cont_inf = rho * V[:, k][None, :]
            now1 = v[None, :] - price[wk1][:, None]
            p_inf = 1 / (1 + np.exp(np.clip((cont_inf - now1) / lam, -700, 700)))
            q1i, m_inf = E.step_p(p["pi"] * mass, p_inf, delta, p["pi"] * share)
            q1u, m_un = E.step_p(
                (1 - p["pi"]) * mass, pb[:, wk1].T, delta, (1 - p["pi"]) * share
            )
            q, _ = flows_share(conts[k], pb, delta, share, m_inf + m_un)
            qsum[k] = qsum[k] + np.hstack([q_pre, (q1i + q1u)[:, None], q])
    arms = {}
    for k in range(B.D):
        pp = np.hstack([price[pre[:, :-1]], price[wk1][:, None], price[conts[k]]])
        arms[k] = (qsum[k], B.lagged(qsum[k], p["phi"]), pp)
    # weeks since the last discounted week before the sale week (column T0)
    disc = (pre % B.D) > 0
    last = np.where(disc.any(1), T0 - 1 - np.argmax(disc[:, ::-1], axis=1), -(10**6))
    rec = T0 - last
    return arms, T0, rec


def model_moments(z, two, P, price, mix, draws, tg):
    arms, T0, rec = simulate(z, two, P, price, draws)
    m = B.moments(B.effects(arms, T0, mix))
    for g, (lo, hi) in REC_GROUPS.items():
        mask = (rec > lo) & (rec <= hi)
        if mask.sum() < 10:
            out = {k: np.nan for k in REC_WINDOWS}
        else:
            sub = {k: tuple(a[mask] for a in arms[k]) for k in arms}
            ef = B.effects(sub, T0, mix)["mix"]
            out = {k: ef[w] for k, w in REC_WINDOWS.items()}
        for k, val in out.items():
            m[f"{k}, last discount {g}"] = val
    return np.array([m[k] for k in tg]), m


def criterion(z, two, P, price, mix, draws, tg, tv, ts):
    m, _ = model_moments(z, two, P, price, mix, draws, tg)
    if not np.all(np.isfinite(m)):
        return 1e6
    return float((((m - tv) / ts) ** 2).sum())


def estimate(two, args, starts):
    best = None
    for s0 in starts:
        r = minimize(
            criterion,
            s0,
            args=(two, *args),
            method="Nelder-Mead",
            options={"maxiter": 3000, "xatol": 1e-4, "fatol": 1e-4, "adaptive": True},
        )
        r2 = minimize(
            criterion, r.x, args=(two, *args), method="BFGS", options={"gtol": 1e-4}
        )
        r = r2 if r2.fun <= r.fun else r
        print(f"    start -> J {r.fun:.2f}", flush=True)
        if best is None or r.fun < best.fun:
            best = r
    return best


def jac(z, two, args, h=1e-3):
    P, price, mix, draws, tg, tv, ts = args
    G = np.zeros((len(tg), len(z)))
    for j in range(len(z)):
        e = np.zeros(len(z))
        e[j] = h
        hi = model_moments(z + e, two, P, price, mix, draws, tg)[0]
        lo = model_moments(z - e, two, P, price, mix, draws, tg)[0]
        G[:, j] = (hi - lo) / (2 * h)
    return G


def param_se(z, two, args):
    """Delta-method SEs of the reported parameters from Var(z) = (G'WG)^-1."""
    ts = args[-1]
    G = jac(z, two, args)
    Vz = np.linalg.pinv(G.T @ np.diag(1 / ts**2) @ G)
    names = list(describe(z, two))
    f0 = np.array(list(describe(z, two).values()))
    J = np.zeros((len(f0), len(z)))
    for j in range(len(z)):
        e = np.zeros(len(z))
        e[j] = 1e-5
        J[:, j] = (np.array(list(describe(z + e, two).values())) - f0) / 1e-5
    V = J @ Vz @ J.T
    return pd.DataFrame({"parameter": names, "estimate": f0, "se": np.sqrt(np.diag(V))})


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    P, price, pg, mix = E.setup()
    draws = E.make_draws(N_SIM, config.SEED)
    tgt = targets()
    tg = list(tgt)
    tv = np.array([tgt[k][0] for k in tg])
    ts = np.array([tgt[k][1] for k in tg])
    args = (P, price, mix, draws, tg, tv, ts)
    print(f"{len(tg)} moments  [{time.time() - t0:.0f}s]", flush=True)

    # one type: start from 31's estimate
    est31 = json.loads((E.OUT / "estimates.json").read_text())
    z1_0 = np.array(est31[str(BETA)]["z"])
    print("one type:", flush=True)
    r1 = estimate(False, args, [z1_0, B.pack((0.3, 1.0, 0.1, 0.4, 0.6))])
    # two types: starts built around the one-type estimate
    mu, sigma, delta, pi, phi = B.unpack(r1.x)
    starts2 = [
        np.array(
            [
                np.log(1.0),
                mu - 0.5,
                np.log(sigma),
                lgt(0.3),
                lgt(0.15),
                lgt(0.03),
                lgt(pi),
                lgt(phi),
            ]
        ),
        np.array(
            [
                np.log(2.0),
                mu - 1.0,
                np.log(max(sigma * 0.5, 0.2)),
                lgt(0.2),
                lgt(0.3),
                lgt(0.02),
                lgt(pi),
                lgt(phi),
            ]
        ),
        np.array(
            [
                np.log(0.5),
                mu,
                np.log(1.0),
                lgt(0.5),
                lgt(0.1),
                lgt(0.05),
                lgt(0.4),
                lgt(0.65),
            ]
        ),
    ]
    print("two types:", flush=True)
    r2 = estimate(True, args, starts2)
    print(f"estimated  [{(time.time() - t0) / 60:.0f} min]", flush=True)

    rows, fit = [], {}
    for name, two, r in [("one type", False, r1), ("two types", True, r2)]:
        k = len(r.x)
        df = len(tg) - k
        rows.append(
            {
                "model": name,
                "parameters": k,
                "moments": len(tg),
                "J": r.fun,
                "df": df,
                "p-value": 1 - chi2.cdf(r.fun, df),
            }
        )
        _, m = model_moments(r.x, two, *args[:4], tg)
        fit[name] = m
        param_se(r.x, two, args).to_csv(
            OUT / f"parameters_{name.replace(' ', '_')}.csv", index=False
        )
    tests = pd.DataFrame(rows)
    # likelihood-ratio-style comparison (difference in J, 3 df)
    dJ = r1.fun - r2.fun
    tests.loc[len(tests)] = {
        "model": "one type vs two types (difference in J)",
        "parameters": 3,
        "moments": np.nan,
        "J": dJ,
        "df": 3,
        "p-value": 1 - chi2.cdf(dJ, 3),
    }
    tests.to_csv(OUT / "fit_tests.csv", index=False)
    ft = pd.DataFrame(
        [
            {
                "moment": k,
                "targeted": True,
                "data": tgt[k][0],
                "se": tgt[k][1],
                "one type": fit["one type"][k],
                "two types": fit["two types"][k],
            }
            for k in tg
        ]
        + [
            {
                "moment": k,
                "targeted": False,
                "data": v[0],
                "se": v[1],
                "one type": fit["one type"][k],
                "two types": fit["two types"][k],
            }
            for k, v in B.UNTARGETED.items()
        ]
    )
    ft["one type t"] = (ft["one type"] - ft["data"]) / ft["se"]
    ft["two types t"] = (ft["two types"] - ft["data"]) / ft["se"]
    ft.to_csv(OUT / "fit.csv", index=False)
    (OUT / "estimates.json").write_text(
        json.dumps(
            {"one type": list(map(float, r1.x)), "two types": list(map(float, r2.x))}
        )
    )
    pd.set_option("display.width", 220)
    print(tests.round(3).to_string(index=False))
    print(ft.round(3).to_string(index=False))
    for name in ("one_type", "two_types"):
        print(
            name,
            "\n",
            pd.read_csv(OUT / f"parameters_{name}.csv").round(3).to_string(index=False),
        )
    print(f"Done in {(time.time() - t0) / 60:.0f} minutes")


if __name__ == "__main__":
    main()
