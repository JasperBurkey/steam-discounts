"""Candidate structural models (35): Newton solver, model extensions.

python -m unittest tests.test_models -v
"""

import importlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
M = importlib.import_module("35_models")
E, B = M.E, M.B


def toy():
    P, d = B.schedule_chain([3, 0])
    pg = np.array([1.0, 0.8, 0.55, 0.25])
    return P, pg[d]


def toy_env():
    """Pooled chain built from a random weekly-state panel (no data files needed)."""
    rng = np.random.default_rng(0)
    T = 200
    w = np.array([(-t) % B.W for t in range(T)])
    g = np.where(w == 0, rng.integers(0, B.D, (60, T)), (rng.random((60, T)) < 0.1) * 1)
    cut = np.array([0.0, 0.25, 0.5, 0.77])
    return SimpleNamespace(
        P_all=B.transition(g, w),
        price=np.tile(1 - cut, B.W),
        cut_s=np.tile(cut, B.W),
        mix_all=np.array([0.2, 0.3, 0.5]),
    )


class Newton(unittest.TestCase):
    def test_matches_successive_approximation(self):
        P, p = toy()
        v = B.valuations(0.0, 1.0)
        for delta in (0.2, 0.01):
            V1, p1, _ = E.solve_logit(P, p, v, 0.995, delta, 0.05)
            V2, p2, _ = M.solve_newton(P, p, v, 0.995 * (1 - delta), 0.05)
            self.assertLess(np.abs(V1 - V2).max(), 1e-7)
            self.assertLess(np.abs(p1 - p2).max(), 1e-7)

    def test_small_lambda_matches_discretedp(self):
        P, p = toy()
        v = B.valuations(0.0, 0.8)
        _, pb, _ = M.solve_newton(P, p, v, 0.99 * 0.95, 1e-4)
        agree = [
            np.mean((pb[i] > 0.5) == B.solve_discretedp(P, p, v[i], 0.99, 0.05)[1])
            for i in range(0, B.N_V, 8)
        ]
        self.assertGreater(np.mean(agree), 0.99)


class Extensions(unittest.TestCase):
    def setUp(self):
        self.env = toy_env()
        self.th = dict(
            mu=0.0,
            sigma=1.0,
            delta=0.1,
            pi=0.4,
            phi=0.6,
            alpha=0.0,
            gamma=0.0,
            lam=0.05,
        )
        self.draws = {"all": M.make_draws(200, 0, self.env.P_all)}

    def m(self, **kw):
        return M.model_moments({**self.th, **kw}, [], self.env, self.draws)

    def test_attention_raises_deep_more_than_shallow(self):
        a, b = self.m(), self.m(alpha=2.0)
        gain_deep = b["during, 61%+"] - a["during, 61%+"]
        gain_shallow = b["during, 1-33%"] - a["during, 1-33%"]
        self.assertGreater(gain_deep, gain_shallow)
        self.assertGreater(gain_deep, 0)

    def test_deal_utility_raises_sale_spike(self):
        self.assertGreater(self.m(gamma=0.5)["during, 61%+"], self.m()["during, 61%+"])

    def test_pack_roundtrip(self):
        feats = ["attention", "deal", "taste"]
        th = dict(self.th, alpha=0.7, gamma=0.2, lam=0.08)
        back = M.unpack(M.pack(th, feats), feats)
        for k in th:
            self.assertAlmostEqual(back[k], th[k], places=8)


if __name__ == "__main__":
    unittest.main()
