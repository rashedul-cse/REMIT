"""Learned baseline: boosted trees predict failure probability and safety of every set from probe readings."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as GBR, HistGradientBoostingClassifier as GBC
from sklearn.model_selection import GroupKFold
from .core import F, ALPHA, PINDEX, episode, retention

PLANS = [(1, 2, 4), (1, 2), (3,), (7,), (3, 7), (1, 2, 3), (3, 5, 6), (1, 2, 7), (1, 3, 7)]
KW = dict(max_iter=150, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=200, random_state=0)


def features(H, kind):
    X = []
    for Q, a, f, c, p in H['hist']: X += [a, p if kind == 'pool' else c]
    return np.array(X, float).T


def with_sets(X):
    W = np.tile(np.arange(1, 8), len(X))
    return np.c_[np.repeat(X, 7, 0), [[(w >> i) & 1 for i in range(3)] for w in W], [bin(w).count('1') for w in W]], W


class Plan:
    """Fixed probe plan followed by a decision rule; after a failed probe everything stays in place."""
    def __init__(s, plan, decide): s.plan, s.decide = plan, decide
    def __call__(s, step, H, rng):
        s.dead = np.zeros(H['n'], bool) if step == 0 else s.dead | H['last'][2]
        return np.where(s.dead, 0, 8 + PINDEX[s.plan[step]] if step < len(s.plan) else s.decide(H))


class Decide:
    def __init__(s, a, b, thr, rt, kind): s.a, s.b, s.thr, s.rt, s.kind = a, b, thr, rt, kind
    def __call__(s, H):
        X, _ = with_sets(features(H, s.kind)); q = s.a.predict(X).reshape(-1, 7).clip(0, 1); u = s.b.predict_proba(X)[:, 1].reshape(-1, 7)
        return np.c_[np.full(H['n'], s.rt[0]), np.where(u <= s.thr, s.rt[1:] + F * q, 1e9)].argmin(1)


def fit(w, cost, kind, E=8):
    rt = retention(cost); best = None
    for plan in PLANS:
        st = {}
        def grab(H): st['X'] = features(H, kind); st['dead'] = np.any([h[2] for h in H['hist']], 0); return np.zeros(H['n'], int)
        r = episode(Plan(plan, grab), w, cost, E=E, seed=41); X = st['X']; n0 = len(w['par']); sc = np.repeat(np.arange(n0), E)
        XX, Ws = with_sets(X); g = np.repeat(sc, 7); q = w['q'][g, Ws]; u = w['unsafe'][g, Ws].astype(int); qh, uh = np.zeros(len(q)), np.zeros(len(q))
        for tr, te in GroupKFold(4).split(XX, groups=g):
            a, b = GBR(**KW).fit(XX[tr], q[tr]), GBC(**KW).fit(XX[tr], u[tr]); qh[te] = a.predict(XX[te]); uh[te] = b.predict_proba(XX[te])[:, 1]
        qh = qh.reshape(-1, 7).clip(0, 1); uh = uh.reshape(-1, 7); dead = st['dead']; Q, U = w['q'][sc], w['unsafe'][sc]; i = np.arange(len(Q))
        pc = float((r['loss'] - rt[0] - F * r['episode']).mean()); new = False
        for thr in np.geomspace(.002, .9, 50):
            W = np.where(dead, 0, np.c_[np.full(len(qh), rt[0]), np.where(uh <= thr, rt[1:] + F * qh, 1e9)].argmin(1))
            un = U[i, W].mean(); ep = np.where(dead, 1, Q[i, W]).mean(); ls = (rt[W] + F * np.where(dead, 1, Q[i, W])).mean() + pc
            if un <= ALPHA and ep <= ALPHA and (best is None or ls < best[0]): best = (ls, plan, thr, un, ep); new = True
        if new: mods = GBR(**KW).fit(XX, q), GBC(**KW).fit(XX, u)
    return Plan(best[1], Decide(*mods, best[2], rt, kind)), best
