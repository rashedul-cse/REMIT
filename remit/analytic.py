"""REMIT decision core: optimal risk-constrained withdrawal with adaptive probing.

Policies are solved exactly as linear programmes over count-vector information
states.  Probes are conditionally independent given the latent state, so all
orderings of the same outcome counts share one likelihood and can be merged.
"""
import itertools
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def subsets(m):
    return [frozenset(c) for r in range(m + 1) for c in itertools.combinations(range(m), r)]


class Problem:
    """p[t,q,o]: outcome law of probe q in latent state t; w: nominal prior;
    loss[t,a], unsafe[t,a]: terminal loss and recurrence indicator;
    pcost[t,q]: expected cost of a probe; cls[t]: class label for robustness."""

    def __init__(self, p, w, loss, unsafe, pcost, N, cls=None):
        self.p, self.w = np.asarray(p, float), np.asarray(w, float)
        self.loss, self.unsafe, self.pcost = map(lambda x: np.asarray(x, float), (loss, unsafe, pcost))
        self.N = N
        T, self.nq, self.no = self.p.shape
        self.na = self.loss.shape[1]
        self.cls = np.arange(T) if cls is None else np.asarray(cls)
        self.nc = self.cls.max() + 1
        self._states()

    def _states(self):
        cells = self.nq * self.no
        self.states, self.index = [], {}
        for n in range(self.N + 1):
            for c in itertools.combinations_with_replacement(range(cells), n):
                self.index[c] = len(self.states)
                self.states.append(c)
        H = len(self.states)
        lik = np.ones((len(self.w), H))
        flat = self.p.reshape(len(self.w), cells)
        for h, c in enumerate(self.states):
            if c:
                lik[:, h] = lik[:, self.index[c[:-1]]] * flat[:, c[-1]]
        self.lik = lik
        # variables: (h,a) terminal for all h; (h,q) for depth<N
        inner = [h for h, c in enumerate(self.states) if len(c) < self.N]
        self.nT = H * self.na
        self.inner = inner
        self.nV = self.nT + len(inner) * self.nq
        self.pvar = {h: self.nT + i * self.nq for i, h in enumerate(inner)}
        r, c_, v = [], [], []
        for h, c in enumerate(self.states):
            for a in range(self.na):
                r.append(h); c_.append(h * self.na + a); v.append(1.0)
            if h in self.pvar:
                for q in range(self.nq):
                    r.append(h); c_.append(self.pvar[h] + q); v.append(1.0)
            for cell in set(c):
                l = list(c); l.remove(cell)
                r.append(h); c_.append(self.pvar[self.index[tuple(l)]] + cell // self.no); v.append(-1.0)
        self.Aeq = sp.csr_matrix((v, (r, c_)), shape=(H, self.nV))
        self.beq = np.zeros(H); self.beq[0] = 1.0

    def coef(self, weights, term, probe):
        """Linear form of E_weights[terminal quantity + probe quantity]."""
        W = weights[:, None] * self.lik
        out = np.zeros(self.nV)
        out[:self.nT] = (W.T @ term).ravel()
        if probe is not None:
            out[self.nT:] = (W[:, self.inner].T @ probe).ravel()
        return out

    def risk_rows(self):
        """Row c gives the conditional recurrence probability r_c(policy)."""
        rows, mass = [], []
        for c in range(self.nc):
            wc = np.where(self.cls == c, self.w, 0.0); mass.append(wc.sum())
            rows.append(self.coef(wc / wc.sum(), self.unsafe, None))
        return np.array(rows), np.array(mass)

    def solve(self, alpha, rho=0.0, mode="tv", banned=(), objective=None, max_probes=None):
        """mode: 'tv' (sup over TV ball radius rho around class mix) or
        'state' (every class separately)."""
        cost = self.coef(self.w, self.loss, self.pcost) if objective is None else objective
        R, mass = self.risk_rows()
        ub = np.full(self.nV, np.inf)
        for h, s in self.pvar.items():
            for q in banned: ub[s + q] = 0.0
            if max_probes is not None and len(self.states[h]) >= max_probes:
                ub[s:s + self.nq] = 0.0
        nv, C = self.nV, self.nc
        if mode == "state":
            Aub, bub, extra = sp.csr_matrix(R), np.full(C, alpha), 0
        elif rho == 0:
            Aub, bub, extra = sp.csr_matrix(mass @ R), np.array([alpha]), 0
        else:  # dual of max_{TV(P,mass)<=rho} P.r : vars mu(free), kappa>=0, s>=0
            extra = 2 + C
            top = sp.hstack([sp.csr_matrix(mass @ R), sp.csr_matrix(np.r_[0.0, rho, mass])])
            a = sp.hstack([sp.csr_matrix(R), sp.csr_matrix(-np.ones((C, 2))), sp.csr_matrix((C, C))])
            b = sp.hstack([sp.csr_matrix(-R), sp.csr_matrix(np.c_[np.ones(C), np.zeros(C)]), -sp.eye(C)])
            Aub = sp.vstack([top, a, b]).tocsr(); bub = np.r_[alpha, np.zeros(2 * C)]
        bounds = np.c_[np.zeros(nv + extra), np.r_[ub, np.full(extra, np.inf)]]
        if extra: bounds[nv, 0] = -np.inf
        Aeq = sp.hstack([self.Aeq, sp.csr_matrix((self.Aeq.shape[0], extra))]) if extra else self.Aeq
        res = linprog(np.r_[cost, np.zeros(extra)], Aub, bub, Aeq, self.beq, bounds, method="highs")
        assert res.status == 0, res.message
        return res.x[:nv]

    def evaluate(self, y, p=None, w=None):
        """Exact loss, per-class risk, action law of policy y, under other laws if given."""
        o = self
        if p is not None:
            o = Problem.__new__(Problem); o.__dict__.update(self.__dict__); o.p = np.asarray(p, float)
            flat = o.p.reshape(o.p.shape[0], -1); lik = np.ones((flat.shape[0], len(o.states)))
            for h, c in enumerate(o.states):
                if c: lik[:, h] = lik[:, o.index[c[:-1]]] * flat[:, c[-1]]
            o.lik = lik
        w = self.w if w is None else w
        act = o.lik @ y[:o.nT].reshape(-1, o.na)                 # P(final action | latent)
        pr = o.lik[:, o.inner] @ y[o.nT:].reshape(-1, o.nq)      # E[# of probe q | latent]
        r = (act * o.unsafe).sum(1)
        L = (act * o.loss).sum(1) + (pr * o.pcost).sum(1)
        return dict(loss=float(w @ L), risk=float(w @ r), r=r, L=L, act=act, probes=pr)

    def policy(self, y):
        """Behavioural strategy: state -> probabilities over [actions, probes]."""
        T = y[:self.nT].reshape(-1, self.na)
        Q = np.zeros((len(self.states), self.nq)); Q[self.inner] = y[self.nT:].reshape(-1, self.nq)
        M = np.clip(np.c_[T, Q], 0, None); s = M.sum(1, keepdims=True)
        out = np.divide(M, s, out=np.zeros_like(M), where=s > 1e-12)
        out[s[:, 0] <= 1e-12, 0] = 1.0                           # unreachable -> retain all
        return out


def worst_tv(r, phat, rho):
    """max P.r over TV(P, phat) <= rho (move mass from smallest r to the largest)."""
    r, phat = np.asarray(r, float), np.asarray(phat, float).copy()
    val, left = float(phat @ r), rho
    for i in np.argsort(r):
        d = min(left, phat[i]); val += d * (r.max() - r[i]); left -= d
        if left <= 0: break
    return val


def two_intervention_model(eps, prior, c=(5., 5.), F=40., kappa=0.25, h=2.0, N=4, gamma=None):
    """States: all safe; joint hazard; only 1; only 2; none. Probes {1},{2},{1,2}."""
    acts = subsets(2); probes = acts[1:]
    f = frozenset
    fam = [{f(), f([0]), f([1]), f([0, 1])}, {f(), f([0]), f([1])}, {f(), f([0])}, {f(), f([1])}, {f()}]
    g = eps if gamma is None else gamma
    unsafe = np.array([[a not in s for a in acts] for s in fam], float)
    loss = np.array([[sum(c[i] for i in range(2) if i not in a) for a in acts]] * 5) + F * unsafe
    pas = np.array([[(1 - g) if q in s else eps for q in probes] for s in fam])
    p = np.stack([pas, 1 - pas], -1)
    pcost = np.array([[kappa * len(q) + h * (q not in s) for q in probes] for s in fam])
    return Problem(p, np.asarray(prior, float), loss, unsafe, pcost, N)
