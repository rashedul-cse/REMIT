"""Planner, controllers and episode simulation for the REMIT experiments.

Everything here is a library: the numbered scripts in ../experiments run it.
"""
import ctypes, itertools, os, subprocess
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
from scipy.stats import beta as Be, binom

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(HERE, 'libsim.so')
if not os.path.exists(SO):
    subprocess.run(['gcc', '-O3', '-fopenmp', '-shared', '-fPIC', os.path.join(HERE, 'sim.c'), '-o', SO, '-lm'], check=True)
LIB = ctypes.CDLL(SO)
vp, dbl = ctypes.c_void_p, ctypes.c_double
ptr = lambda a: a.ctypes.data_as(vp)

# bit i of a set = intervention i withdrawn
PROBES = np.array([1, 2, 4, 3, 5, 6, 7])
PINDEX = np.array([0, 0, 1, 3, 2, 4, 5, 6])          # position of each set in PROBES
PC = np.array([bin(x).count('1') for x in range(8)])
SINGLE_BAN = (3, 4, 5, 6)                            # probe sets with more than one intervention
SR = 1 / 1200.                                       # spikes per second
HOR, WIN, DELAY, SETTLE, WARM = 1800, 120, 10, 120, 60
NPROBE = 3
TOTAL = NPROBE * (WIN + SETTLE) + HOR                # common horizon: the longest planned episode
F, KAP, HARM, TAU, ALPHA = 15., .25, 2., .05, .05
XI = .005                                            # chance that a truly unsafe set is labelled safe
COSTS = {0: (4, 5, 1), 1: (4, 4, 2), 2: (4, 5, 1)}


def retention(c):
    return np.array([sum(c[i] for i in range(3) if not (W >> i) & 1) for W in range(8)], float)


# ---------------------------------------------------------------- scenarios and safety labels
def sample(ty, n, rng, dem=1., spike=1.):
    U = rng.uniform; D = np.full(n, 1000.) * dem; big = np.full(n, 1e9); z = np.zeros(n)
    C = 1000 * U(.9, 1.8, n); rec = U(.10, .35, n); lim = U(.10, .30, n); R = U(.5, 2, n); s = U(0, .4, n) * spike
    P = big; rh = z; bf = z; ex = z
    if ty == 1:
        C = 1000 * U(1.6, 3.0, n); P = 1000 * U(1.0, 2.0, n); rh = U(.10, .35, n); bf = U(.10, .30, n); rec = U(.02, .08, n)
    if ty == 2: ex = U(.10, .50, n)
    return np.c_[D, C, rec, lim, R, s, P, rh, bf, ex, z, np.full(n, ty)]


def counts(par, W, base, k0, reps, T=HOR, sr=SR):
    out = np.zeros(len(W), np.int32); par = np.ascontiguousarray(par)
    W = np.ascontiguousarray(W, np.int32); base = np.ascontiguousarray(base, np.uint64)
    LIB.count_fail(len(W), ptr(par), ptr(W), ptr(base), int(k0), int(reps), int(T), dbl(sr), ptr(out)); return out


def clopper(k, n, tail):
    """Exact interval with error at most `tail` on each side."""
    return (np.where(k == 0, 0, np.nan_to_num(Be.ppf(tail, k, n - k + 1))),
            np.where(k == n, 1, np.nan_to_num(Be.ppf(1 - tail, k + 1, n - k), nan=1)))


STAGES = (100, 300, 1200, 3200)                      # cumulative 100, 400, 1600, 4800


def label(par, seed, stages=STAGES, xi=XI):
    """Adaptive labels. The error xi is split over the stages, so by the union bound a set with
    q > TAU is labelled safe with probability at most xi. Unresolved sets count as unsafe."""
    n = len(par); base = np.uint64(seed) * np.uint64(10**12) + np.arange(n, dtype=np.uint64) * np.uint64(100003)
    K, N, act = np.zeros((n, 8)), np.zeros((n, 8)), np.ones((n, 8), bool); safe = np.zeros((n, 8), bool)
    for r in stages:
        i, w = np.nonzero(act)
        if len(i) == 0: break
        K[i, w] += counts(par[i], w, base[i], int(N[i[0], w[0]]), r); N[i, w] += r
        lo, hi = clopper(K, N, xi / len(stages))
        safe |= act & (hi <= TAU); act &= (lo <= TAU) & (hi > TAU)
    return dict(q=K / N, N=N, unres=act, unsafe=~safe)


def world(ty, n, seed, dem=1., spike=1.):
    par = sample(ty, n, np.random.default_rng(seed), dem, spike); L = label(par, seed); keep = ~L['unsafe'][:, 0]
    return dict(par=par[keep], kept=keep.mean(), drawn=n, **{k: v[keep] for k, v in L.items()})


# ---------------------------------------------------------------- simulation
class Sim:
    """n independent runs whose queue, retries, autoscaler and violation counters persist."""
    def __init__(s, par, seeds, sr=SR):
        s.par = np.ascontiguousarray(par, float); s.n = len(par); s.sr = sr
        s.S = np.zeros(s.n * LIB.st_size(), np.uint8)
        LIB.start(s.n, ptr(s.par), ptr(np.ascontiguousarray(seeds, np.uint64)), dbl(sr), WARM, ptr(s.S))

    def probe(s, W, T=WIN, delay=DELAY, settle=SETTLE):
        a, f = np.zeros(s.n, np.uint8), np.zeros(s.n, np.uint8)
        c, p, o = (np.zeros(s.n, np.float32) for _ in range(3))
        LIB.probe(s.n, ptr(s.par), ptr(np.ascontiguousarray(W, np.int32)), ptr(s.S), dbl(s.sr), T, delay, settle,
                  ptr(a), ptr(f), ptr(c), ptr(p), ptr(o))
        s.on = o; return a.astype(bool), f.astype(bool), c, p

    def final(s, W, T=HOR, delay=-1):
        f, o = np.zeros(s.n, np.uint8), np.ones(s.n, np.float32); T = np.ascontiguousarray(np.broadcast_to(T, s.n), np.int32)
        LIB.final_(s.n, ptr(s.par), ptr(np.ascontiguousarray(W, np.int32)), ptr(s.S), dbl(s.sr), ptr(T), delay, ptr(f), ptr(o))
        return f.astype(bool), o


def bank(par, seed, reps=100, sr=SR):
    """Isolated guarded probes from a settled state: arrays scenario x 7 x reps."""
    n = len(par); out = []
    for j, Q in enumerate(PROBES):
        s = Sim(np.repeat(par, reps, 0), np.uint64(seed * 10**12 + j * 10**10) + np.arange(n * reps, dtype=np.uint64), sr)
        out.append([x.reshape(n, reps) for x in s.probe(np.full(n * reps, Q))])
    return [np.stack([o[k] for o in out], 1) for k in range(4)]


class Telemetry:
    """Maps a probe window to a finite outcome; last code = failure, the one before = alarm."""
    def __init__(s, kind, bk=None, levels=4, cuts=None):
        s.kind = kind; s.cuts = np.array([]) if cuts is None else np.asarray(cuts)
        if kind != 'alarm' and cuts is None:
            u = bk[2 if kind == 'cpu' else 3][~(bk[0] | bk[1])]; s.cuts = np.quantile(u, np.arange(1, levels) / levels)
        s.K = len(s.cuts) + 3
    def level(s, cpu, pool): return pool if s.kind == 'pool' else cpu
    def code(s, a, f, cpu, pool): return np.where(f, s.K - 1, np.where(a, s.K - 2, np.searchsorted(s.cuts, s.level(cpu, pool))))
    def table(s, bk, smooth=.5):
        c = s.code(*bk); p = np.stack([(c == k).sum(2) for k in range(s.K)], -1).astype(float)
        p[..., :-1] += smooth / (s.K - 1); return p / p.sum(-1, keepdims=True)


# ---------------------------------------------------------------- exact planner
class Planner:
    """Linear programme over outcome-count states; hidden states are calibration scenarios.

    common=True charges retention per unit of time over the horizon TOTAL and drops the
    separate probe fee, the accounting used to compare with feedback control."""
    def __init__(s, p, q, unsafe, cost, N=NPROBE, F_=F, common=False, times=(WIN, SETTLE, TOTAL, HOR)):
        s.p, s.q, s.uns, s.N, s.F, s.common = p, q, unsafe.astype(float), N, F_, common
        s.T, s.nq, s.K = p.shape; s.w = np.full(s.T, 1 / s.T); s.ret = retention(cost)
        win, settle, total, hor = times; alarm = HARM * p[..., -2:].sum(-1)
        if common:
            s.pc = ((s.ret[PROBES] * win + s.ret[0] * settle) / total)[None] + alarm
            left = np.array([total - n * (win + settle) for n in range(N + 1)])
            s.rem = left / total; s.qd = np.stack([1 - (1 - np.clip(q, 0, 1)) ** (l / hor) for l in left])
        else:
            s.pc = KAP * PC[PROBES][None] + alarm; s.rem = np.ones(N + 1); s.qd = np.stack([q] * (N + 1))
        s._states()

    def _states(s):
        s.index, s.states = {}, []; fail = lambda c: c % s.K == s.K - 1
        for n in range(s.N + 1):
            for c in itertools.combinations_with_replacement(range(s.nq * s.K), n):
                if sum(map(fail, c)) <= 1: s.index[c] = len(s.states); s.states.append(c)
        H = len(s.states); flat = s.p.reshape(s.T, -1); s.lik = np.ones((s.T, H)); s.failed = np.zeros(H, bool)
        s.depth = np.array([len(c) for c in s.states])
        for h, c in enumerate(s.states):
            if c: s.lik[:, h] = s.lik[:, s.index[c[:-1]]] * flat[:, c[-1]]; s.failed[h] = any(map(fail, c))
        s.inner = np.array([h for h, c in enumerate(s.states) if len(c) < s.N and not s.failed[h]])
        s.H = H; s.nT = H * 8; s.nV = s.nT + len(s.inner) * s.nq; s.pv = {h: s.nT + i * s.nq for i, h in enumerate(s.inner)}
        s.nxt = np.array([[[s.index[tuple(sorted(s.states[h] + (q * s.K + o,)))] for o in range(s.K)] for q in range(s.nq)] for h in s.inner])
        r = np.concatenate([np.repeat(np.arange(H), 8), np.repeat(s.inner, s.nq), s.nxt.ravel()])
        c = np.concatenate([np.arange(s.nT), np.arange(s.nT, s.nV), s.nT + np.repeat(np.arange(len(s.inner) * s.nq), s.K)])
        v = np.concatenate([np.ones(s.nV), -np.ones(s.nxt.size)])
        s.A = sp.csr_matrix((v, (r, c)), shape=(H, s.nV)); s.b = np.zeros(H); s.b[0] = 1

    def _coef(s, term, failv, probe=None):
        """term(d): scenario x set values at depth d; failv(d): value per set after a failed probe."""
        Wt = s.w[:, None] * s.lik; t = np.zeros((s.H, 8))
        for d in range(s.N + 1):
            m = s.depth == d; t[m] = Wt[:, m].T @ term(d); g = m & s.failed
            if failv is not None: t[g] = Wt[:, g].sum(0)[:, None] * failv(d)
        o = np.zeros(s.nV); o[:s.nT] = t.ravel()
        if probe is not None: o[s.nT:] = (Wt[:, s.inner].T @ probe).ravel()
        return o
    def loss_c(s): return s._coef(lambda d: s.ret * s.rem[d] + s.F * s.qd[d], lambda d: s.ret * s.rem[d] + s.F, s.pc)
    def episode_c(s): return s._coef(lambda d: s.qd[d], lambda d: np.ones(8))
    def unsafe_c(s): return s._coef(lambda d: s.uns, None)

    def solve(s, a_ep=ALPHA, a_un=ALPHA, banned=(), extra=()):
        """Least-loss policy; a_un=None drops the limit on unsafe selection. Returns None if infeasible."""
        ub = np.full(s.nV, np.inf)
        for q in banned: ub[s.nT + np.arange(len(s.inner)) * s.nq + q] = 0
        for W in range(1, 8): ub[np.nonzero(s.failed)[0] * 8 + W] = 0      # after a failed probe everything stays in place
        R, b = [], []
        for P in (s,) + tuple(extra):
            if a_ep is not None: R.append(P.episode_c()); b.append(a_ep)
            if a_un is not None: R.append(P.unsafe_c()); b.append(a_un)
        r = linprog(s.loss_c(), sp.csr_matrix(np.array(R)) if R else None, b or None, s.A, s.b, np.c_[np.zeros(s.nV), ub], method='highs')
        if r.status == 2: return None
        assert r.status == 0, r.message
        return s.table(r.x), dict(loss=r.fun, ep=float(s.episode_c() @ r.x), un=float(s.unsafe_c() @ r.x))

    def table(s, x):
        M = np.zeros((s.H, 8 + s.nq)); M[:, :8] = x[:s.nT].reshape(-1, 8); M[s.inner, 8:] = x[s.nT:].reshape(-1, s.nq)
        M = np.clip(M, 0, None); t = M.sum(1, keepdims=True); M = np.divide(M, t, out=np.zeros_like(M), where=t > 1e-11)
        M[t[:, 0] <= 1e-11, 0] = 1; return M

    def model_eval(s, M):
        """Exact value of a behavioural policy in the fitted model."""
        y = np.zeros((s.H, 8 + s.nq)); reach = np.zeros(s.H); reach[0] = 1; pos = {h: i for i, h in enumerate(s.inner)}
        for h in range(s.H):
            if reach[h] == 0: continue
            y[h] = reach[h] * M[h]
            if h in pos:
                for q in np.nonzero(y[h, 8:])[0]: np.add.at(reach, s.nxt[pos[h], q], y[h, 8 + q])
        x = np.concatenate([y[:, :8].ravel(), y[s.inner, 8:].ravel()])
        if not hasattr(s, '_c'): s._c = (s.loss_c(), s.episode_c(), s.unsafe_c())
        return dict(zip(('loss', 'ep', 'un'), (float(c @ x) for c in s._c)))

    # ---- baselines on the same states
    def greedy(s, lam, mode='voi', classes=None):
        """One-step value of information, or information gain; lam prices unsafe choices."""
        Lk = s.w[:, None] * s.lik; mass = Lk.sum(0); term = Lk.T @ (s.ret + s.F * s.q + lam * s.uns); best = term.min(1)
        M = np.zeros((s.H, 8 + s.nq)); M[np.arange(s.H), term.argmin(1)] = 1; M[s.failed] = 0; M[s.failed, 0] = 1
        val = best[s.nxt[..., :-1]].sum(-1) + (mass[s.nxt[..., -1]] * (s.ret[0] + s.F)) + Lk[:, s.inner].T @ s.pc
        if mode == 'voi': gain = best[s.inner][:, None] - val
        else:
            C = np.stack([(Lk * (classes == c)[:, None]).sum(0) for c in range(classes.max() + 1)])
            H_ = -(C * np.log(np.maximum(C, 1e-300) / np.maximum(mass, 1e-300))).sum(0); gain = H_[s.inner][:, None] - H_[s.nxt].sum(-1)
        go = gain.max(1) > 1e-12; i = s.inner[go]; M[i] = 0; M[i, 8 + gain[go].argmax(1)] = 1; return M
    def tune_greedy(s, a_ep=ALPHA, a_un=ALPHA, **k):
        out = None
        for lam in np.r_[0, np.geomspace(.5, 4000, 40)]:
            M = s.greedy(lam, **k); e = s.model_eval(M)
            if e['ep'] <= a_ep and e['un'] <= a_un and (out is None or e['loss'] < out[1]['loss']): out = (M, dict(e, lam=lam))
        return out
    def open_loop(s, a_ep=ALPHA, a_un=ALPHA):
        """Best non-adaptive probe plan with the optimal constrained decision."""
        best = None; L, E_, U = s.loss_c(), s.episode_c(), s.unsafe_c()
        for n in range(s.N + 1):
            for plan in itertools.combinations_with_replacement(range(s.nq), n):
                ub = np.zeros(s.nV)
                for h, c in enumerate(s.states):
                    if tuple(x // s.K for x in c) == plan[:len(c)]:
                        if s.failed[h]: ub[h * 8] = np.inf
                        elif len(c) == n: ub[h * 8:h * 8 + 8] = np.inf
                        elif h in s.pv: ub[s.pv[h] + plan[len(c)]] = np.inf
                keep = ub > 0; A = s.A[:, keep]; rows = np.asarray(abs(A).sum(1)).ravel() > 0
                r = linprog(L[keep], np.array([E_[keep], U[keep]]), [a_ep, a_un], A[rows], s.b[rows], (0, None), method='highs')
                if r.status == 0 and (best is None or r.fun < best[0]): x = np.zeros(s.nV); x[keep] = r.x; best = (r.fun, plan, x)
        return s.table(best[2]), dict(loss=best[0], plan=[int(PROBES[q]) for q in best[1]])


# ---------------------------------------------------------------- policies: action < 8 final set, >= 8 probe PROBES[a-8]
class TablePolicy:
    def __init__(s, M, pl, tel): s.M, s.pl, s.tel = np.cumsum(M, 1), pl, tel; s.M[:, -1] = 1
    def __call__(s, step, H, rng):
        n = H['n']
        if step == 0: s.h = np.zeros(n, int)
        else:
            Q, a, f, c, p = H['last']; on = Q >= 0; code = s.tel.code(a, f, c, p); q = PINDEX[np.maximum(Q, 0)]
            pos = -np.ones(s.pl.H, int); pos[s.pl.inner] = np.arange(len(s.pl.inner)); i = pos[s.h]
            ok = on & (i >= 0); s.h[ok] = s.pl.nxt[i[ok], q[ok], code[ok]]
        return (rng.random(n)[:, None] > s.M[s.h]).sum(1).clip(0, 7 + s.pl.nq)


ACT = np.array([0] + [8 + PINDEX[i] for i in range(1, 8)])


class Fixed:
    def __init__(s, W): s.W = W
    def __call__(s, step, H, rng): return np.broadcast_to(s.W, H['n']).copy()


class Singles:
    """Each alone, then the best set whose members all passed; tau = limit on additive load."""
    def __init__(s, cost, tel=None, tau=None): s.ret, s.tel, s.tau = retention(cost), tel, tau
    def __call__(s, step, H, rng):
        if step < 3: return np.full(H['n'], ACT[1 << step])
        ok = np.stack([~(h[1] | h[2]) for h in H['hist']], 1); feas = np.ones((H['n'], 8), bool)
        for W in range(1, 8):
            m = [(W >> i) & 1 for i in range(3)]; feas[:, W] = np.all([ok[:, i] | (m[i] == 0) for i in range(3)], 0)
            if s.tau is not None:
                u = np.stack([s.tel.level(h[3], h[4]) for h in H['hist']], 1); base = u.min(1)   # lowest reading stands in for the idle level
                feas[:, W] &= base + sum((u[:, i] - base) * m[i] for i in range(3)) <= s.tau
        return np.where(feas, s.ret, 1e9).argmin(1)


class Staged:
    """Progressive restoration, most valuable first."""
    def __init__(s, cost, tel=None, tau=None): s.order = np.argsort(-np.array(cost), kind='stable'); s.tel, s.tau = tel, tau
    def __call__(s, step, H, rng):
        n = H['n']
        if step == 0: s.cur = np.zeros(n, int)
        else:
            Q, a, f, c, p = H['last']; g = ~(a | f)
            if s.tau is not None: g &= s.tel.level(c, p) <= s.tau
            s.cur = np.where(g, s.cand, s.cur)
        if step >= 3: return s.cur
        s.cand = s.cur | (1 << s.order[step]); return ACT[s.cand]


class TopDown:
    """Knows which interventions share a resource: tests the most valuable set first, then smaller ones."""
    def __init__(s, cost, tel=None, tau=None): r = retention(cost); s.seq = sorted(range(1, 8), key=lambda W: r[W])[:3]; s.tel, s.tau = tel, tau
    def __call__(s, step, H, rng):
        n = H['n']
        if step == 0: s.W = np.full(n, -1)
        else:
            Q, a, f, c, p = H['last']; g = (Q >= 0) & ~(a | f)
            if s.tau is not None: g &= s.tel.level(c, p) <= s.tau
            s.W = np.where((s.W < 0) & g, Q, s.W)
        if step >= 3: return np.where(s.W < 0, 0, s.W)
        return np.where(s.W >= 0, s.W, ACT[s.seq[step]])


def episode(policy, wd, cost, E=20, seed=1, guard=False, bias=0., common=False):
    """Sequential simulation of n0 scenarios x E episodes; returns per-scenario means.

    common=True: every run lasts TOTAL seconds and retention is charged for the time each
    intervention was in place. guard=True: everything is restored 10 s after an alarm in the
    final phase as well."""
    rng = np.random.default_rng(seed); n0 = len(wd['par']); n = n0 * E; idx = np.repeat(np.arange(n0), E); ret = retention(cost)
    sim = Sim(wd['par'][idx], np.uint64(seed * 10**13) + np.arange(n, dtype=np.uint64))
    b = np.repeat(rng.normal(0, bias, n0), E) if bias else 0.
    W = np.full(n, -1); pcost, npb, tcost = np.zeros(n), np.zeros(n), np.zeros(n); pf = np.zeros(n, bool); H = dict(n=n, hist=[])
    for step in range(NPROBE + 1):
        a = policy(step, H, rng); open_ = W < 0; fin = open_ & (a < 8); W[fin] = a[fin]; go = open_ & (a >= 8)
        if not go.any(): break
        Q = np.where(go, PROBES[np.maximum(a, 8) - 8], -1); al, f, c, p = sim.probe(Q); on = sim.on; c, p = c * (1 + b), p * (1 + b)
        pcost[go] += HARM * (al | f)[go] + (0 if common else KAP * PC[Q[go]]); npb[go] += 1; pf |= f & go
        tcost[go] += (ret[Q] * on + ret[0] * (1 - on))[go] * WIN + ret[0] * SETTLE
        H['last'] = (Q, al, f, c, p); H['hist'].append(H['last'])
    W[W < 0] = 0; left = TOTAL - npb * (WIN + SETTLE) if common else HOR
    ff, on = sim.final(W, T=left, delay=DELAY if guard else -1); epi = pf | ff; keep = ret[W] * on + ret[0] * (1 - on)
    keep = (tcost + keep * left) / TOTAL if common else keep
    A = lambda x: np.asarray(x, float).reshape(n0, E).mean(1)
    return dict(loss=A(keep + HARM * (on < 1) + F * epi + pcost), unsafe=A(wd['unsafe'][idx, W]), final=A(ff), probe=A(pf), episode=A(epi),
                probes=A(npb), full=A(W == 7), W=W.reshape(n0, E))


def feedback(wd, cost, tau, tel, E=6, seed=5, common=False):
    """Brownout-style control: every two minutes restore the next item if load < tau, remove one on alarm.
    `unsafe` refers to the last configuration that actually ran."""
    n0 = len(wd['par']); n = n0 * E; sim = Sim(np.repeat(wd['par'], E, 0), np.uint64(seed * 10**13) + np.arange(n, dtype=np.uint64)); ret = retention(cost)
    order = np.argsort(-np.array(cost), kind='stable'); lad = np.cumsum([0] + [1 << i for i in order]); steps = (TOTAL if common else HOR) // WIN
    k = np.zeros(n, int); fail = np.zeros(n, bool); L, al_n = np.zeros(n), np.zeros(n)
    for t in range(steps):
        W = lad[k]; a, f, c, p = sim.probe(W, T=WIN, delay=DELAY, settle=0); on = sim.on
        fail |= f; L += (ret[W] * on + ret[0] * (1 - on)) / steps; al_n += a
        k = np.where(a, np.maximum(k - 1, 0), np.where(tel.level(c, p) < tau, np.minimum(k + 1, 3), k))
    A = lambda x: np.asarray(x, float).reshape(n0, E).mean(1)
    return dict(loss=A(L + F * fail + HARM * al_n), unsafe=A(wd['unsafe'][np.repeat(np.arange(n0), E), W]), final=A(fail), probe=A(0 * L), episode=A(fail),
                probes=A(0 * L), full=A(W == 7), W=W.reshape(n0, E))


def tune(make, wd, cost, grid, E=6, seed=77, a=ALPHA):
    best = None
    for t in grid:
        r = episode(make(t), wd, cost, E, seed)
        if r['unsafe'].mean() <= a and r['episode'].mean() <= a and (best is None or r['loss'].mean() < best[0]): best = (r['loss'].mean(), t)
    return best


# ---------------------------------------------------------------- statistics
METRICS = ('loss', 'unsafe', 'final', 'probe', 'episode', 'probes', 'full')


def boot(x, B=2000, seed=0):
    I = np.random.default_rng(seed).integers(0, len(x), (B, len(x))); return np.quantile(x[I].mean(1), [.025, .975])


def summary(r):
    o = {}
    for k in METRICS:
        o[k] = r[k].mean()
        if k in ('loss', 'unsafe', 'episode'): o[k + '_lo'], o[k + '_hi'] = boot(r[k])
    return o


def hb_pvalue(rhat, n, a):
    """Hoeffding-Bentkus p-value for the hypothesis that the mean of [0,1] variables exceeds a."""
    r = min(rhat, a); h = lambda x, y: (x * np.log(x / y) if x > 0 else 0) + (1 - x) * np.log((1 - x) / (1 - y))
    return float(min(np.exp(-n * h(r, a)), np.e * binom.cdf(np.ceil(n * rhat), n, a), 1.))


def kappa_lower(kept, drawn, zeta):
    """One-sided exact lower confidence bound on the share of scenarios that pass the screen."""
    return float(Be.ppf(zeta, kept, drawn - kept + 1)) if kept else 0.


def certificate_pvalue(unsafe, episode_failure, drawn, zeta_screen, alpha=ALPHA, xi=XI):
    """P-value for "the policy breaks a limit", from per-scenario means over the scenarios that passed the
    screen. The limit on sets labelled unsafe is alpha - xi / kappa_L, with kappa_L the lower bound on the
    share that passes. Compare with zeta_policy; the total error is at most zeta_screen + zeta_policy."""
    n = len(unsafe); k = kappa_lower(n, drawn, zeta_screen); a = alpha - xi / k if k > 0 else 0.
    return (1., a) if a <= 0 else (max(hb_pvalue(np.mean(unsafe), n, a), hb_pvalue(np.mean(episode_failure), n, alpha)), a)
