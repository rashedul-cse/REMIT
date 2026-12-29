"""Quick validation, about a minute: python check.py

Tests the simulator's failure counter, the planner and the recorded tables without rerunning the study."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from remit.core import *

ok = True
def test(name, passed, note=''):
    global ok; ok &= bool(passed); print(('pass  ' if passed else 'FAIL  ') + name + (f'  ({note})' if note else ''))

# 1. a violation that crosses from the probe window into settling counts as one failure
par = np.array([[1000, 1150, .25, .22, 1, .4, 1e9, 0, 0, 0, 0, 0]], float)
a, f, _, _ = Sim(par, np.array([693])).probe(np.array([2])); test('failure across the probe boundary is counted', f[0])

# 2. cutting a run into windows does not change whether it failed
rng = np.random.default_rng(1); P = np.concatenate([sample(t, 4000, rng) for t in range(3)]); n = len(P); W = rng.integers(0, 8, n); seeds = np.arange(n) + 10**6
whole, _ = Sim(P, seeds).final(W, T=1800); s = Sim(P, seeds); parts = np.zeros(n, bool)
for T in (7, 120, 53, 300, 29, 31, 660, 600): parts |= s.probe(W, T=T, delay=-1, settle=0)[1]
test('windows and one long run agree', (whole == parts).all(), f'{int(whole.sum())} failures in {n} runs')

# 3. labels: a set with failure probability just above the limit is rarely called safe
q = .0501; K = np.zeros(20000); N = 0; safe = np.zeros(20000, bool); act = np.ones(20000, bool)
for r in STAGES:
    K += rng.binomial(r, q, 20000) * act; N += r; hi = clopper(K, np.full(20000, N), XI / 4)[1]; lo = clopper(K, np.full(20000, N), XI / 4)[0]; safe |= act & (hi <= TAU); act &= (lo <= TAU) & (hi > TAU)
test('wrong safe labels stay below the allowance', safe.mean() <= XI, f'{safe.mean():.4f} against {XI}')

# 4. planner: limits hold, and the policy table reproduces the programme's value
w = world(0, 60, 1); bk = bank(w['par'], 2, reps=40); te = Telemetry('cpu', bk); pl = Planner(te.table(bk), w['q'], w['unsafe'], COSTS[0], N=2); M, i = pl.solve(); e = pl.model_eval(M)
test('limits hold in the fitted model', i['un'] <= ALPHA + 1e-7 and i['ep'] <= ALPHA + 1e-7, f"unsafe {i['un']:.4f}, episode {i['ep']:.4f}"); test('policy table matches the programme', abs(e['loss'] - i['loss']) < 1e-5)
r = episode(TablePolicy(M, pl, te), w, COSTS[0], E=5); test('sequential simulation runs', np.isfinite(r['loss']).all(), f"loss {r['loss'].mean():.2f}")

# 5. certificate: a lower bound on the retained share tightens the limit, and too little evidence means abstention
z = np.zeros(1403); hit = np.mean([kappa_lower(k, 300, .01) > .93 for k in rng.binomial(300, .93, 20000)]); test('retained share is overstated at most 1% of the time', hit <= .01, f'{hit:.4f}')
test('certificate uses the lower bound', certificate_pvalue(z, z, 1500, .01)[1] < ALPHA - XI / (1403 / 1500)); test('70 perfect scenarios certify nothing, 71 do', certificate_pvalue(np.zeros(70), np.zeros(70), 70, .01)[0] > .04 >= certificate_pvalue(np.zeros(71), np.zeros(71), 71, .01)[0]); test('no scenario kept: abstain', certificate_pvalue(np.zeros(0), np.zeros(0), 50, .01)[0] == 1)

# 6. cluster planner: a failure reported during a probe ends in withdrawing nothing
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cluster')); import plan as cp
bad = []; same = []; gp = pd.read_csv(os.path.join(os.path.dirname(cp.__file__), 'data', 'guarded_probes.csv')).groupby(['app', 'conf', 'W']).fail.mean().unstack()
for (a_, k_), s_ in cp.setups(guarded=True).items():
    same.append(np.allclose(s_.p[..., -1], gp.loc[a_].loc[s_.conf, PROBES].values)); pol = s_.controllers(full=False)[0]['REMIT']; one = lambda v: np.array([v])
    for Q in PROBES:
        pol.h = np.zeros(1, int); x = pol(1, dict(n=1, last=(one(Q), one(True), one(True), one(1.), one(1.))), np.random.default_rng(0)); bad.append(int(x[0]) != 0)
test('cluster planner: failure probability as measured, and everything is kept after a failure', all(same) and not any(bad))

# 7. recorded cluster runs give the numbers in the paper
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cluster', 'data'); d = pd.read_csv(f'{R}/runs_all_sets.csv'); x = d[d.W > 0].groupby(['app', 'conf', 'W']).fail.sum().unstack(); x = x[(x[[1, 2, 4]] < 2).all(axis=1)]
test('cluster: joint failures among individually safe configurations', [len(x)] + [int((x[7] >= k).sum()) for k in (1, 2, 4)] == [22, 8, 7, 5], '8, 7 and 5 of 22')
f = pd.read_json(f'{R}/forced_failures.jsonl', lines=True); p_ = f.probe_failure_seen == 1
test('cluster: provoked failures', [len(f), int(p_.sum()), int((f[p_].final == 0).sum()), int((f[~p_].final > 0).sum()), int(f[~p_].failed.sum())] == [56, 23, 23, 33, 14], '23 of 56 probes failed and nothing was withdrawn; 33 went on, 14 of them failed later')
sys.exit(0 if ok else 1)
