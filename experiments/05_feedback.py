"""REMIT and feedback control under the same constraint, horizon and accounting.

Every run lasts 42 minutes. Retention is charged for the time each intervention is in place,
every alarm that triggers a rollback costs the same, and only episode failure is limited."""
from common import *

GRID = np.round(np.arange(.30, 1.0, .02), 2); ROWS, PAIR = [], []
for t, kind in SETTINGS:
    cost = COSTS[t]; w, tw = load(t, 'calib'), load(t, 'test'); P, te = planner(t, kind, common=True); out = {}
    for nm, au in (('REMIT, both limits', ALPHA), ('REMIT, episode limit only', None)):
        M, inf = P.solve(a_un=au); pol = TablePolicy(M, P, te); out[nm] = episode(pol, tw, cost, E=EPISODES, seed=SEED, common=True); out[nm + ', rollback'] = episode(pol, tw, cost, E=EPISODES, seed=SEED, common=True, guard=True)
    # with rollback the episode limit has slack, so the internal limit is tuned on calibration scenarios to use it
    best = None
    for a in (.05, .1, .15, .2, .3, .4, .5, .6, .8, 1.):
        M, inf = P.solve(a_ep=a, a_un=None); r = episode(TablePolicy(M, P, te), w, cost, E=6, seed=77, common=True, guard=True)
        if r['episode'].mean() <= ALPHA and (best is None or r['loss'].mean() < best[0]): best = (r['loss'].mean(), a, M)
    out['REMIT, tuned for rollback'] = episode(TablePolicy(best[2], P, te), tw, cost, E=EPISODES, seed=SEED, common=True, guard=True)
    c = [(r['episode'].mean(), r['loss'].mean(), x) for x in GRID for r in [feedback(w, cost, x, te, common=True)]]; ok = [z for z in c if z[0] <= ALPHA]; bb = min(ok, key=lambda z: z[1]) if ok else min(c)
    out['Feedback'] = feedback(tw, cost, bb[2], te, E=EPISODES, common=True)
    for nm, r in out.items():
        ROWS.append(dict(service=NAMES[t], telemetry=kind, policy=nm, **summary(r), tuned=best[1] if 'tuned' in nm else bb[2] if nm == 'Feedback' else None))
        if nm != 'Feedback': d = out['Feedback']['loss'] - r['loss']; lo, hi = boot(d, 4000); PAIR.append(dict(service=NAMES[t], telemetry=kind, against=nm, feedback_minus=d.mean(), lo=lo, hi=hi))
    D = pd.DataFrame(ROWS); log('\n' + D[(D.service == NAMES[t]) & (D.telemetry == kind)][['service', 'telemetry', 'policy', 'loss', 'loss_lo', 'loss_hi', 'unsafe', 'final', 'probe', 'episode', 'full', 'tuned']].round(3).to_string(index=False))
pd.DataFrame(ROWS).to_csv(f'{RES}/feedback_common.csv', index=False); pd.DataFrame(PAIR).to_csv(f'{RES}/feedback_paired.csv', index=False); log('\n' + pd.DataFrame(PAIR).round(3).to_string(index=False))

# How good is the extrapolation 1 - (1 - q) ** (T / 1800) that the planner uses for longer exposures?
R = []
for t in range(3):
    w = load(t, 'test'); rng = np.random.default_rng(1); i, W = np.nonzero((w['q'] > .002) & (w['q'] < .98)); s = rng.permutation(len(i))[:1500]; i, W = i[s], W[s]; n = 2000
    b = np.uint64(8 * 10**15 + t * 10**13) + np.arange(len(i), dtype=np.uint64) * np.uint64(100003); q0 = counts(w['par'][i], W, b, 0, n) / n
    for T in (2040, 2280, 2520):
        q1 = counts(w['par'][i], W, b + np.uint64(5 * 10**14), 0, n, T=T) / n; e = 1 - (1 - q0) ** (T / HOR); near = q0 < .1
        R.append(dict(service=NAMES[t], seconds=T, sets=len(i), mean_simulated=q1.mean(), mean_extrapolated=e.mean(), mean_abs_error=np.abs(q1 - e).mean(), sets_below_10pc=int(near.sum()), simulated_below_10pc=q1[near].mean(), extrapolated_below_10pc=e[near].mean(), worst_underestimate=(q1 - e).max()))
pd.DataFrame(R).to_csv(f'{RES}/exposure_check.csv', index=False); log('\n' + pd.DataFrame(R).round(4).to_string(index=False))
