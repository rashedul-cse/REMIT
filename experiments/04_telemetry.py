"""When do joint probes pay? Loss with and without them, by telemetry and cost setting."""
from common import *

ROWS = []
for t in range(3):
    w, tw, bk = load(t, 'calib'), load(t, 'test'), probe_bank(t); s = ~w['unsafe']; one = s[:, 1] & s[:, 2] & s[:, 4]; safe, haz = one & s[:, 7], one & ~s[:, 7]
    for kind, lev in (('alarm', 1), ('cpu', 2), ('cpu', 4), ('pool', 2), ('pool', 4)):
        if kind == 'pool' and t != 1: continue
        te = Telemetry(kind, bk, lev); T = te.table(bk); p3 = np.einsum('ta,tb,tc->tabc', T[:, 0], T[:, 1], T[:, 2]); tv = .5 * np.abs(p3[safe].mean(0) - p3[haz].mean(0)).sum()
        for cn, c in (('main', COSTS[t]), ('equal', (10 / 3,) * 3), ('reversed', (2, 3, 5))):
            P = Planner(T, w['q'], w['unsafe'], c); L = [episode(TablePolicy(P.solve(banned=b)[0], P, te), tw, c, E=EPISODES, seed=SEED) for b in ((), SINGLE_BAN)]
            a, b = L[0]['loss'], L[1]['loss']; I = np.random.default_rng(0).integers(0, len(a), (4000, len(a))); rel = (b - a)[I].mean(1) / b[I].mean(1)
            ROWS.append(dict(service=NAMES[t], telemetry=f'{kind}{lev}', cost=cn, tv=tv, loss_any=a.mean(), loss_single=b.mean(), gain=(b - a).mean() / b.mean(), lo=np.quantile(rel, .025), hi=np.quantile(rel, .975), unsafe=L[0]['unsafe'].mean(), episode=L[0]['episode'].mean()))
        log(ROWS[-3])
pd.DataFrame(ROWS).to_csv(f'{RES}/telemetry.csv', index=False)

# what measuring the binding resource is worth in service B
a, b = (episode(TablePolicy(P.solve()[0], P, te), load(1, 'test'), COSTS[1], E=EPISODES, seed=SEED)['loss'] for P, te in (planner(1, k) for k in ('cpu', 'pool')))
I = np.random.default_rng(0).integers(0, len(a), (4000, len(a))); r = 1 - b[I].mean(1) / a[I].mean(1)
pd.DataFrame([dict(service='B', loss_cpu=a.mean(), loss_pool=b.mean(), reduction=1 - b.mean() / a.mean(), lo=np.quantile(r, .025), hi=np.quantile(r, .975))]).to_csv(f'{RES}/right_resource.csv', index=False)
