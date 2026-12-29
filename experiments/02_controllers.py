"""Every controller on held-out scenarios, with paired differences from REMIT."""
from common import *
from remit import learned

GRID = np.round(np.arange(.30, 1.0, .02), 2); ROWS, PER = [], {}; POL = {}
def add(t, tn, name, r, **k):
    ROWS.append(dict(service=NAMES[t], telemetry=tn, policy=name, **summary(r), **k)); PER[t, tn, name] = {m: r[m] for m in METRICS}

for t, kind in SETTINGS:
    cost = COSTS[t]; tw, w = load(t, 'test'), load(t, 'calib'); P, te = planner(t, kind)
    run = lambda pol, **k: episode(pol, tw, cost, E=EPISODES, seed=SEED, **k)
    M, inf = P.solve(); POL[t, kind, 'REMIT'] = M; add(t, kind, 'REMIT', run(TablePolicy(M, P, te)), model_loss=inf['loss'], model_episode=inf['ep'])
    add(t, kind, 'REMIT with rollback', run(TablePolicy(M, P, te), guard=True))
    M1, inf = P.solve(banned=SINGLE_BAN); add(t, kind, 'REMIT, individual probes', run(TablePolicy(M1, P, te)), model_loss=inf['loss'])
    cls = np.unique(w['unsafe'], axis=0, return_inverse=True)[1].ravel()
    for nm, k in (('Greedy value of inf.', dict(mode='voi')), ('Greedy inf. gain', dict(mode='info', classes=cls))):
        o = P.tune_greedy(**k)
        if o: add(t, kind, nm, run(TablePolicy(o[0], P, te)), model_loss=o[1]['loss'])
        else: log('infeasible', nm)
    m, i_ = P.open_loop(); add(t, kind, 'Optimal fixed plan', run(TablePolicy(m, P, te)), model_loss=i_['loss'], plan=str(i_['plan']))
    pol, b = learned.fit(w, cost, kind); POL[t, kind, 'Learned predictor'] = pol; add(t, kind, 'Learned predictor', run(pol), model_loss=b[0], plan=str(b[1]))
    for nm, mk in (('Staged canary', lambda x: Staged(cost, te, x)), ('Additive headroom', lambda x: Singles(cost, te, x)), ('Joint test first', lambda x: TopDown(cost, te, x))):
        b = tune(mk, w, cost, GRID)
        if b: add(t, kind, nm, run(mk(b[1])), threshold=b[1]); POL[t, kind, nm] = mk(b[1])
        else: log('infeasible', nm)
    # feedback is tuned on episode failure alone: it has no final selection to constrain
    c = [(r['episode'].mean(), r['loss'].mean(), x) for x in GRID for r in [feedback(w, cost, x, te)]]; ok = [z for z in c if z[0] <= ALPHA]
    bb = min(ok, key=lambda z: z[1]) if ok else min(c); add(t, kind, 'Feedback', feedback(tw, cost, bb[2], te, E=EPISODES), threshold=bb[2], feasible=bool(ok))
    add(t, kind, 'Each alone, together', run(Singles(cost))); add(t, kind, 'Withdraw all', run(Fixed(7))); add(t, kind, 'Retain all', run(Fixed(0)))
    rt = retention(cost); add(t, kind, 'Oracle', run(Fixed(np.repeat(np.where(tw['unsafe'], 1e9, rt + F * tw['q']).argmin(1), EPISODES))))
    D = pd.DataFrame(ROWS); D.to_csv(f'{RES}/controllers.csv', index=False); dump(POL, 'policies')
    D = D[(D.service == NAMES[t]) & (D.telemetry == kind)]; log(NAMES[t], kind, '\n' + D[['policy', 'loss', 'loss_lo', 'loss_hi', 'unsafe', 'unsafe_lo', 'unsafe_hi', 'final', 'probe', 'episode', 'full', 'threshold', 'plan']].round(3).to_string(index=False))

P_ = []
for (t, kind, nm), r in PER.items():
    if nm == 'REMIT': continue
    a = PER[t, kind, 'REMIT']; d = r['loss'] - a['loss']; I = np.random.default_rng(0).integers(0, len(d), (4000, len(d))); rel = d[I].mean(1) / a['loss'][I].mean(1); lo, hi = np.quantile(d[I].mean(1), [.025, .975])
    e = r['episode'] - a['episode']; el, eh = boot(e, 4000)
    P_.append(dict(service=NAMES[t], telemetry=kind, policy=nm, loss_difference=d.mean(), lo=lo, hi=hi, relative=d.mean() / a['loss'].mean(), rel_lo=np.quantile(rel, .025), rel_hi=np.quantile(rel, .975), episode_difference=e.mean(), ep_lo=el, ep_hi=eh))
pd.DataFrame(P_).to_csv(f'{RES}/paired_differences.csv', index=False); log('\n' + pd.DataFrame(P_).round(4).to_string(index=False))
