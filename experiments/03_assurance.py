"""Certification on independent scenarios, what happens with few scenarios, and behaviour under drift.

The error budget was fixed before the certification scenarios `cert2` were drawn: 0.01 for the share of
scenarios that pass the screen and 0.04 for the policy tests. The older sample `cert` is evaluated the same
way for comparison; it had been seen before the split was chosen, so nothing is certified from it."""
from common import *

ZS, ZP = .01, .04; GRID = (.01, .015, .02, .025, .03, .035, .04, .045, .05); POL = undump('policies'); ROWS, KEEP, MAIN, FEW = [], {}, [], []
for t, kind in SETTINGS:
    P, te = planner(t, kind); tw = load(t, 'test'); Ms = [P.solve(a, a)[0] for a in GRID]
    for sample in ('cert', 'cert2'):
        cw = load(t, sample); drawn = int(cw['drawn']); sel, stop, runs = None, False, []
        for a, M in zip(GRID, Ms):
            r = episode(TablePolicy(M, P, te), cw, COSTS[t], E=EPISODES, seed=8 if sample == 'cert' else 9); pv, lim = certificate_pvalue(r['unsafe'], r['episode'], drawn, ZS); runs.append((r['unsafe'], r['episode']))
            if pv <= ZP and not stop: sel = (a, M)
            else: stop = True
            ROWS.append(dict(sample=sample, service=NAMES[t], telemetry=kind, internal_limit=a, drawn=drawn, kept=len(r['unsafe']), kappa_lower=kappa_lower(len(r['unsafe']), drawn, ZS), label_limit=lim, unsafe=r['unsafe'].mean(), episode=r['episode'].mean(), p=pv, passed=not stop))
    M = sel[1] if sel else np.eye(P.H, 8 + P.nq) * 0
    if not sel: M[:, 0] = 1                                   # nothing certified: keep every intervention
    KEEP[t, kind] = (sel[0] if sel else None, M); r = episode(TablePolicy(M, P, te), tw, COSTS[t], E=EPISODES, seed=SEED); base = episode(TablePolicy(POL[t, kind, 'REMIT'], P, te), tw, COSTS[t], E=EPISODES, seed=SEED)
    d = r['loss'] - base['loss']; lo, hi = boot(d, 4000); MAIN.append(dict(service=NAMES[t], telemetry=kind, policy='REMIT, certified', internal_limit=sel[0] if sel else None, **summary(r), loss_difference=d.mean(), diff_lo=lo, diff_hi=hi, relative=d.mean() / base['loss'].mean()))
    log({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in MAIN[-1].items()})
    # how often is anything certified when fewer scenarios are drawn? Discarded draws are resampled too.
    rng = np.random.default_rng(4); U, E_ = (np.stack([x[i] for x in runs]) for i in (0, 1)); N0 = U.shape[1]
    for n in (50, 100, 200, 400, 800):
        pick = []
        for _ in range(1000):
            I = rng.integers(0, drawn, n); I = I[I < N0]; k = 0
            while k < len(GRID) and certificate_pvalue(U[k, I], E_[k, I], n, ZS)[0] <= ZP: k += 1
            pick.append(GRID[k - 1] if k else 0)
        FEW.append(dict(service=NAMES[t], telemetry=kind, drawn=n, share_abstaining=np.mean(np.array(pick) == 0), median_limit=np.median(pick)))
n = 1
while certificate_pvalue(np.zeros(n), np.zeros(n), n, ZS)[0] > ZP: n += 1
FEW.append(dict(service='any', telemetry='any', drawn=n, share_abstaining=np.nan, median_limit=np.nan)); log('fewest scenarios that can certify a policy never seen to fail', n)
pd.DataFrame(ROWS).to_csv(f'{RES}/certification.csv', index=False); pd.DataFrame(MAIN).to_csv(f'{RES}/certified_policies.csv', index=False); pd.DataFrame(FEW).to_csv(f'{RES}/certification_sample_size.csv', index=False); dump(KEEP, 'certified')
log('\n' + pd.DataFrame(ROWS).round(4).to_string(index=False)); log('\n' + pd.DataFrame(FEW).to_string(index=False))

SH = []
for t, kind in SETTINGS:
    P, te = planner(t, kind); sw = load(t, 'stress'); S = Planner(te.table(bank(sw['par'], 700 + t)), sw['q'], sw['unsafe'], COSTS[t]); Ms, _ = P.solve(extra=(S,))
    pols = {'REMIT': TablePolicy(POL[t, kind, 'REMIT'], P, te), 'REMIT, certified': TablePolicy(KEEP[t, kind][1], P, te), 'REMIT, stress-calibrated': TablePolicy(Ms, P, te), 'Learned predictor': POL[t, kind, 'Learned predictor']}
    for wn, bias in (('test', 0), ('dem10', 0), ('spike15', 0), ('spike20', 0), ('test', .05), ('test', .10)):
        for nm, p in pols.items():
            SH.append(dict(service=NAMES[t], telemetry=kind, world=wn if not bias else f'bias{bias}', policy=nm, **summary(episode(p, load(t, wn), COSTS[t], E=EPISODES, seed=6, bias=bias))))
    D = pd.DataFrame(SH); D.to_csv(f'{RES}/drift.csv', index=False); D = D[(D.service == NAMES[t]) & (D.telemetry == kind)]
    for m in ('unsafe', 'episode', 'loss'): log(NAMES[t], kind, m, '\n' + D.pivot(index='policy', columns='world', values=m).round(3).to_string())
