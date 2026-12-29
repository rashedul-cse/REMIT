"""Analysis of the recorded cluster runs (cluster/data). Does not need a cluster."""
import json
from common import *
from scipy.stats import binom, binomtest
RAW = os.path.join(ROOT, 'cluster', 'data')
ci = lambda k, n: tuple(float(x) for x in clopper(np.array(k), np.array(n), .025))

# ---- first experiment: every withdrawal set, 24 configurations
K = pd.read_csv(f'{RAW}/runs_all_sets.csv'); K.to_csv(f'{RES}/cluster_runs.csv', index=False)
q = K[K.W > 0].groupby(['app', 'conf', 'W']).fail.sum().unstack(); one = (q[[1, 2, 4]] < 2).all(axis=1); I = q[one]; n = len(I); R = []
for nm, k in (('at least one of four runs failed', 1), ('at least two of four (used in the paper)', 2), ('all four failed', 4)):
    x = int((I[7] >= k).sum()); lo, hi = ci(x, n); R.append(dict(definition=nm, individually_safe=n, jointly_unsafe=x, share=x / n, lo=lo, hi=hi))
R = pd.DataFrame(R); R['single_runs_failed'] = int(I[[1, 2, 4]].sum().sum()); R.to_csv(f'{RES}/cluster_sensitivity.csv', index=False); log('\n' + R.round(3).to_string(index=False))

# ---- pool capacity varied separately from demand
P = pd.read_csv(f'{RAW}/runs_pool_rounds.csv'); q = P.groupby(['design', 'conf', 'W']).fail.mean().unstack(); m = P[P.W.isin([1, 2, 4])].groupby(['design', 'conf'])[['cpu', 'pool']].mean()
m['individually_safe'] = (q[[1, 2, 4]] < .5).all(axis=1); m['jointly_unsafe'] = m.individually_safe & (q[7] >= .5); m['ratio'] = P.groupby(['design', 'conf']).ratio.first(); m['demand'] = P.groupby(['design', 'conf']).demand.first(); m = m.reset_index(); m.to_csv(f'{RES}/cluster_pool_configurations.csv', index=False)
auc = lambda v, l: np.mean([(x > y) + .5 * (x == y) for x in v[l] for y in v[~l]]); R = []
for nm, d in (('random demand', m[m.design == 'random demand']), ('crossed demand', m[m.design == 'crossed demand']), ('both', m)):
    d = d[d.individually_safe].reset_index(drop=True); rg = np.random.default_rng(0); B = []
    for _ in range(4000):
        s = d.iloc[rg.integers(0, len(d), len(d))]
        if 0 < s.jointly_unsafe.sum() < len(s): B.append((auc(s.cpu.values, s.jointly_unsafe.values), auc(s['pool'].values, s.jointly_unsafe.values)))
    B = np.array(B); l = d.jointly_unsafe.values; o = dict(round=nm, configurations=len(d), jointly_unsafe=int(l.sum()), auc_cpu=auc(d.cpu.values, l), auc_pool=auc(d['pool'].values, l))
    for c, v in (('cpu', B[:, 0]), ('pool', B[:, 1]), ('difference', B[:, 1] - B[:, 0])): o[c + '_lo'], o[c + '_hi'] = np.quantile(v, [.025, .975])
    R.append(o)
pd.DataFrame(R).to_csv(f'{RES}/cluster_telemetry_auc.csv', index=False); log('\n' + pd.DataFrame(R).round(3).to_string(index=False))

# ---- end-to-end tests: controllers acting on the cluster
ORDER = ['REMIT', 'REMIT, individual probes', 'REMIT, processor load', 'REMIT, individual probes, processor load', 'Greedy value of inf.', 'Staged canary', 'Each alone, together', 'Feedback']
def onset(r):
    """Second in which the first run of five slow seconds was complete, counted from the final withdrawal."""
    run = 0
    for i, x in enumerate(r.med[3:]):
        run = run + 1 if x > 1 else 0
        if run == 5: return i - r.get('probing_s', 16 * r.probes)
    return np.nan
METR = ['loss', 'retention', 'probe_fee', 'alarm_cost', 'failure_cost', 'failed', 'probes', 'alarms', 'full']
def read(n):
    E = pd.DataFrame([json.loads(l) for l in open(f'{RAW}/test_episodes_{n}.jsonl')]); bad = int((E.warm_ok == 0).sum()); E = E[E.warm_ok == 1].copy(); E['onset'] = E.apply(onset, axis=1).where(E.controller != 'Feedback')
    E['alarm_cost'] = HARM * E.alarms; E['failure_cost'] = F * E.failed; E['loss'] = E.retention + E.probe_fee + E.alarm_cost + E.failure_cost; E['full'] = (E.final == 7).astype(int); return E, bad
def compare(E, order):
    """Means by controller. A configuration, not an episode, is the unit: every interval comes from the
    configurations, by resampling them or, for the number with a failure, from the binomial law."""
    S, D = [], []
    for a in 'AB':
        C = {c: d.groupby('config')[METR].mean() for c, d in E[E.app == a].groupby('controller')}; cf = C['REMIT'].index; I = np.random.default_rng(0).integers(0, len(cf), (10000, len(cf))); q = lambda v: np.quantile(v[I].mean(1), [.025, .975])
        for c in order:
            if c not in C: continue
            x = C[c].loc[cf]; e = E[(E.app == a) & (E.controller == c)]; (lo, hi), (fl, fh) = q(x.loss.values), q(x.failed.values); k = int((x.failed > 0).sum()); cl, ch = ci(k, len(x))
            S.append(dict(app=a, controller=c, episodes=len(e), configurations=len(cf), **x.mean().to_dict(), loss_lo=lo, loss_hi=hi, failures=int(e.failed.sum()), failed_lo=fl, failed_hi=fh, configurations_failed=k, configurations_lo=cl, configurations_hi=ch, after_20_s=int((e.onset >= 20).sum())))
            if c != 'REMIT':
                y = C['REMIT'].loc[cf]; d, g = (x.loss - y.loss).values, (x.failed - y.failed).values; (lo, hi), (gl, gh) = q(d), q(g)
                D.append(dict(app=a, controller=c, loss_minus_remit=d.mean(), lo=lo, hi=hi, configurations_worse=int((d > 0).sum()), configurations_better=int((d < 0).sum()), failed_minus_remit=g.mean(), failed_lo=gl, failed_hi=gh))
                if len(e) == len(cf):                    # one episode for each configuration: exact McNemar test on the pairs that differ
                    o, m = int((g == 1).sum()), int((g == -1).sum()); D[-1].update(only_this_failed=o, only_remit_failed=m, both_failed=int((x.failed.values * y.failed.values).sum()), neither_failed=int(((x.failed.values + y.failed.values) == 0).sum()), mcnemar_p=1. if o + m == 0 else float(binomtest(o, o + m).pvalue))
    return pd.DataFrame(S), pd.DataFrame(D)
def save(n, E, bad, order):
    E.drop(columns=['med', 'log']).to_csv(f'{RES}/cluster_test{n}_episodes.csv', index=False); G = E[E.config.str[1:].astype(int) < 24]; S, D = compare(G, order); S.to_csv(f'{RES}/cluster_test{n}_summary.csv', index=False); D.to_csv(f'{RES}/cluster_test{n}_paired.csv', index=False)
    log(f'test {n}: {len(E)} episodes, {bad} discarded for a queue left by the episode before\n' + S.round(3).to_string(index=False)); log('\n' + D.round(3).to_string(index=False))
for n in (1, 2): save(n, *read(n), ORDER)

# ---- probes and the failure outcome
Gd = pd.read_csv(f'{RAW}/guarded_probes.csv'); Gd['size'] = PC[Gd.W.values]
g = pd.concat([Gd.groupby(['app', 'size']).agg(probes=('fail', 'size'), alarms=('alarm', 'sum'), failures=('fail', 'sum'), seen_live=('fail_live', 'sum')).reset_index(), pd.DataFrame([dict(app='all', size=0, probes=len(Gd), alarms=Gd.alarm.sum(), failures=Gd.fail.sum(), seen_live=Gd.fail_live.sum())])]); g['both'] = [int((Gd.fail & Gd.fail_live).sum())] * len(g)
g.to_csv(f'{RES}/cluster_guarded_probes.csv', index=False); log('\n' + g.to_string(index=False))

# ---- test 3: the complete algorithm, one episode in each of 125 independent configurations
if os.path.exists(f'{RAW}/test_episodes_3.jsonl'):
    E, bad = read(3); save(3, E, bad, ORDER + ['Withdraw nothing']); R = []
    for a in 'AB':
        e = E[(E.app == a) & (E.controller == 'REMIT')]; k, m = int(e.failed.sum()), len(e); lo, hi = ci(k, m); p = float(binom.cdf(k, m, ALPHA)); L = e.loss.values; b = boot(L, 10000)
        R.append(dict(app=a, configurations=m, failures=k, share=k / m, lo=lo, hi=hi, p=p, certified=p <= .05, failed_in_probing=int(e.failed_in_probing.sum()), probe_failures_seen=int(e.probe_failure_seen.sum()), loss=L.mean(), loss_lo=b[0], loss_hi=b[1], retention=e.retention.mean(), probes=e.probes.mean()))
    R = pd.DataFrame(R); R.to_csv(f'{RES}/cluster_certificate.csv', index=False); log('\n' + R.round(4).to_string(index=False))
    e = E[E.controller == 'REMIT']; T = e.assign(capacity=pd.cut(e.ratio, [0, 1.1, 1.2, 1.3, 1.8], labels=['below 1.1', '1.1 to 1.2', '1.2 to 1.3', 'above 1.3'])).groupby(['app', 'capacity'], observed=True).agg(configurations=('failed', 'size'), failures=('failed', 'sum'), loss=('loss', 'mean')).reset_index(); T.to_csv(f'{RES}/cluster_failures_by_capacity.csv', index=False); log('\n' + T.to_string(index=False)); log(e[e.failed == 1][['config', 'ratio', 'final', 'probes', 'failed_in_probing', 'onset', 'longest_slow_s']].to_string(index=False))

    # the failure branch: demand tripled for three seconds during REMIT's first probe, rollback switched off
    X = pd.DataFrame([json.loads(l) for l in open(f'{RAW}/forced_failures.jsonl')]); X = X[(X.warm_ok == 1) & (X.probes > 0)]
    def slow(med):
        run = best = 0
        for m in med: run = run + 1 if m > 1 else 0; best = max(best, run)
        return best >= 5
    X['first_seen'] = [bool(l[0][2]) for l in X.log]; X['first_found'] = [slow(m[3:18]) for m in X.med]                     # seconds that had been judged when the verdict was given
    X['later'] = X.probes - 1; Z = X.groupby(['app', 'first_seen']).agg(configurations=('config', 'size'), found_afterwards=('first_found', 'sum'), later_probes=('later', 'sum'), withdrew_something=('final', lambda v: int((v > 0).sum())), failed=('failed', 'sum')).reset_index(); Z['failed_after_withdrawal'] = Z.failed.where(~Z.first_seen, 0); Z.to_csv(f'{RES}/cluster_forced_failures.csv', index=False); log('\n' + Z.to_string(index=False))

    # the live verdict of the recorded runs left out the last second of a settling phase: did a failure ever finish there?
    K = []
    for n, f in (('test 1', 'test_episodes_1'), ('test 2', 'test_episodes_2'), ('test 3', 'test_episodes_3'), ('forced failures', 'forced_failures')):
        k = tot = 0; probing = 0
        for e in map(json.loads, open(f'{RAW}/{f}.jsonl')):
            if not e['warm_ok'] or not e['probes']: continue
            tot += 1; run = 0; ends = []
            for i, m in enumerate(e['med'][3:3 + 16 * e['probes']]):
                run = run + 1 if m > 1 else 0
                if run == 5: ends.append(i)
            probing += bool(ends); k += any(i % 16 == 15 for i in ends)
        K.append(dict(runs=n, episodes_with_probes=tot, failed_while_probing=probing, completed_in_last_settling_second=k))
    K = pd.DataFrame(K); K.to_csv(f'{RES}/cluster_detection_boundary.csv', index=False); log('\n' + K.to_string(index=False))
