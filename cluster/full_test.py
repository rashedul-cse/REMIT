"""Test 3: the complete algorithm on the cluster, with the probe-failure branch.

    python full_test.py [smoke | forced]

Fixed before the first run:
- 125 configurations per service, drawn independently (draw_configurations.py), one episode each.
- REMIT is run on all 125. An exact binomial test at level 0.05 asks whether its episode failure
  probability is below 0.05; it passes with at most two failures in 125. If it does not pass, the
  complete algorithm withdraws nothing.
- Every other controller, and withdrawing nothing, is run on the first 24 configurations of a service.
The driver judges the latency record at the end of each phase, and a second can be judged one second after
it has ended. A controller gets the verdict on a probe after the settling phase, before its next action. If
the probe failed it keeps every intervention, as in the planner.

HOLD = True keeps everything in place for one more second after settling, so that the verdict includes the
last second of that phase. The recorded runs were made without it (HOLD = False): there a failure completed
in exactly that second would have been reported one action late. No recorded episode of test 3 and no forced
failure is such a case. test_detection.py covers it.

`forced` checks that branch by causing failures: on the 56 calibration configurations demand triples for
three seconds, one second into the first probe that REMIT chooses, with the rollback on alarm switched off."""
import copy
from testbed import *
from plan import *

HOLD = True
STEP = 17 if HOLD else 16          # seconds taken by a probe and its settling phase

def one_episode(send, x):
    key, nm = x; c = C[key]; app = key[0]; S = phase_settings(app, c); ret = retention(COST[app]); pol, tel, kind = B[app, nm]; seed = 3_000_000 + 1000 * 'AB'.index(app) + int(key[1:]); g = np.random.default_rng(seed)
    send(Cmd='begin', Rate=c['demand'], Spike=2. if FORCED else c['spike'], SpikeAt=1 if FORCED else 58 if isinstance(pol, tuple) else 999, Total=68 if isinstance(pol, tuple) else 80, Warm=3, Seed=seed, Off=S[0][0], OffRetries=S[0][1]); ph = lambda W, **k: send(Cmd='phase', Cfg=S[W][0], Retries=S[W][1], **k)
    log, W, probes, fee, alarms, pf = [], 0, 0, 0., 0, False
    if isinstance(pol, tuple):                                 # feedback control: nine steps, 68 seconds
        order = np.argsort(-np.array(COST[app]), kind='stable'); lad = np.cumsum([0] + [1 << int(k) for k in order]); k = 0; kept = []
        for t in range(9):
            W = int(lad[k]); d = 8 if t < 8 else 4; r = ph(W, Dur=8 if t < 8 else -1, Guard=True); kept.append((ret[W] * min(r['on'], d) + ret[0] * max(d - r['on'], 0), d)); alarms += r['alarm']; v = r[kind] / (CPU_LIMIT if kind == 'cpu' else 1); log.append((W, r['alarm'], round(v, 4)))
            if t < 8: k = max(k - 1, 0) if r['alarm'] else min(k + 1, 3) if v < pol[1] else k
        keep = sum(x for x, _ in kept[-3:]) / 20
    else:
        pol = copy.deepcopy(pol); H = dict(n=1, hist=[])
        for step in range(NPROBE + 1):
            a = int(pol(step, H, g)[0]); forced = FORCED and step == 0
            if a < 8: W = a; break
            Q = int(PROBES[a - 8]); r = ph(Q, Dur=8, Guard=not forced); z = ph(0, Dur=8, Guard=False, Hold=HOLD); f = bool(r['failed'] or z['failed']); pf |= f; probes += 1; fee += KAP * PC[Q]; alarms += r['alarm'] or f
            H['last'] = tuple(np.array([v]) for v in (Q, bool(r['alarm']), f, r['cpu'] / CPU_LIMIT, r['pool'])); H['hist'].append(H['last']); log.append((Q, r['alarm'], int(f), round(r['cpu'] / CPU_LIMIT, 4), round(r['pool'], 4)))
        ph(W, Dur=20, Guard=False, Last=True); keep = ret[W]
    med = send(Cmd='end')['med']; best, first = slow_runs(med[3:])
    return dict(config=key, app=app, controller=nm, telemetry=kind, seed=seed, ratio=c['ratio'], final=W, retention=float(keep), probe_fee=fee, alarms=int(alarms), probes=probes, probe_failure_seen=int(pf), failed_in_probing=int(probes > 0 and first is not None and first < STEP * probes), probing_s=STEP * probes, longest_slow_s=best, failed=int(best >= 5), warm_ok=int(max(med[:3]) <= 1), log=log, med=med)
def controllers():
    B = {}; P = {}
    for (a, k), s in setups(guarded=True).items():
        c, i = s.controllers(full=(a, k) != ('B', 'cpu')); P[f'{a} {k}'] = {n: {y: float(z) for y, z in v.items()} for n, v in i.items()}
        for nm, p in c.items():
            if nm == 'REMIT, individual probes' and abs(i[nm]['loss'] - i['REMIT']['loss']) < 1e-6: print(a, k, 'joint probes gain nothing in planning: one run for both'); continue
            if (a, k) == ('B', 'cpu') and nm != 'REMIT': continue
            B[a, nm + (', processor load' if (a, k) == ('B', 'cpu') else '')] = (p, s.tel, k)
        if (a, k) != ('B', 'cpu'): B[a, 'Withdraw nothing'] = (Fixed(0), s.tel, k)
    return B, P
if __name__ == '__main__':
    smoke = 'smoke' in sys.argv; FORCED = 'forced' in sys.argv; os.makedirs(OUT, exist_ok=True); C = configs('end_to_end_3'); B, P = controllers()
    if FORCED:
        import guarded_probes; C = guarded_probes.configurations(); run_queue([(k, 'REMIT') for k in C], one_episode, f'{OUT}/forced_failures.jsonl'); sys.exit()
    json.dump(P, open(f'{OUT}/plan_3.json', 'w'), indent=1)
    L = [(k, nm) for k in C for (a, nm) in B if a == k[0] and (nm == 'REMIT' or int(k[1:]) < 24)]; random.Random(3).shuffle(L); L = L[:20] if smoke else L
    print(sorted(B), len(L), 'episodes', flush=True); run_queue(L, one_episode, f"{OUT}/{'smoke_3' if smoke else 'test_episodes_3'}.jsonl")
