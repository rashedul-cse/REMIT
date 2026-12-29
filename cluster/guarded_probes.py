"""Guarded probes on the calibration configurations, exactly as a controller makes them: eight seconds
with a set withdrawn, everything restored at the first alarm, then eight seconds of settling. They
give the probability that a probe itself causes a failure.   python guarded_probes.py [smoke]"""
from testbed import *

def configurations():
    """The 24 service-A and 32 service-B configurations behind data/calibration_runs.csv."""
    a, b = configs('all_sets'), configs('calibration'); return {**{k: v for k, v in a.items() if k[0] == 'A'}, **b}
def probe(send, x):
    key, W, r = x; c = C[key]; S = phase_settings(key[0], c); n = int(key[1:]) + 1000 * 'AB'.index(key[0]); seed = 5_000_000 + 100 * n + 10 * W + r
    send(Cmd='begin', Rate=c['demand'], Spike=c['spike'], SpikeAt=999, Total=17, Warm=3, Seed=seed, Off=S[0][0], OffRetries=S[0][1])
    a = send(Cmd='phase', Cfg=S[W][0], Retries=S[W][1], Dur=8, Guard=True); b = send(Cmd='phase', Cfg=S[0][0], Retries=S[0][1], Dur=8, Guard=False); med = send(Cmd='end')['med']
    return dict(config=key, app=key[0], conf=int(key[1:]), W=W, rep=r, alarm=a['alarm'], on=round(a['on'], 3), cpu=a['cpu'] / CPU_LIMIT, pool=a['pool'], fail_live=int(a['failed'] or b['failed']), fail=int(slow_runs(med[3:19])[0] >= 5), warm_ok=int(max(med[:3]) <= 1), med=med)
if __name__ == '__main__':
    smoke = 'smoke' in sys.argv; os.makedirs(OUT, exist_ok=True); C = configurations(); L = [(k, W, r) for k in C for W in range(1, 8) for r in range(2)]; random.Random(5).shuffle(L); L = L[:15] if smoke else L
    print(len(C), 'configurations,', len(L), 'probes', flush=True); run_queue(L, probe, f"{OUT}/guarded_probes{'_smoke' if smoke else ''}.jsonl")
