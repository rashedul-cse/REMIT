"""Runs withdrawal sets one at a time: python single_runs.py all_sets | pool_random | pool_crossed | calibration  [smoke]

A run is discarded and repeated if the service was slow in the three seconds before the withdrawal,
because the queue then came from the previous run."""
from testbed import *

name = sys.argv[1]; C = configs(name); rng = random.Random(1); os.makedirs(OUT, exist_ok=True); one = (1, 2, 4)
if name == 'all_sets': plan = [(k, W, r) for k in C for W in range(8) for r in range(4 if W else 1)]
elif name == 'calibration': plan = [(k, W, r) for k in C for W in (range(1, 8) if k[0] == 'A' else (3, 5, 6)) for r in range(2)]
else: plan = [(k, W, r) for k in C for W in (*one, 7) for r in range(3)]
app = lambda k: k[0] if k[0] in 'AB' else 'B'; num = lambda k: int(k.lstrip('AB')); names = {(app(k), num(k)): k for k in C}
idle = job(-1, 'B', 99, 0, 0, dict(demand=3, rec=0, lim=-5., spike=0, Rows=20, bconn=0), 1, Warm=1, Dur=2, Probe=1); rng.shuffle(plan); plan = plan[:10] if 'smoke' in sys.argv else plan; todo, good, cg = plan, [], cgroups()
for attempt in range(3):
    J = [job(i, app(k), num(k), W, r, C[k], 1000 + r + 100 * num(k)) for i, (k, W, r) in enumerate(todo)]; P = []
    for i in range(STACKS):
        p = start('driver', i, cg, stdout=open(f'{OUT}/{name}_{attempt}_{i}.jsonl', 'w')); p.stdin.write(''.join(json.dumps(x) + '\n' for j in J[i::STACKS] for x in (idle, j)).encode()); p.stdin.close(); P.append(p)
    for p in P: p.wait()
    R = [r for i in range(STACKS) for r in map(json.loads, open(f'{OUT}/{name}_{attempt}_{i}.jsonl')) if r['id'] >= 0]; bad = [r for r in R if max(r['med'][:3]) > 1]
    good += [r for r in R if max(r['med'][:3]) <= 1]; print(f'round {attempt}: {len(R)} runs, {len(bad)} repeated', flush=True); todo = [(names['AB'[r['app']], r['conf']], r['w'], r['rep']) for r in bad]
    if not todo: break
json.dump(good, open(f'{OUT}/{name}.json', 'w')); print(len(good), 'valid runs in', f'{OUT}/{name}.json')
