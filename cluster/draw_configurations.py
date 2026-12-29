"""Draws the configurations of test 3 independently of one another, from the ranges used before.
Run once, before the test; the result is configs/end_to_end_3.json."""
import json, os, random
rng = random.Random(20261229); C = {}; U = rng.uniform
for k in range(125): r = U(1.0, 1.7); C[f'A{k}'] = dict(ratio=r, demand=97. / r, rec=U(.10, .35), lim=U(.10, .30), spike=U(0, .4), Hold=0., Rows=3200, bconn=0)
for k in range(125): r, d = U(1.02, 1.60), U(55, 115); C[f'B{k}'] = dict(ratio=r, demand=d, rec=U(.10, .35), lim=U(.10, .30), spike=U(0, .4), Hold=1000 * 10 / (r * d) - 2.0, Rows=20, bconn=rng.choice([1, 2, 3]))
json.dump(C, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', 'end_to_end_3.json'), 'w'), indent=0)
