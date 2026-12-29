"""Paths, settings and scenario access shared by the numbered scripts."""
import os, pickle, sys, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
DATA, RES, FIG = (os.path.join(ROOT, d) for d in ('data', 'results', 'figures'))
for d in (DATA, RES, FIG): os.makedirs(d, exist_ok=True)
from remit.core import *

NAMES = 'ABC'
SETTINGS = ((0, 'cpu'), (1, 'cpu'), (1, 'pool'), (2, 'cpu'))
#        draws, seed offset, demand factor, spike factor
WORLDS = {'calib': (1500, 11, 1., 1.), 'cert': (1500, 12, 1., 1.), 'test': (2000, 13, 1., 1.), 'dem10': (800, 14, 1.1, 1.),
          'spike15': (800, 15, 1., 1.5), 'spike20': (800, 16, 1., 2.), 'stress': (1200, 17, 1., 1.5),
          'cert2': (1500, 18, 1., 1.)}      # drawn after the certificate's error split had been fixed
EPISODES, SEED = 20, 3
t0 = time.time()


def load(t, name):
    z = np.load(f'{DATA}/{NAMES[t]}_{name}.npz'); return {k: z[k] for k in z.files}
def probe_bank(t):
    f = f'{DATA}/{NAMES[t]}_bank.npz'
    if not os.path.exists(f): np.savez(f, *bank(load(t, 'calib')['par'], 500 + t))
    z = np.load(f); return [z[k] for k in z.files]
def planner(t, kind, levels=4, cost=None, bk=None, **k):
    bk = probe_bank(t) if bk is None else bk; w = load(t, 'calib'); te = Telemetry(kind, bk, levels)
    return Planner(te.table(bk), w['q'], w['unsafe'], COSTS[t] if cost is None else cost, **k), te
def dump(obj, name): pickle.dump(obj, open(f'{DATA}/{name}.pkl', 'wb'))
def undump(name): return pickle.load(open(f'{DATA}/{name}.pkl', 'rb'))
def log(*a): print(f'[{time.time() - t0:6.0f} s]', *a, flush=True)
