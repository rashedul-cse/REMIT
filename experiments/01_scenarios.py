"""Draw scenarios for the three services, label every set, and count interactions."""
from common import *

rows = []
for t in range(3):
    for name, (n, s, d, sk) in WORLDS.items():
        f = f'{DATA}/{NAMES[t]}_{name}.npz'
        if not os.path.exists(f): np.savez(f, **world(t, n, 1000 * (t + 1) + s, d, sk))
        w = load(t, name); rows.append(dict(service=NAMES[t], purpose=name, drawn=n, kept=len(w['par']), unresolved=int(w['unres'].sum()), unresolved_share=w['unres'].mean()))
        log(rows[-1])
pd.DataFrame(rows).to_csv(f'{RES}/scenarios.csv', index=False)

rows = []
for t in range(3):
    w = {k: np.concatenate([load(t, n)[k] for n in ('calib', 'cert', 'test')]) for k in ('q', 'unres', 'unsafe', 'N')}
    s = ~w['unsafe']; ind = s[:, 1] & s[:, 2] & s[:, 4]; j = ind & ~s[:, 7]; pairs = s[:, 3] & s[:, 5] & s[:, 6]; amb = w['unres'][:, [1, 2, 4, 7]].any(1)
    mono = np.all([s[:, b] <= s[:, a] for a in range(8) for b in range(8) if a & b == a], 0); lo, hi = clopper(np.array(j.sum()), np.array(ind.sum()), .025)
    rows.append(dict(service=NAMES[t], scenarios=len(s), individually_safe=ind.sum(), jointly_unsafe=j.sum(), rate=j.sum() / ind.sum(), lo=float(lo), hi=float(hi),
                     only_triple=(j & pairs).sum(), rate_resolved=(j & ~amb).sum() / (ind & ~amb).sum(), non_monotone=1 - mono.mean(),
                     pair_only=(ind & s[:, 7] & ~pairs).sum() / len(s), all_safe=(ind & s[:, 7] & pairs).sum() / len(s), single_unsafe=(~ind).sum() / len(s)))
pd.DataFrame(rows).to_csv(f'{RES}/interactions.csv', index=False); log('\n' + pd.DataFrame(rows).round(4).to_string())

# independent check of the labels: 20,000 fresh runs for every set labelled safe with an estimate above 0.03
rows = []
for t in range(3):
    w = load(t, 'test'); i, W = np.nonzero(~w['unsafe'] & (w['q'] > .03)); n = 20000
    k = counts(w['par'][i], W, np.uint64(9 * 10**15 + t * 10**13) + np.arange(len(i), dtype=np.uint64) * np.uint64(100003), 0, n)
    lo, _ = clopper(k, np.full(len(k), n), .005); safe = int((~w['unsafe']).sum())
    rows.append(dict(service=NAMES[t], sets_labelled_safe=safe, rechecked=len(i), estimate_above_limit=int((k / n > TAU).sum()), clearly_above_limit=int((lo > TAU).sum()), highest=(k / n).max() if len(k) else np.nan))
    log(rows[-1])
pd.DataFrame(rows).to_csv(f'{RES}/label_check.csv', index=False)
