"""All result figures, drawn with plain Matplotlib from the tables in results/."""
from common import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.colors as mc

BL, OR, GR, GY, RD = '#1F5FA8', '#D9822B', '#2E8B77', '#7A7A7A', '#B3324C'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 8, 'axes.titlelocation': 'left', 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'sans-serif'})
save = globals().get('save_hook') or (lambda f, n: (f.savefig(f'{FIG}/{n}.png'), plt.close(f)))
rd = lambda n: pd.read_csv(f'{RES}/{n}.csv')
def letter(ax, l, dx=-.18, dy=1.03): ax.text(dx, dy, l, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
SET = [('A', 'cpu', 'A, processor load'), ('B', 'cpu', 'B, processor load'), ('B', 'pool', 'B, pool occupancy'), ('C', 'cpu', 'C, processor load')]


def fig_limits():
    E2, T = rd('analytic_frontier'), rd('sequential_test'); T = T[np.isclose(T.err, .10)]
    f, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.8), layout='constrained')
    for e, c, mk in ((.05, BL, 'o'), (.10, OR, 's'), (.20, GR, '^')):
        d = E2[np.isclose(E2.eps, e) & (E2.probes == 'any')]; a.plot(d.N, d.max_restore, color=c, marker=mk, ms=4, lw=1.5, label=f'Joint probes, error {e:.2f}')
    d = E2[np.isclose(E2.eps, .10) & (E2.probes == 'individual')]; a.plot(d.N, d.max_restore, color=RD, marker='x', ms=5, lw=1.8, ls='--', label='Individual probes, any error')
    a.set(xlabel='Probes allowed', ylabel='Best full-restoration probability\nwhen all is safe', ylim=(-.03, 1.05), xticks=range(9)); a.legend(loc='center right', bbox_to_anchor=(1, .40))
    x = np.arange(3); b.bar(x - .2, T.allpass_restore, .38, color='white', edgecolor=GY, hatch='///', label='Fixed repeats, all must pass'); b.bar(x + .2, T.seq_restore, .38, color=BL, label='Sequential covering test')
    for i, (p, q, u, v) in enumerate(zip(T.allpass_restore, T.seq_restore, T.allpass_probes, T.seq_probes)):
        b.text(i - .2, p + .02, f'{int(u)}', ha='center', fontsize=7); b.text(i + .2, q + .02, f'{v:.0f}' if v >= 10 else f'{v:.1f}', ha='center', fontsize=7)
    b.axhline(.9, color='black', ls='--', lw=1); b.set(xticks=x, ylim=(0, 1.42), yticks=[0, .25, .5, .75, 1], xlabel='Interventions per probe (of 8)', ylabel='Probability of restoring a safe system'); b.set_xticklabels([2, 4, 8]); b.legend(loc='upper left')
    letter(a, 'a', -.2); letter(b, 'b', -.21, 1.05); save(f, 'fig2_limits')


def fig_drift():
    E1, E3 = rd('analytic_grid'), rd('analytic_drift'); g = E1[np.isclose(E1.kappa, .25) & np.isclose(E1.alpha, .05)].pivot(index='eps', columns='policy', values='loss')
    f, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9), layout='constrained')
    for nm, (c, l, mk) in {'Retain all': (GY, ':', 'v'), 'Single probe': (GR, '-', '^'), 'Adaptive individual': (OR, '-', 's'), 'Adaptive joint (REMIT)': (BL, '-', 'o')}.items(): a.plot(g.index, g[nm], color=c, ls=l, marker=mk, ms=4, lw=1.5, label=nm)
    a.set(xlabel='Probe error rate', ylabel='Expected operational loss', ylim=(4, 10.4), xticks=[0, .05, .10, .15, .20]); a.legend(loc='center left', bbox_to_anchor=(0, .72))
    for p, (c, mk, lb) in {'nominal': (RD, 'x', 'Nominal'), 'robust 0.10': (OR, 's', 'State-mix robust'), 'statewise': (GR, '^', 'Limited in every state'), 'mix+channel': (BL, 'o', 'Robust to mix and probe error')}.items():
        d = E3[(E3.policy == p) & np.isclose(E3['shift'], .10)]; b.plot(d.eps, d.risk, color=c, marker=mk, ms=4.5, lw=1.5, label=lb)
    b.axhline(.05, color='black', lw=1, ls='--'); b.set(xlabel='True probe error rate (assumed 0.10)', ylabel='Unsafe-selection probability', ylim=(0, .18), xticks=[.10, .15, .20]); b.legend(loc='upper left')
    letter(a, 'a', -.13); letter(b, 'b', -.17); save(f, 'fig3_loss_drift')


def fig_hazards():
    H, G = rd('interactions').set_index('service'), rd('telemetry'); f, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), layout='constrained', gridspec_kw=dict(width_ratios=[1.05, 1])); left = np.zeros(3)
    H['joint'] = (H.jointly_unsafe - H.only_triple) / H.scenarios; H['triple'] = H.only_triple / H.scenarios
    for col, c, h, lb in (('all_safe', BL, '', 'All sets safe'), ('pair_only', '#9DBBDD', '..', 'Only some pair unsafe'), ('joint', RD, '', 'Joint hazard with an unsafe pair'), ('triple', '#E2A0AE', '///', 'Joint hazard, all pairs safe'), ('single_unsafe', '#D5D5D5', '', 'Some single withdrawal unsafe')):
        v = H.loc[list('ABC'), col].values; a.barh([2, 1, 0], v, left=left, color=c, hatch=h, edgecolor='white', lw=.5, height=.6, label=lb); left += v
    a.set(yticks=[2, 1, 0], xlabel='Share of scenarios', xlim=(0, 1), ylim=(-.5, 5.2)); a.set_yticklabels(['Service A', 'Service B', 'Service C']); a.legend(loc='upper left', fontsize=7.5); a.spines['left'].set_visible(False); a.tick_params(axis='y', length=0)
    for s, c, mk in (('A', OR, 's'), ('B', BL, 'o'), ('C', GR, '^')):
        d = G[(G.service == s) & (G.cost != 'main')]; b.plot(d.tv, 100 * d.gain, mk, color=c, mfc='none', ms=4, alpha=.7); d = G[(G.service == s) & (G.cost == 'main')]
        b.errorbar(d.tv, 100 * d.gain, yerr=100 * np.array([d.gain - d.lo, d.hi - d.gain]), fmt=mk, color=c, ms=5.5, elinewidth=1, capsize=2, label=f'Service {s}')
    b.axhline(0, color=GY, lw=.8); b.set(xlabel='Separation by single windows (total variation)', ylabel='Loss avoided by joint probes (%)'); b.legend(loc='upper left')
    letter(a, 'a', -.18); letter(b, 'b', -.15); save(f, 'fig4_hazards')


def fig_controllers():
    D, C = rd('controllers'), rd('certified_policies'); D = pd.concat([D, C[D.columns.intersection(C.columns)]]); f, ax = plt.subplots(1, 4, figsize=(7.1, 3.9), layout='constrained', sharey=True)
    names = ['REMIT', 'REMIT, certified', 'REMIT with rollback', 'REMIT, individual probes', 'Greedy value of inf.', 'Greedy inf. gain', 'Optimal fixed plan', 'Learned predictor', 'Staged canary', 'Additive headroom', 'Joint test first', 'Each alone, together', 'Withdraw all', 'Retain all', 'Oracle', 'Feedback']
    for A, (s, t, ti) in zip(ax, SET):
        d = D[(D.service == s) & (D.telemetry == t)].set_index('policy'); A.axvline(d.loss['REMIT'], color=GY, ls=':', lw=1)
        for i, n in enumerate(names):
            y = -i - (.6 if n == 'Feedback' else 0)
            if n not in d.index: A.text(1.0, y, 'no feasible setting', fontsize=7, va='center', color='#6B6B6B', bbox=dict(fc='white', ec='none', pad=.5)); continue
            r = d.loc[n]; bad = r.episode > ALPHA; A.errorbar(r.loss, y, xerr=[[r.loss - r.loss_lo], [r.loss_hi - r.loss]], fmt='s' if bad else 'D' if n == 'Feedback' else 'o', color=RD if bad else BL if 'REMIT' in n else OR if n == 'Feedback' else GY, ms=4.5, elinewidth=1, capsize=1.8)
        A.axhline(-14.8, color='#BBBBBB', lw=.8); A.set_title(ti); A.set(xlim=(0, 12.6), xticks=[0, 4, 8, 12], xlabel='Loss', yticks=[-i - (.6 if n == 'Feedback' else 0) for i, n in enumerate(names)], ylim=(-16.2, .6)); A.set_yticklabels(names, fontsize=8)
    save(f, 'fig5_controllers')


def fig_shift():
    H = rd('drift'); wl = [('test', 'none'), ('dem10', 'demand\n+10%'), ('spike15', 'spikes\n×1.5'), ('spike20', 'spikes\n×2'), ('bias0.1', 'biased\nreading')]
    f, ax = plt.subplots(1, 3, figsize=(7.0, 2.7), layout='constrained', sharey=True)
    for A, (s, t, ti) in zip(ax, (SET[0], SET[2], SET[3])):
        for p, c, mk, ls in (('Learned predictor', GY, '^', '-'), ('REMIT', BL, 'o', '-'), ('REMIT, certified', OR, 's', '--'), ('REMIT, stress-calibrated', GR, 'D', '-')):
            d = H[(H.service == s) & (H.telemetry == t) & (H.policy == p)].set_index('world').loc[[w for w, _ in wl]]
            A.errorbar(range(5), d.unsafe, yerr=[d.unsafe - d.unsafe_lo, d.unsafe_hi - d.unsafe], color=c, marker=mk, ms=4, lw=0, elinewidth=1, capsize=1.8, label=p); A.plot(range(4), d.unsafe[:4], color=c, lw=1.2, ls=ls)
        A.axhline(.05, color='black', ls='--', lw=.9); A.set_title(ti); A.set(xticks=range(5), ylim=(-.01, .42)); A.set_xticklabels([l for _, l in wl])
    ax[0].set_ylabel('Unsafe-selection probability'); ax[2].legend(loc='upper left'); save(f, 'fig6_drift')


def heat(A, Z, rows, title):
    cm = mc.LinearSegmentedColormap.from_list('r', ['#F4F6FA', '#E0909E', RD]); A.imshow(Z, cmap=cm, vmin=0, vmax=1, aspect='auto')
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if Z[i, j] > 0: A.text(j, i, int(round(4 * Z[i, j])), ha='center', va='center', fontsize=7, color='white' if Z[i, j] > .6 else 'black')
    A.set_title(title); A.tick_params(length=0); A.set(xticks=range(7), yticks=range(len(rows)), xlabel='Set withdrawn'); A.set_yticklabels([f'{v:.2f}' for v in rows]); [x.set_visible(False) for x in A.spines.values()]


def fig_cluster():
    K, P = rd('cluster_runs'), rd('cluster_pool_configurations'); f, ax = plt.subplots(1, 4, figsize=(7.05, 3.05), layout='constrained')
    for A, s, l3 in ((ax[0], 'A', 'T'), (ax[1], 'B', 'J')):
        q = K[K.app == s].groupby(['conf', 'W']).fail.mean().unstack(); r = K[K.app == s].groupby('conf').ratio.first().sort_values(); heat(A, q.loc[r.index, [1, 2, 4, 3, 5, 6, 7]].values, r, f'Service {s}'); A.set_xticklabels(['R', 'L', l3, 'RL', 'R' + l3, 'L' + l3, 'all'])
    ax[0].set_ylabel('Capacity / demand')
    for A, c_, t_ in ((ax[2], 'cpu', 'Processor load'), (ax[3], 'pool', 'Pool occupancy')):
        for x0, des in ((0, 'random demand'), (2.4, 'crossed demand')):
            for j, (l, co, mk) in enumerate(((False, BL, 'o'), (True, RD, 's'))):
                v = P[(P.design == des) & P.individually_safe & (P.jointly_unsafe == l)][c_].values; o = np.zeros(len(v)); o[np.argsort(v)] = np.resize([0, .16, -.16], len(v)); A.plot(x0 + j + o, v, mk, color=co, ms=4.5, mfc=co if l else 'white')
        A.set(xticks=[0, 1, 2.4, 3.4], xlim=(-.5, 3.9)); A.set_xticklabels(['safe', 'fails', 'safe', 'fails']); A.set_title(t_); A.set_xlabel(' \n ', fontsize=7)
        for x, t in ((.5, 'random\ndemand'), (2.9, 'crossed\ndemand')): A.text(x, -.115, t, transform=A.get_xaxis_transform(), ha='center', va='top', fontsize=7)
    ax[2].set_ylabel('Mean in single tests'); [letter(A, l, -.2) for A, l in zip(ax, 'abcd')]; save(f, 'fig7_cluster')


if __name__ == '__main__':
    for g in (fig_limits, fig_drift, fig_hazards, fig_controllers, fig_shift, fig_cluster):
        try: g()
        except FileNotFoundError as e: log('skipped', g.__name__, 'missing', os.path.basename(e.filename))
