"""Shared pieces of the cluster experiments: stacks, load drivers and run settings."""
import json, os, queue, random, subprocess, sys, threading
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
WORK = os.environ.get('REMIT_WORK', '/var/tmp/remit'); K3S = os.environ.get('REMIT_K3S', 'k3s'); STACKS = 5
OUT = os.environ.get('REMIT_OUT', os.path.join(WORK, 'runs'))
CPU_LIMIT = .15                                       # processors allowed to each database


def configs(name): return json.load(open(f'{HERE}/configs/{name}.json'))
def cgroups():
    env = dict(os.environ, KUBECONFIG=os.environ.get('KUBECONFIG', '/etc/rancher/k3s/k3s.yaml'))
    d = json.loads(subprocess.run([K3S, 'kubectl', 'get', 'pods', '-o', 'json'], capture_output=True, text=True, check=True, env=env).stdout)
    u = {p['metadata']['name']: p['metadata']['uid'] for p in d['items']}
    return [f"/sys/fs/cgroup/cpuacct/kubepods/burstable/pod{u[f'pg-{i}']}" for i in range(STACKS)]     # cgroup v1 layout
def start(binary, i, cg, **k): return subprocess.Popen([f'{WORK}/{binary}', f'http://10.43.7.{100 + i}', cg[i]], stdin=subprocess.PIPE, env={'PATH': os.environ['PATH']}, **k)


def settings(**k): return dict(dict(Rows=0, RecRows=0, HoldMs=0., RecHold=0., Rec=False, Limit=0., Batch=0), **k)
def job(id, app, conf, W, rep, c, seed, Warm=3, Dur=20, Probe=8):
    """One run: everything retained for Warm seconds, then set W withdrawn for Dur seconds."""
    rows = max(1, int((c['rec'] * 1.44 - 0.20) / 0.00039)) if app == 'A' else 0        # extra rows that cost the wanted share of processor time
    b = dict(Rows=c['Rows'], RecRows=rows, HoldMs=c.get('Hold', 0.), RecHold=c['rec'] * c.get('Hold', 0.) if app == 'B' else 0.); limit = c['demand'] * (1 - c['lim'])
    on = settings(**b, Rec=bool(W & 1), Limit=0. if W & 2 else limit, Batch=c['bconn'] if app == 'B' and W & 4 else 0)
    return dict(Id=id, App='AB'.index(app), Conf=conf, W=W, Rep=rep, Rate=c['demand'], Spike=c['spike'], Off=settings(**b, Limit=limit), On=on, Retries=2 if app == 'A' and W & 4 else 0, Warm=Warm, Dur=Dur, Probe=Probe, Seed=seed)


def phase_settings(app, c):
    """Driver settings (service configuration, retries) for every withdrawal set."""
    o = {}
    for W in range(8): j = job(0, app, 0, W, 0, c, 0); o[W] = (j['On'], j['Retries'])
    return o
def run_queue(items, work, path):
    """Runs work(send, stack, item) for every item, one at a time on each stack, and writes the records it
    returns. An episode that began with a queue left by the one before is repeated, at most twice."""
    q = queue.Queue(); [q.put(x) for x in items]; cg = cgroups(); out = open(path, 'w'); lk = threading.Lock()
    def loop(i):
        p = start('episode', i, cg, stdout=subprocess.PIPE, text=True)
        def send(**m): p.stdin.write(json.dumps(m) + '\n'); p.stdin.flush(); return json.loads(p.stdout.readline())
        while True:
            try: x = q.get_nowait()
            except queue.Empty: break
            for attempt in range(3):
                e = dict(work(send, x), stack=i, attempt=attempt)
                with lk: out.write(json.dumps(e) + '\n'); out.flush()
                if e['warm_ok']: break
        p.stdin.close(); p.wait()
    T = [threading.Thread(target=loop, args=(i,)) for i in range(STACKS)]; [t.start() for t in T]; [t.join() for t in T]; out.close(); print('done', flush=True)
def slow_runs(med):
    """Longest unbroken run of slow seconds, and the second in which the first run of five was complete."""
    run = best = 0; first = None
    for i, m in enumerate(med):
        run = run + 1 if m > 1 else 0; best = max(best, run)
        if run == 5 and first is None: first = i
    return best, first
