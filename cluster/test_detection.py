"""Tests the live detection of probe failures without a cluster: python test_detection.py   (needs Go, about a minute)

The real load driver and the real controller loop run against a small stub service whose latency follows a
script. Seconds count from the start of the load. The first probe lasts from second 3 to 10 and its
settling phase from 11 to 18. A slow second is one in which every request takes longer than the
one-second timeout."""
import tempfile, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import full_test as ft
from testbed import *
import numpy as np
from remit.core import ACT

class Stub(ThreadingHTTPServer):
    daemon_threads = True; request_queue_size = 512
    def __init__(s, slow): super().__init__(('127.0.0.1', 0), Handler); s.slow, s.t0 = set(slow), None
class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def answer(s, body=b'{}'): s.send_response(200); s.send_header('Content-Length', str(len(body))); s.end_headers(); s.wfile.write(body)
    def do_POST(s): s.rfile.read(int(s.headers.get('Content-Length', 0))); s.answer()
    def do_GET(s):
        if s.path == '/stats': return s.answer(b'{"inuse_ns":0,"Done":0,"Shed":0,"Acquired":0}')
        now = time.monotonic(); s.server.t0 = s.server.t0 or now
        try:
            if int(now - s.server.t0) in s.server.slow: time.sleep(1.3)
            s.answer()
        except OSError: pass                              # the driver gave up waiting
    def log_message(s, *a): pass
class ProbeOnce:
    """Probes set 1, then withdraws everything unless the probe is reported as failed."""
    def __call__(s, step, H, rng): return np.array([ACT[1] if step == 0 else 0 if H['last'][2][0] else 7])

CASES = [  # name, slow seconds, HOLD, failure reported to the controller, final set
    ('five slow seconds inside the probe', range(4, 9), True, 1, 0),
    ('five slow seconds from the probe into settling', range(8, 13), True, 1, 0),
    ('fifth slow second is the last of settling', range(14, 19), True, 1, 0),
    ('the same without the extra second, as in the recorded runs', range(14, 19), False, 0, 7),
    ('four slow seconds at the end of settling', range(15, 19), True, 0, 7),
]
def run(case, binary, out):
    name, slow, hold, want, final = case; srv = Stub(slow); threading.Thread(target=srv.serve_forever, daemon=True).start()
    p = subprocess.Popen([binary, f'http://127.0.0.1:{srv.server_port}', '/nonexistent'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def send(**m):
        if m.get('Hold'): m['Hold'] = hold
        p.stdin.write(json.dumps(m) + '\n'); p.stdin.flush(); return json.loads(p.stdout.readline())
    e = ft.one_episode(send, ('A0', 'test')); p.stdin.close(); p.wait(); srv.shutdown()
    seen = [i for i, m in enumerate(e['med']) if m > 1]; out[name] = (seen == list(slow) and e['probe_failure_seen'] == want and e['final'] == final, f"slow seconds {seen}, reported {e['probe_failure_seen']}, set withdrawn {e['final']}")
if __name__ == '__main__':
    ft.FORCED = False; ft.C = {'A0': dict(ratio=1., demand=40., rec=.2, lim=.2, spike=0., Hold=0., Rows=20, bconn=0)}; ft.B = {('A', 'test'): (ProbeOnce(), None, 'cpu')}; out = {}
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['go', 'build', '-o', f'{d}/episode', '.'], cwd=f'{HERE}/episode', check=True, env=dict(os.environ, CGO_ENABLED='0'))
        T = [threading.Thread(target=run, args=(c, f'{d}/episode', out)) for c in CASES]; [t.start() for t in T]; [t.join() for t in T]
    for c in CASES: r = out.get(c[0], (False, 'no result')); print(('pass  ' if r[0] else 'FAIL  ') + c[0] + f'  ({r[1]})')
    sys.exit(0 if len(out) == len(CASES) and all(r[0] for r in out.values()) else 1)
