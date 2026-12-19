"""Offline check of the agent's fallback: the instrument and fits are stubbed (each correction is a tenth of the
remaining error), and run_agent is replaced by a script that takes a few steps and then fails. No twin, no API."""
import sys, types
sys.path[:0] = ['align', 'align/twinfork']
import numpy as np
import agent as AG, run as RUN, mickit.agent as MA

class Twin:
    def set(self, **k): pass
    def aberrations(self, **k): pass
    def acquire(self): return types.SimpleNamespace(image=np.ones((8, 8)))

Q = [0.0]
AG.RUN.scan = lambda m, ns, step, bin, dose=None, drift=(0, 0): (np.ones((2, 2, 4, 4)), 1.0)
AG.M.match = lambda a, b, half, up: (0.0, 0.0, 1.0)
AG.fit_shift = lambda pairs: np.r_[600.0, np.zeros(9)] + 40
AG.SUB.fit_pair = lambda a, b, D: (np.full(10, 3.0),)
AG.G.fit_q = lambda ims, half, step: (None, Q[0])
AG.P.raw = lambda d4, sf: (None, None, np.ones(4))
AG.P.fit_c = lambda s, th, q: np.r_[100.0, np.zeros(9)] + 0.5
AG.SUB.set_knob = lambda m, k, dc=0: None

def script(fail_after):
    def run(prompt, tools, **kw):
        fn = {t["name"]: t["fn"] for t in tools}
        steps = [fn["coarse_round"], fn["apply_correction"], fn["coarse_round"], fn["apply_correction"], fn["ring_check"]]
        for f in steps[:fail_after]: f()
        if fail_after is None:
            fn["scan_round"](); fn["apply_correction"](); fn["stop"]("done")
            return
        raise ConnectionError("simulated API outage")
    return run

def kinds(st): return "".join(e.get("kind", "u")[0] + ("+" if e.get("action") == "apply" else "") for e in st["log"])

for q, fail, want in [(0.08, 3, "c+cc+r+r+s+"), (0.06, 5, "c+c+rs+"), (0.06, 0, "c+c+rs+"), (0.08, None, "c+c+rs+")]:
    Q[0] = q; MA.run_agent = script(fail)
    st = AG.episode(Twin(), 1, 1, "medium", "medium", "test")
    got = kinds(st)
    print(f"q {q} fail after {fail}: {got}  done: {st['done']}  {'ok' if got == want else 'WANT ' + want}")
# the rule baseline from scratch is unchanged: coarse x2, ring check, rings at q >= cut else scan
for q, want in [(0.08, "c+c+r+r+s+"), (0.06, "c+c+rs+")]:
    Q[0] = q; st = AG.episode(Twin(), 1, 1, "rule", None, "test"); got = kinds(st)
    print(f"rule q {q}: {got}  {'ok' if got == want else 'WANT ' + want}")
