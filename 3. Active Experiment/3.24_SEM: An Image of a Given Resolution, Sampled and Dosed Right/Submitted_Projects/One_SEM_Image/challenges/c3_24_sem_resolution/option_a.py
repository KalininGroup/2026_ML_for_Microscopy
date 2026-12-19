"""The same solver on option A, EDMORE's SEM twin.   python option_a.py FIRST LAST [task ...]
Each of the N processes (N=4) starts its own twin server on its own port (PORT=8424, 8425, ...) and stops it at the end.
A twin keeps its settings from one case to the next, as a real microscope would.
STEPS=none or a list such as aperture,neutral leaves out corrections (used to find why the first version failed).
DRIFT=1 switches on the twin's drift and stage errors. METHOD=fixed, sharp or auto runs a simple rival of simple.py instead.
For the numbers of the README use the organisers' own sem_resolution_dose/evaluate.py; this script is faster (one twin for many cases) and prints the errors left."""
import contextlib, os, socket, subprocess, sys, time
from multiprocessing import Process, Queue
import numpy as np
import evaluate                                       # sets the paths
STEPS = os.environ.get("STEPS", "aperture,neutral,centre,coma").split(",")


@contextlib.contextmanager
def server(port):
    folder = os.path.join(os.environ.get("EDMORE", evaluate.ROOT + "/ext/EDMORE"), "vendor/sem-twin")
    command = [sys.executable, "-m", "sem_twin", "--host", "127.0.0.1", "--api-port", str(port), "--page-port", str(port + 50), "--no-browser", "--no-workbench"]
    path, p = "/tmp/s324_twin_%d.log" % port, None
    with socket.socket() as c:
        if c.connect_ex(("127.0.0.1", port)) == 0: raise RuntimeError("port %d belongs to another program: choose PORT" % port)
    try:
        for _ in range(180):
            if p is None or p.poll() is not None:         # not started, or stopped because the port was not released yet
                p = subprocess.Popen(command, cwd=folder, stdout=open(path, "w"), stderr=subprocess.STDOUT)
            time.sleep(1)
            if p.poll() is None and "EM API: 127.0.0.1:%d" % port in open(path).read(): break      # our own process holds the port
        else:
            raise RuntimeError("no twin on port %d, see %s" % (port, path))
        yield
    finally:
        p.terminate(); p.wait()


def session(task, seed, port):
    """A session on the twin of this port; never falls back to option B."""
    from mlm3.sem import Session
    return Session(task, seed, backend="edmore", port=port, stage_errors=bool(os.environ.get("DRIFT")))


def work(port, jobs, out):
    from mlm3.sem import grab
    from mlm3.sem.score import score_s1
    from simple import METHODS
    with server(port):
        for task, seed in jobs:
            s = session(task, seed, port)
            t0 = time.time()
            S = METHODS[os.environ.get("METHOD", "ours")](evaluate.Blind(s.twin), task, lambda t: grab(t, "/tmp/s324_%d.tif" % port), steps=STEPS)
            S.run(); wall = time.time() - t0; r = score_s1(s)
            r["sd"] = float(np.sqrt(S.trace[-1][1][0, 0]))
            r["rate"] = s.twin.Get("DP_SCANRATE")[1]; q = s.twin.TwinTruth()                    # only to report the errors
            r.update(defocus_um=q["defocus_m"] * 1e6, stig_left=q["residual_stig"], centre_left=q["residual_stig_centring"], aperture_left=q["residual_aperture"], wall=wall)
            out.put((task, seed, r))


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2]); tasks = sys.argv[3:] or ["S1-a", "S1-b", "S1-c"]
    jobs = [(t, s) for t in tasks for s in range(a, b + 1)]
    n = min(int(os.environ.get("N", 4)), len(jobs)); port = int(os.environ.get("PORT", 8424)); out = Queue()
    P = [Process(target=work, args=(port + k, jobs[k::n], out)) for k in range(n)]
    for p in P: p.start()
    R = []
    while len(R) < len(jobs) and (any(p.is_alive() for p in P) or not out.empty()):
        try: t, s, r = out.get(timeout=5)
        except Exception: continue
        R.append((t, s, r))
        print("%s %d %s score %.3f d50 %.2f px %.2f cnr %.2f time %.2f s (wall %.1f)" % (t, s, "pass" if r["passed"] else "FAIL", r["score"], r["resolution_nm"], r["pixel_nm"], r["cnr"], r["time_s"], r["wall"]),
              "| left: defocus %.2f um, stigmator %s %%, stigmator centring %s %%, aperture centring %s %%" % (r["defocus_um"], np.round(r["stig_left"], 2), np.round(r["centre_left"], 2), np.round(r["aperture_left"], 2)), "scan rate", r["rate"],
              "| own error estimate of the focus %.3f um" % r["sd"], flush=True)
    for p in P: p.join()
    for t in tasks:
        q = [r for x, _, r in R if x == t]
        print("MEAN A %s passed %d of %d score %.3f time %.2f s | failed: resolution %d dose %d" % (t, sum(r["passed"] for r in q), len([j for j in jobs if j[0] == t]), np.mean([r["score"] for r in q]), np.mean([r["time_s"] for r in q]),
              sum(not r["checks"]["resolution"] for r in q), sum(not r["checks"]["dose"] for r in q)), flush=True)
