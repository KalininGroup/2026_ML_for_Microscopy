"""Run an S1 panel on EDMORE SEM twin servers (option A).

  python option_a/bench/run.py --seeds 700-709 --ports 8700-8703 --out runs/option_a/test.jsonl [--no-reset]

Starts a twin server (full EDMORE clone, see option_a/README.md) on every port that is not already listening (reuses the others),
runs one worker subprocess per server (it imports sem_s1 from --repo, default option_a/), writes one JSON
line per run and kills the servers it started. Scoring: mlm3.sem.score.score_s1 from MLM3_Challenges/.
"""
import argparse, json, os, queue, signal, socket, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))                      # repository root
P = os.environ.get("OPTION_A_PYTHON", sys.executable)
EDMORE = os.environ.get("EDMORE", os.path.join(ROOT, "runs", "EDMORE"))   # full EDMORE clone, commit 2a342b2
if not os.path.isfile(os.path.join(EDMORE, "vendor", "sem-twin", "sem_twin", "__main__.py")):
    sys.exit("no twin server in %s: git clone https://github.com/ben-mengz/EDMORE %s && git -C %s checkout 2a342b2"
             " (or set EDMORE=<clone>); the EDMORE/ folder in this repo holds only what the harness needs" % ((EDMORE,) * 3))
LOGDIR = os.environ.get("OPTION_A_LOGDIR", os.path.join(ROOT, "runs", "option_a", "logs"))
CACHE = os.environ.get("OPTION_A_CACHE", os.path.join(ROOT, "runs", "option_a", "cache"))


def env():
    e = dict(os.environ, EDMORE=EDMORE, MPLCONFIGDIR=CACHE + "/mpl", NUMBA_CACHE_DIR=CACHE + "/numba",
             XDG_CACHE_HOME=CACHE + "/xdg", TMPDIR=CACHE + "/tmp", PYTHONDONTWRITEBYTECODE="1",
             OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMBA_NUM_THREADS="2")
    for d in ("mpl", "numba", "xdg", "tmp"):
        os.makedirs(CACHE + "/" + d, exist_ok=True)
    return e


def parse_ints(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def listening(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_server(port):
    os.makedirs(LOGDIR, exist_ok=True)
    log = open(os.path.join(LOGDIR, "server_%d.log" % port), "ab")
    p = subprocess.Popen([P, "-m", "sem_twin", "--no-browser", "--no-workbench", "--api-port", str(port),
                          "--page-port", str(port + 100)], cwd=os.path.join(EDMORE, "vendor", "sem-twin"),
                         stdout=log, stderr=subprocess.STDOUT, env=env(), start_new_session=True)
    return p


def wait_port(port, proc=None, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if listening(port):
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.5)
    return False


def kill(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(10)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def repo_commit(repo):
    f = os.path.join(repo, ".option_a_commit")
    if os.path.isfile(f):
        return open(f).read().strip()
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


class Worker:
    """A worker subprocess bound to one twin server."""

    def __init__(self, args, port):
        self.args, self.port, self.proc, self.q = args, port, None, None

    def start(self):
        self.stop()
        os.makedirs(LOGDIR, exist_ok=True)
        log = open(os.path.join(LOGDIR, "worker_%d.log" % self.port), "ab")
        cmd = [P, os.path.join(HERE, "worker.py"), "--repo", self.args.repo, "--port", str(self.port)]
        if self.args.no_reset:
            cmd += ["--no-reset"]
        if self.args.profile:
            cmd += ["--profile", self.args.profile]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                     env=env(), cwd=CACHE, start_new_session=True)
        self.q = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.q), daemon=True).start()
        msg = self._get(240)
        if not msg or not msg.get("ready"):
            raise RuntimeError("worker on port %d did not start (see %s/worker_%d.log)" % (self.port, LOGDIR, self.port))

    @staticmethod
    def _read(proc, q):
        for line in proc.stdout:
            try:
                q.put(json.loads(line))
            except ValueError:
                pass
        q.put(None)

    def _get(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def run(self, job, timeout):
        self.proc.stdin.write(json.dumps(job) + "\n")
        self.proc.stdin.flush()
        return self._get(timeout)

    def stop(self):
        kill(self.proc)
        self.proc = None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.path.dirname(HERE), help="folder holding sem_s1 (default: option_a/)")
    ap.add_argument("--no-reset", action="store_true",
                    help="keep the stigmator/alignments of the previous run (as on a real tool)")
    ap.add_argument("--profile", default="gemini500_edmore.yaml")
    ap.add_argument("--seeds", required=True, help="e.g. 100-105 or 101,140,177")
    ap.add_argument("--tasks", default="S1-a,S1-b,S1-c")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--ports", default="8700-8707")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=600, help="s per run before the worker is killed")
    ap.add_argument("--label", default="", help="free text stored in every line")
    ap.add_argument("--draw", default="", help="id of the seed draw (stored in every line)")
    a = ap.parse_args(argv)
    a.repo = os.path.abspath(a.repo)

    seeds = parse_ints(a.seeds)
    ports = parse_ints(a.ports)
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    commit = repo_commit(a.repo)
    meta = dict(repo=a.repo, commit=commit, profile=a.profile, label=a.label, draw=a.draw)

    jobs = queue.Queue()
    for rep in range(a.repeats):                 # repeats last, so a partial panel still covers all seeds
        for seed in seeds:
            for task in tasks:
                jobs.put(dict(seed=seed, task=task, repeat=rep))
    n_jobs = jobs.qsize()

    started = {}
    for port in ports:
        if not listening(port):
            started[port] = start_server(port)
    for port, proc in list(started.items()):
        if not wait_port(port, proc):
            print("server on port %d did not come up; dropping it" % port, file=sys.stderr)
            kill(proc); started.pop(port)
            ports.remove(port)
    if not ports:
        sys.exit("no twin server available")

    lock = threading.Lock()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fout = open(a.out, "a")
    done = [0]
    t_start = time.time()

    def emit(rec):
        with lock:
            fout.write(json.dumps({**meta, **rec}) + "\n"); fout.flush()
            done[0] += 1
            print("[%3d/%d %5.0fs] port %s %s seed %s rep %s passed=%s score=%s t=%s err=%s" % (
                done[0], n_jobs, time.time() - t_start, rec.get("port"), rec.get("task"), rec.get("seed"),
                rec.get("repeat"), rec.get("passed"), _r(rec.get("score")), _r(rec.get("time_s")), rec.get("error")),
                flush=True)

    def loop(port):
        w = Worker(a, port)
        fails = 0
        while True:
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                break
            try:
                if w.proc is None or w.proc.poll() is not None:
                    if port in started and not listening(port):
                        kill(started[port]); started[port] = start_server(port); wait_port(port, started[port])
                    w.start()
                t0 = time.time()
                rec = w.run(job, a.timeout)
                if rec is None:
                    w.stop()
                    rec = dict(job, port=port, passed=False, error="worker timeout/crash after %.0f s" % (time.time() - t0))
                rec["wall_run_s"] = time.time() - t0
                fails = 0 if not (rec.get("error") or "").startswith("worker") else fails + 1
            except Exception as ex:
                w.stop(); fails += 1
                rec = dict(job, port=port, passed=False, error="runner %s: %s" % (type(ex).__name__, ex))
            emit(rec)
            if fails >= 3:
                print("port %d failed 3 times in a row; retiring it" % port, file=sys.stderr)
                break
        w.stop()

    threads = [threading.Thread(target=loop, args=(p,)) for p in ports]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for proc in started.values():
            kill(proc)
        # jobs left (all workers retired): record them as not run
        while not jobs.empty():
            emit(dict(jobs.get(), passed=False, error="not run: no working server"))
        fout.close()
    print("panel: %d runs in %.0f s on %d servers" % (n_jobs, time.time() - t_start, len(ports)), flush=True)


def _r(x):
    return None if x is None else round(x, 3)


if __name__ == "__main__":
    main()
