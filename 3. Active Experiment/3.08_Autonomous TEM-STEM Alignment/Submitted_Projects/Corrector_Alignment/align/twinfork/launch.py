# Runs jobs.tsv (name<TAB>command) in order, N at a time, one thread each, niced; skips jobs whose result file
# already holds a finished seed line, so it can be restarted safely.
import os, subprocess, sys, time
N = int(sys.argv[1]); out = "/work/results"; os.makedirs(out, exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
           UV_THREADPOOL_SIZE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1", FINE="24,5,2,10")
jobs = [l.rstrip("\n").split("\t") for l in open("/work/code/jobs.tsv") if l.strip()]
def done(n):
    p = f"{out}/{n}.txt"
    return os.path.exists(p) and "seed" in open(p).read()
run = []
for name, cmd in jobs:
    if done(name): continue
    while len(run) >= N:
        run = [p for p in run if p.poll() is None]; time.sleep(5)
    f = open(f"{out}/{name}.txt", "w")
    run.append(subprocess.Popen(f"nice -n 10 env {cmd} 2>&1 | grep --line-buffered -v Warn", shell=True, cwd="/work/code", env=env, stdout=f))
    print(time.strftime("%H:%M"), "start", name, flush=True)
for p in run: p.wait()
open(f"{out}/DONE", "w").write("all done\n")
