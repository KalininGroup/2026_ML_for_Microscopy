# Reproduce everything: synthetic instruments, fits (two processes in parallel), scores, figures.
import subprocess
import sys

# --- settings ---
KIT = "/home/claude/next/TEM-view-hackathon-2026"
MYSTERY = KIT + "/challenges/01-twin-vs-reality/data/mystery-A"
N_INST = 12
PY = sys.executable

subprocess.run([PY, "s00_make_synthetic.py"], check=True)
insts = ["synthetic/inst_%02d" % i for i in range(N_INST)]
half = N_INST // 2
jobs = [[MYSTERY] + insts[:half], insts[half:]]
procs = []
for i, job in enumerate(jobs):
    log = open("fit_log_%d.txt" % i, "w")
    procs.append(subprocess.Popen([PY, "s01_fit.py"] + job, stdout=log, stderr=subprocess.STDOUT))
for p in procs:
    if p.wait() != 0:
        sys.exit("a fit failed: see fit_log_*.txt")
subprocess.run([PY, "s02_score.py"], check=True)
subprocess.run([PY, "s03_figures.py"], check=True)
print("done")
