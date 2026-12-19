"""Start the three twins (tem300 remapped as in run_eval.py) and keep them up, for --no-start runs."""
import os, sys, time
sys.path.insert(0, os.getcwd())
from mlm3 import gui_agent as ga
ga.GUIS["tem300"].update(port=7526, link=8779, wb=8782)
procs = ga.start_twins(sys.argv[1:] or list(ga.GUIS))
print("twins up", flush=True)
try:
    while True:
        time.sleep(60)
finally:
    for p in procs: p.terminate()
