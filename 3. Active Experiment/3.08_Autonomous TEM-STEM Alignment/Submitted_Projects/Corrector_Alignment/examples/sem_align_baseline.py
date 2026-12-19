# SEM alignment benchmark: random hidden misalignment, then the twin's own autoalign.
# the agent version (agent_sem_align.py) has to beat these numbers
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mickit.edmore import SEM, call, get, sem_error

for seed in [1, 2, 3]:
    call(SEM, "new_misalignment", seed=seed)
    call(SEM, "go_to_stub", stub="tin_balls")
    call(SEM, "set_imaging", magnification=20000)
    before = sem_error()
    t, _ = call(SEM, "align")
    after = sem_error()
    print(f"seed {seed}")
    print("  before:", {k: round(v, 3) for k, v in before.items()})
    print("  after: ", {k: round(v, 3) for k, v in after.items()})
