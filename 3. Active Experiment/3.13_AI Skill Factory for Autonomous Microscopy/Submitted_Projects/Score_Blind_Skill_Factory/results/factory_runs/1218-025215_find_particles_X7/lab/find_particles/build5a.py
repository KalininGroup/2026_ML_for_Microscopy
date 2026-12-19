"""Fallback: copy loop5/try1 skill.py to loop5/try2/skill.py so that a valid file exists early."""
import os
b = "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/"
s = open(b + "try1/skill.py").read()
os.makedirs(b + "try2", exist_ok=True)
open(b + "try2/skill.py", "w").write(s)
print(len(s))
