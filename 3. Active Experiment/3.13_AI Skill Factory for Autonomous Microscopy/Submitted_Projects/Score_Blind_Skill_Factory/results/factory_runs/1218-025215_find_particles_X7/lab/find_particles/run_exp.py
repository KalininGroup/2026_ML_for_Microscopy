"""Run factory.bench on one skill file and a list of seeds on slot 27. Usage: run_exp.py skill.py seeds out.jsonl"""
import sys

from factory.twin import twin
import factory.bench as b

path, seeds, out = sys.argv[1:4]
with twin(slot=27) as port:
    b.main(path, "find_particles", port, seeds, out)
print("done")
