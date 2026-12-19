"""Arranca un TEM y pasa una tarea en varias disposiciones: t_lote_tem.py <gui> <tarea[,tarea]> <layout:semilla> ..."""
import subprocess, sys
from mlm3 import gui_agent as ga
import banco
p = ga.start_twins([sys.argv[1]])
try:
    for s in sys.argv[3:]:
        subprocess.run([sys.executable, "t_tem.py", sys.argv[1], s, *sys.argv[2].split(",")])
finally:
    for q in p:
        q.terminate()
