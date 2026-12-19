import sys, subprocess
LAB = "results/factory_runs/1218-041416_find_particles_X12/lab/find_particles/"
skill = sys.argv[1]
variants = [v.split(",") if v else [] for v in sys.argv[2:]]
procs = []
for v in variants:
    procs.append((v, subprocess.Popen([sys.executable, LAB + "evalc.py", skill] + v, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
for v, p in procs:
    out, _ = p.communicate()
    print("=== ", v)
    print(out)
