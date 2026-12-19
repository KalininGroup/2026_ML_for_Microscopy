import itertools
import pickle
import sys
import warnings
from multiprocessing import Pool
sys.path.insert(0, "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles")
from offline_eval import load, LAB, R, score

SK = R + "try1/skill.py"


def job(a):
    warnings.simplefilter("ignore")
    seed, kw = a
    mod = load(SK, "s%d" % (abs(hash(str(a))) % 100000))
    for k, v in kw.items():
        setattr(mod, k, v)
    D = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    return seed, kw, score(mod, D)


if __name__ == "__main__":
    jobs = []
    for dl in (0.5, 0.35, 0.25, 0.15):
        jobs.append((313, {"DEPTH_LOW": dl}))
    for lo, hi in ((0.95, 1.05), (1.0, 1.0), (0.85, 1.05)):
        jobs.append((313, {"TOL_LO": lo, "TOL_HI": hi}))
    for seed in (126, 280):
        for (lo, hi) in ((0.9, 1.1), (0.95, 1.05), (1.0, 1.0)):
            for af in (0.85, 0.95):
                jobs.append((seed, {"TOL_LO": lo, "TOL_HI": hi, "ASP_FRAC": af}))
    with Pool(8) as p:
        for seed, kw, s in p.imap(job, jobs):
            print(seed, kw, "true %d found %d matched %d f1 %.3f" % s, flush=True)
