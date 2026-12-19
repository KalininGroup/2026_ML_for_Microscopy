import sys, json, time, numpy as np
from multiprocessing import Pool
from ctffit import CTFFit
KW = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
def one(c):
    t0 = time.time(); r = CTFFit(np.load(c["file"])["image"], **KW).fit(); r["case"] = c["case"]; r["t"] = time.time() - t0; return r
if __name__ == "__main__":
    cases = json.load(open(sys.argv[1]))
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    if n: cases = cases[:n]
    with Pool(3) as p: out = p.map(one, cases)
    json.dump(out, open(sys.argv[2], "w"), indent=0)
    print("mean time %.1f s" % np.mean([r["t"] for r in out]))
