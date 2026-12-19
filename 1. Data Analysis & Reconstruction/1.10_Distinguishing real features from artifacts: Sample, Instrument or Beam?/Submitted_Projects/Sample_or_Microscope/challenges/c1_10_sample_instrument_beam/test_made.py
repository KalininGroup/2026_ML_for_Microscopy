"""Score on the practice series of make_cases.py: python test_made.py kit22 > ../../outputs/1.10/test_kit22.txt (about 5 minutes on 4 cores)"""
import csv, sys
from multiprocessing import Pool
from run import K, O, WORKERS, line
from origin import *
DIR = sys.argv[1]


def one(c):
    z = np.load(O / DIR / (c["case"] + ".npz")); f, s, px = z["frames"], z["stage_nm"], float(c["pixel_A"]); return c, (measure(f, s, px), *defects(f, s, px)[:2])


if __name__ == "__main__":
    from score_origin import score
    T = list(csv.DictReader(open(O / DIR / "truth.csv"))); pred, alone = {}, {}
    with Pool(WORKERS) as p: R = p.map(one, T, chunksize=1)
    for c, v in sorted(R, key=lambda q: (q[0]["specimen"], q[0]["origin"])):
        o = classify(*v, c["specimen"], float(c["kV"])); pred[c["case"]] = o[0]; alone[c["case"]] = classify(*v, c["specimen"], float(c["kV"]), beam=True)[0]
        print("ok " if o[0] == c["origin"] else "BAD", c["case"], c["specimen"], c["kV"], c["origin"][:6], c["kind"], "rate", c["rate"], "->", line(v, f"{o[0][:6]} {o[1]}"))
    print(score(pred, T), "images alone", score(alone, T))
