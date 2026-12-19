"""Test answers in the JARVIS leaderboard format (as in its AtomGen contributions: id,target,prediction, POSCAR text on one line), then scored again FROM THE
FILE with the leaderboard's matcher settings. Our scores use get_rms_dist, which wants the right element on each site; the leaderboard calls get_rms_anonymous, which
lets elements trade places: printed last. Our file names: there is no C2DB entry on the leaderboard yet. python export.py"""
import csv, io, json, zipfile
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure
from data import load
from solve import ROOT, References, baseline, count


def poscar(abc, ang, el, x):
    L = Lattice.from_parameters(*abc, *ang).matrix; el = list(el); kinds = list(dict.fromkeys(el)); o = [i for k in kinds for i in range(len(el)) if el[i] == k]
    return "\\n".join(["System", "1.0", *(" ".join(f"{v:.6f}" for v in r) for r in L), " ".join(kinds), " ".join(str(el.count(k)) for k in kinds), "direct", *(" ".join(f"{v:.6f}" for v in x[i]) + f" {el[i]}" for i in o), ""])


def write(name, rows):
    s = io.StringIO(); w = csv.writer(s); w.writerow(("id", "target", "prediction")); w.writerows(rows); p = ROOT / f"outputs/2.08/{name}.csv.zip"
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z: z.writestr(name + ".csv", s.getvalue())
    return p


if __name__ == "__main__":
    T = {d["id"]: d for d in load("test")}; R = json.load(open(ROOT / "outputs/2.08/final_test.json")); S, A = [], []; miss = [i for i, p, *_ in R if p is None]; tr = load("train"); refs = References(tr); seen = {tuple(sorted(count(d["formula"]).items())) for d in tr}
    for i, p, *_ in R:
        d = T[i]
        if p is None: p = baseline(d, refs)      # no arrangement fitted the image: the closest known crystal, so that every image has an answer
        S.append((i, poscar(d["abc"], d["ang"], d["el"], d["x"]), poscar(p["abc"], (90, 90, p["gam"]), p["el"], p["x"]))); A.append((i, round(float(d["abc"][0]), 4), round(p["abc"][0], 4)))
    f, g = write("AI-AtomGen-structure-c2db_stem-test-rmse", S), write("AI-AtomGen-a-c2db_stem-test-mae", A); m = StructureMatcher(stol=.5, angle_tol=10, ltol=.3); r = []; loose = []
    with zipfile.ZipFile(f) as z:
        for q in csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode())): p = [Structure.from_str(q[k].replace("\\n", "\n"), fmt="poscar") for k in ("prediction", "target")]; r.append(m.get_rms_dist(*p)); loose.append(m.get_rms_anonymous(*p)[0])
    size = [(abs(np.linalg.det(Lattice.from_parameters(*T[i]["abc"], *T[i]["ang"]).matrix)) / len(T[i]["el"])) ** (1 / 3) for i, *_ in S]; A_ = np.array([x[0] * v for x, v in zip(r, size) if x is not None]); print(f"RMSD in A over matched structures: mean {A_.mean():.4f}, median {np.median(A_):.4f}; below .1 A: {(A_ < .1).sum()} of {len(S)}")
    k = [x[0] for x in r if x is not None]; ok = [x is not None for x in r]; a = {i: abs(x - y) for i, x, y in A}
    for nm, want in (("formula also in training", True), ("formula new", False)):
        q = [j for j, (i, *_) in enumerate(S) if (tuple(sorted(count(T[i]["formula"]).items())) in seen) == want]; print(f"{nm}: {len(q)} crystals, matched {np.mean([ok[j] for j in q]):.3f}, RMSD {np.mean([r[j][0] for j in q if ok[j]]):.4f}, a error {np.mean([a[S[j][0]] for j in q]):.4f} A")
    print(f"{f.name}: {len(S)} answers, {len(miss)} of them from the closest known crystal because the image gave none: {miss}; matched {len(k)}, RMSD in the leaderboard's unit {np.mean(k):.4f}; a: mean error {np.mean([abs(a - b) for _, a, b in A]):.4f} A")
    loose = [x for x in loose if x is not None]; print(f"the leaderboard's own call (get_rms_anonymous): counted {len(loose)}, RMSD {np.mean(loose):.4f}")
