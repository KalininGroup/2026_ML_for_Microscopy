"""Score predictions the way the author's cdvae_example notebook does
(knc6/jarvis-tools-notebooks, cdvae_example.ipynb).

1) Leaderboard RMS (notebook cell "Uploading to JARVIS-Leaderboard" + the evaluation cell after it):
   POSCAR strings -> jarvis Poscar.from_string(...).atoms.pymatgen_converter()
   StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_anonymous(pred, target)
   rms = mean of rms over pairs where it is not None (failed/unmatched pairs are simply dropped).
2) CDVAE RecEval (scripts/compute_metrics.py, used by the notebook):
   same matcher, get_rms_dist(pred, target) on valid predictions only;
   match_rate = matched / all, mean rms over matches.
   valid = structure valid (all interatomic distances >= 0.5 A, volume >= 0.1) and
           composition valid (SMACT charge neutrality + Pauling test, alloys/elements allowed),
   following CDVAE eval_utils.
Usage: python eval_cdvae.py results.jsonl [...]      (or a leaderboard .csv/.csv.zip)
"""
import itertools, json, re, sys, warnings
from math import gcd
from functools import reduce
import numpy as np, pandas as pd
from jarvis.io.vasp.inputs import Poscar
from pymatgen.core import Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher
import smact
from smact.screening import pauling_test

warnings.filterwarnings("ignore")
matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)

NUM3 = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$")
ATOM = re.compile(r"^\s*([A-Z][a-z]?)\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)")

def parse(txt):
    txt = txt.replace("`", "").split("The miller")[0]
    lines = [l.strip() for l in txt.splitlines()]
    s = next(i for i in range(len(lines) - 1) if NUM3.match(lines[i]) and NUM3.match(lines[i + 1]))
    abc = [float(x) for x in NUM3.match(lines[s]).groups()]
    ang = [float(x) for x in NUM3.match(lines[s + 1]).groups()]
    sp, xyz = [], []
    for l in lines[s + 2:]:
        m = ATOM.match(l)
        if not m:
            if sp: break
            continue
        sp.append(m.group(1)); xyz.append([float(v) for v in m.groups()[1:]])
    if not sp: raise ValueError("no atoms")
    return abc, ang, sp, xyz

def poscar(abc, ang, sp, xyz):  # same writer as make_submission.py
    m = Lattice.from_parameters(*abc, *ang).matrix
    els = list(dict.fromkeys(sp))
    order = sorted(range(len(sp)), key=lambda i: els.index(sp[i]))
    out = ["System", "1.0"] + [" ".join(f"{v:.6f}" for v in row) for row in m]
    out += [" ".join(els) + " ", " ".join(str(sp.count(e)) for e in els) + " ", "direct"]
    out += [f"{xyz[i][0]:.6f} {xyz[i][1]:.6f} {xyz[i][2]:.6f} {sp[i]}" for i in order]
    return "\\n".join(out) + "\\n"

def to_pmg(s):
    return Poscar.from_string(s.replace("\\n", "\n")).atoms.pymatgen_converter()

def smact_valid(st):
    comp = st.composition.get_el_amt_dict()
    els = list(comp); cnt = [int(round(comp[e])) for e in els]
    g = reduce(gcd, cnt); cnt = [c // g for c in cnt]
    if len(set(els)) == 1: return True
    if all(e in smact.metals for e in els): return True
    space = smact.element_dictionary(tuple(els))
    sm = [space[e] for e in els]
    eneg = [e.pauling_eneg for e in sm]
    for ox in itertools.product(*[e.oxidation_states for e in sm]):
        res = smact.neutral_ratios(ox, stoichs=[(c,) for c in cnt], threshold=max(cnt))
        # smact < 3 returns (cn_e, cn_r); smact >= 3 returns the list of neutral ratios only
        ok = res[0] if (isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool)) else bool(res)
        if ok:
            try:
                if pauling_test(ox, eneg): return True
            except TypeError:
                return True
    return False

def struct_valid(st, cutoff=0.5):
    if len(st) > 1:
        d = st.distance_matrix + np.eye(len(st)) * (cutoff + 10.0)
        if d.min() < cutoff: return False
    return st.volume >= 0.1

def load(path):
    """-> list of (id, target_poscar, prediction_poscar or None)"""
    if path.endswith(".jsonl"):
        out = []
        for l in open(path):
            r = json.loads(l)
            try: pr = poscar(*parse(r["pred"]))
            except Exception: pr = None
            out.append((r["id"], poscar(*parse(r["true"])), pr))
        return out
    df = pd.read_csv(path)
    return list(zip(df["id"], df["target"], df["prediction"]))

for path in sys.argv[1:]:
    rows = load(path)
    anon, rec, rb, n_valid, n_sv, n_cv, n_parse = [], [], [], 0, 0, 0, 0
    t_valid = 0
    for _, t, p in rows:
        try:
            tt = to_pmg(t); t_valid += struct_valid(tt) and smact_valid(tt)
        except Exception:
            pass
        if p is None: continue
        try:
            st, sp = to_pmg(t), to_pmg(p)
        except Exception:
            continue
        n_parse += 1
        r = matcher.get_rms_anonymous(sp, st)                     # notebook metric
        if r[0] is not None: anon.append(r[0])
        try:
            r2 = matcher.get_rms_dist(sp, st)                     # rebuild.py (official leaderboard) metric
        except Exception:
            r2 = None
        if r2 is not None: rb.append(r2[0])
        sv = struct_valid(sp)
        try: cv = smact_valid(sp)
        except Exception: cv = False
        n_sv += sv; n_cv += cv
        if sv and cv:                                            # CDVAE RecEval
            n_valid += 1
            if r2 is not None: rec.append(r2[0])
    N = len(rows)
    print(f"\n== {path}  (n={N}, parsed {n_parse})")
    print(f"  OFFICIAL rebuild.py RMSE (get_rms_dist mean over matched): {np.mean(rb):.4f}   matched {len(rb)}/{N} = {len(rb)/N:.3f}")
    print(f"  notebook rms (get_rms_anonymous mean over matched): {np.mean(anon):.4f}   matched {len(anon)}/{N} = {len(anon)/N:.3f}")
    print(f"  CDVAE RecEval: match_rate {len(rec)/N:.4f}   mean rms {np.mean(rec):.4f}")
    print(f"  validity: struct {n_sv/N:.3f}  comp(SMACT) {n_cv/N:.3f}  both {n_valid/N:.3f}"
          f"   (true test structures passing the same checks: {t_valid/N:.3f})")
    out = re.sub(r"\.(jsonl|csv\.zip|csv)$", "", path) + "_lb.json"
    json.dump({"n": N, "parsed": n_parse, "rebuild_rmse": float(np.mean(rb)), "rebuild_matched": len(rb) / N,
               "notebook_rms": float(np.mean(anon)), "notebook_matched": len(anon) / N,
               "cdvae_match_rate": len(rec) / N, "cdvae_rms": float(np.mean(rec)), "valid": n_valid / N},
              open(out, "w"), indent=1)
