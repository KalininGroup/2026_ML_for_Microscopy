"""Score predictions from fewshot.py.
Usage: python evaluate.py results_a.jsonl [results_b.jsonl ...]
Metrics: valid-parse rate, composition match, lattice MAE (a, b, c, gamma), and
pymatgen StructureMatcher match rate + mean normalized RMS (default tolerances).
Also split by whether the test formula appears in the train split.
"""
import json, re, sys, warnings
import numpy as np
from datasets import load_dataset
from pymatgen.core import Lattice, Structure, Composition
from pymatgen.analysis.structure_matcher import StructureMatcher

warnings.filterwarnings("ignore")
ds = load_dataset("knc6/microscopygpt-c2db-stem")
fm = lambda q: re.search(r"formula is (\S+?)\. Generate", q).group(1)
train_formulas = {fm(q) for q in ds["train"]["question"]}
test_formula = {r["id"]: fm(r["question"]) for r in ds["test"].select_columns(["id", "question"])}
sm = StructureMatcher()                 # pymatgen defaults (rescales volume: forgiving on lattice size)
sm_strict = StructureMatcher(scale=False)  # same tolerances, but lattice size must be right too

NUM3 = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$")
ATOM = re.compile(r"^\s*([A-Z][a-z]?)\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)")

def parse(txt):
    """Find the first 'a b c' line followed by an 'alpha beta gamma' line, then read atom lines
    (tolerates explanation text or code fences around the structure)."""
    txt = txt.replace("`", "").split("The miller")[0]
    lines = [l.strip() for l in txt.splitlines()]
    start = next(i for i in range(len(lines) - 1) if NUM3.match(lines[i]) and NUM3.match(lines[i + 1]))
    nums = lambda l: [float(x) for x in NUM3.match(l).groups()]
    abc, ang = nums(lines[start]), nums(lines[start + 1])
    sp, xyz = [], []
    for l in lines[start + 2:]:
        m = ATOM.match(l)
        if not m:
            if sp: break
            continue
        sp.append(m.group(1)); xyz.append([float(v) for v in m.groups()[1:]])
    if len(abc) != 3 or len(ang) != 3 or not sp:
        raise ValueError("bad format")
    return abc, ang, Structure(Lattice.from_parameters(*abc, *ang), sp, xyz)

def score(path):
    rows = [json.loads(l) for l in open(path)]
    out = []
    for r in rows:
        d = {"id": r["id"], "seen": test_formula[r["id"]] in train_formulas}
        _, _, st = parse(r["true"])
        ta = st.lattice
        try:
            abc, ang, sp = parse(r["pred"])
            d["valid"] = True
            d["comp_ok"] = sp.composition.reduced_formula == st.composition.reduced_formula and len(sp) == len(st)
            d["err_a"] = abs(abc[0] - ta.a); d["err_b"] = abs(abc[1] - ta.b); d["err_c"] = abs(abc[2] - ta.c)
            d["err_gamma"] = abs(ang[2] - ta.gamma)
            try:
                rms = sm.get_rms_dist(sp, st)
            except Exception:
                rms = None
            d["match"] = rms is not None
            d["rms"] = rms[0] if rms else np.nan
            d["sq_a"] = d["err_a"] ** 2; d["sq_b"] = d["err_b"] ** 2; d["sq_c"] = d["err_c"] ** 2
            d["sq_alpha"] = (ang[0] - ta.alpha) ** 2; d["sq_beta"] = (ang[1] - ta.beta) ** 2
            d["sq_gamma"] = d["err_gamma"] ** 2
            d["rmsd_A"] = np.nan
            try:
                d["match_strict"] = bool(sm_strict.fit(sp, st))   # every atom within tolerance, no volume rescale
                r2 = sm_strict.get_rms_dist(sp, st) if d["match_strict"] else None
                if r2 is not None:
                    # pymatgen's rms is divided by (V/n)^(1/3) of the averaged primitive cell; undo it to get Angstrom
                    pt, pp = st.get_primitive_structure(), sp.get_primitive_structure()
                    v = (pt.volume + pp.volume) / 2
                    d["rmsd_A"] = r2[0] * (v / len(pt)) ** (1 / 3)
            except Exception:
                d["match_strict"] = False
        except Exception:
            d.update(valid=False, comp_ok=False, match=False, match_strict=False, rms=np.nan, rmsd_A=np.nan,
                     sq_a=np.nan, sq_b=np.nan, sq_c=np.nan, sq_alpha=np.nan, sq_beta=np.nan, sq_gamma=np.nan,
                     err_a=np.nan, err_b=np.nan, err_c=np.nan, err_gamma=np.nan)
        out.append(d)
    return out

def summary(ds_, tag):
    if not ds_: return f"{tag:>12}: n=0"
    f = lambda k: np.nanmean([d[k] for d in ds_])
    return (f"{tag:>12}: n={len(ds_):3d}  valid={f('valid'):.2f}  comp_ok={f('comp_ok'):.2f}  "
            f"match={f('match'):.3f}  strict={f('match_strict'):.3f}  rms_norm={f('rms'):.3f}  RMSD={f('rmsd_A'):.3f} A (strict matches)\n"
            f"{'':>14}MAE a={f('err_a'):.3f} b={f('err_b'):.3f} c={f('err_c'):.3f} A  gamma={f('err_gamma'):.2f} deg | "
            f"MSE a={f('sq_a'):.3f} b={f('sq_b'):.3f} c={f('sq_c'):.3f} A^2  gamma={f('sq_gamma'):.2f} deg^2 | "
            f"median abs err a={np.nanmedian([d['err_a'] for d in ds_]):.3f} b={np.nanmedian([d['err_b'] for d in ds_]):.3f} A")

for path in sys.argv[1:]:
    res = score(path)
    print(f"\n== {path}")
    print(summary(res, "all"))
    print(summary([d for d in res if d["seen"]], "formula seen"))
    print(summary([d for d in res if not d["seen"]], "unseen"))
    json.dump(res, open(path.replace(".jsonl", "_scores.json"), "w"), default=float)
