"""Run the frozen control battery (CONTROLS.md) before any real image is used.

Every pass message states its denominator. The verdict text is produced by
the verification itself; nothing is printed outside the checks.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formula_db import load_dbe_table, load_combined_csv, dbe_neutral, formula_str, RES
from skeleton import hex_lattice_core, render_df, extract_skeleton, check_lattice_scale
from constrain import shortlist

PX = 8.0
report = {"plants": [], "corruptions": [], "nulls": []}
fails = []

# ---------------------------------------------------------------- plants ---
# Answers written first, by construction, not by the code under test.
PLANTS = [
    # name, hexagon centres (axial), true C, true H, true rings, side groups
    # name, hexagon centres, total C, H, rings, side groups, RING-CORE C
    ("benzene",      [(0, 0)],                                   6, 6, 1, [], 6),
    ("naphthalene",  [(0, 0), (1, 0)],                           10, 8, 2, [], 10),
    ("anthracene",   [(0, 0), (1, 0), (2, 0)],                   14, 10, 3, [], 14),
    ("pyrene",       [(0, 0), (1, 0), (0, 1), (1, 1)],           16, 10, 4, [], 16),
    ("coronene",     [(0, 0), (1, 0), (-1, 0), (0, 1), (-1, 1), (0, -1), (1, -1)],
                                                                 24, 12, 7, [], 24),
    # DBE exceeds ring count by >= 3 and carries an out-of-plane side group.
    # Total C is 17; the RING CORE the extractor can see is 16.
    ("methylpyrene", [(0, 0), (1, 0), (0, 1), (1, 1)],           17, 12, 4,
                                                 [(0, (1.0, -0.4), 1)], 16),
]
for (name, rings_in, trueC, trueH, trueR, sg, coreC) in PLANTS:
    atoms, bonds = hex_lattice_core(rings_in)
    img = render_df(atoms, bonds, side_groups=sg, px_per_A=PX, noise=0.02, seed=1)
    feat = extract_skeleton(img, PX)
    okscale, msg = check_lattice_scale(feat)
    rec = {"plant": name, "true_rings": trueR, "true_C_total": trueC,
           "true_C_ring_core": coreC,
           "extracted": {k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in feat.items()},
           "scale_check": msg}
    rec["rings_match"] = bool(feat.get("rings") == trueR)
    rec["core_match"] = bool(feat.get("n_core") == coreC)
    report["plants"].append(rec)
    if not rec["rings_match"]:
        fails.append("P1 %s: rings %s != %d" % (name, feat.get("rings"), trueR))
    if not rec["core_match"]:
        fails.append("P1 %s: ring-core C %s != %d" % (name, feat.get("n_core"), coreC))

# P1/P2 second half: does the planted TRUE formula survive the shortlist?
ace, _ = load_dbe_table("Acetone")
mur = load_combined_csv("Murchison_combined_formulas_final.csv")
# planted formulas injected as measured rows (positive-ESI ion = M+H)
for (name, rings_in, trueC, trueH, trueR, sg, coreC) in PLANTS:
    spiked = list(mur) + [{"C": trueC, "H": trueH + 1, "N": 0, "O": 0,
                           "S": 0, "Na": 0, "Mg": 0, "Fe": 0}]
    atoms, bonds = hex_lattice_core(rings_in)
    img = render_df(atoms, bonds, side_groups=sg, px_per_A=PX, noise=0.02, seed=1)
    feat = extract_skeleton(img, PX)
    if not feat.get("ok"):
        fails.append("P1 %s: no skeleton" % name)
        continue
    keep, stages = shortlist(spiked, rings=feat["rings"], n_core=feat["n_core"],
                             n_side=len(sg), ion_mode="either")
    truth = formula_str({"C": trueC, "H": trueH, "N": 0, "O": 0, "S": 0})
    found = truth in keep
    report["plants"].append({"plant": name, "truth_formula": truth,
                             "truth_in_shortlist": bool(found),
                             "shortlist_n": len(keep),
                             "stages": stages})
    if not found:
        fails.append("P1 %s: truth %s absent from shortlist (n=%d)"
                     % (name, truth, len(keep)))

# ----------------------------------------------------------- corruptions ---
atoms, bonds = hex_lattice_core([(0, 0), (1, 0), (0, 1), (1, 1)])  # pyrene twin
clean = render_df(atoms, bonds, px_per_A=PX, noise=0.02, seed=1)

# clean twin must pass silently
f_clean = extract_skeleton(clean, PX)
ok_clean, m_clean = check_lattice_scale(f_clean)
report["corruptions"].append({"case": "clean twin (pyrene)",
                              "must": "pass", "fired": not ok_clean,
                              "detail": m_clean, "rings": f_clean.get("rings")})
if not ok_clean:
    fails.append("clean twin fired: %s" % m_clean)

# C1: scale corruption (declared px_per_A wrong by 2x)
f_c1 = extract_skeleton(clean, PX * 2)
ok_c1, m_c1 = check_lattice_scale(f_c1)
report["corruptions"].append({"case": "C1 scale x2", "must": "fire",
                              "fired": (ok_c1 is False), "detail": m_c1})
if ok_c1 is not False:
    fails.append("C1 did not fire: %s" % m_c1)

# C3: noise flood at the same variance
rng = np.random.default_rng(7)
noisy = rng.normal(clean.mean(), clean.std(), clean.shape)
f_c3 = extract_skeleton(noisy, PX)
fired_c3 = (not f_c3.get("ok")) or f_c3.get("rings", 0) == 0 or \
           (check_lattice_scale(f_c3)[0] is False)
report["corruptions"].append({"case": "C3 pure-noise image", "must": "fire",
                              "fired": bool(fired_c3),
                              "detail": str(f_c3.get("reason", f_c3))})
if not fired_c3:
    fails.append("C3 did not fire: %s" % f_c3)

# C4: truncated formula list - engine must report the reduced denominator
keep_t, st_t = shortlist(mur[:100], rings=4, n_core=16, ion_mode="pos")
report["corruptions"].append({"case": "C4 list truncated to 100 rows",
                              "must": "report denominator 100",
                              "fired": bool(st_t[0][1] == 100),
                              "detail": st_t})
if st_t[0][1] != 100:
    fails.append("C4: denominator not reported as 100, got %s" % st_t[0][1])

# C5: impossible ring count - the DBE filter must empty the list and say so
keep_i, st_i = shortlist(mur, rings=40, n_core=200, ion_mode="pos")
report["corruptions"].append({"case": "C5 impossible core (h=40, C=200)",
                              "must": "return empty, not the full list",
                              "fired": bool(len(keep_i) == 0),
                              "detail": st_i})
if len(keep_i) != 0:
    fails.append("C5: impossible core returned %d formulas" % len(keep_i))

# ----------------------------------------------------------------- nulls ---
# N1: no image constraints at all must return the measured list unchanged
keep_n1, st_n1 = shortlist(mur, rings=None, n_core=None, ion_mode="raw",
                           use_kind_fiehn=False, allow_metals=True)
uniq_mur = len(set(formula_str(r) for r in mur))
report["nulls"].append({"case": "N1 zero constraints on Murchison posESI",
                        "n_in": len(mur), "n_out": len(keep_n1),
                        "n_unique_in": uniq_mur,
                        "exact": bool(len(keep_n1) == uniq_mur)})
if len(keep_n1) != uniq_mur:
    fails.append("N1: %d out vs %d unique in" % (len(keep_n1), uniq_mur))

# N2: a constraint every row satisfies (DBE >= 0 via rings=0,n_core=0) must
# not remove anything beyond the de-duplication N1 already did
keep_n2, st_n2 = shortlist(mur, rings=0, n_core=0, n_side=99,
                           heavy_per_side=10**6, ion_mode="raw",
                           use_kind_fiehn=False, allow_metals=True, core_tol=10**6)
report["nulls"].append({"case": "N2 vacuous constraint (h=0, C unbounded)",
                        "n_out": len(keep_n2), "n_ref": len(keep_n1),
                        "exact": bool(len(keep_n2) == len(keep_n1))})
if len(keep_n2) != len(keep_n1):
    fails.append("N2: %d vs %d" % (len(keep_n2), len(keep_n1)))

report["n_plants_rings_exact"] = sum(1 for p in report["plants"]
                                     if p.get("rings_match"))
report["n_plants_core_exact"] = sum(1 for p in report["plants"]
                                    if p.get("core_match"))
report["n_plant_cases"] = len(PLANTS)
report["n_checks_run"] = (len(report["plants"]) + len(report["corruptions"])
                          + len(report["nulls"]))
report["n_failures"] = len(fails)
report["failures"] = fails
report["verdict"] = ("ALL %d CHECKS PASSED" % report["n_checks_run"]
                     if not fails else
                     "%d of %d CHECKS FAILED" % (len(fails), report["n_checks_run"]))

os.makedirs(RES, exist_ok=True)
with open(os.path.join(RES, "02_controls.json"), "w") as fh:
    json.dump(report, fh, indent=2)
print(report["verdict"])
for f in fails:
    print("  FAIL:", f)
