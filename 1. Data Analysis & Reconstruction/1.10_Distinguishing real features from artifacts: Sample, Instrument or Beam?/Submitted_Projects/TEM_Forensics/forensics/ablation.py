"""What the classifier needs: metadata ablations, a strict image-only model and a metadata-only model.

    python forensics/ablation.py outputs
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import META, SYN, CASES, LAB_DEV, REAL, calibrate, arrays, model, cv_predict, score, NAMES, ALL_NAMES, META_NAMES, RNAMES, LAB

OUT = Path(sys.argv[1])
S5 = [r for r in SYN if r["n"] == 5]; dev = [r for r in REAL if r["n"] == 5 and r["case"] in LAB_DEV]
test = [r for r in REAL if r["n"] == 5 and r["case"] not in LAB_DEV]
y = np.array([META[r["case"]]["origin"] for r in S5]); sp = [META[r["case"]]["specimen"] for r in S5]
t = [LAB_DEV[r["case"]] for r in dev]; ts = [CASES[r["case"]]["specimen"] for r in dev]
CAL = calibrate(S5)
Xs, Xd, Xt = arrays(S5, CAL), arrays(dev, CAL), arrays(test, CAL)
ref = model().fit(Xs, y).predict(Xt)
image = [n for n in NAMES if n not in META_NAMES]   # 18 inputs: image + stage log + pixel scale only
variants = {
    "submitted (39 inputs)": ALL_NAMES,
    "27 evidence features, no rule outputs (metadata kept)": NAMES,
    "drop dose and kV (rule outputs kept)": [n for n in ALL_NAMES if n not in ("log_dose", "kV")],
    "drop all direct metadata (rule outputs kept; rules still use specimen and dose)": [n for n in ALL_NAMES if n not in META_NAMES],
    "strict image-only: 18 inputs, no metadata, no rule outputs": image,
    "metadata only (kV, dose, counts, specimen)": META_NAMES,
}
out = {}
for k, keep_names in variants.items():
    keep = [ALL_NAMES.index(n) for n in keep_names]
    cv = cv_predict(S5, y, True, keep=keep)
    m = model().fit(Xs[:, keep], y); p = m.predict(Xd[:, keep]); pt = m.predict(Xt[:, keep])
    out[k] = dict(n_inputs=len(keep), twin_cv=score(y, cv, sp), dev=score(t, p, ts), dev_correct=int(sum(a == b for a, b in zip(t, p))),
                  test_calls_differing=int((pt != ref).sum()))
    print(k, out[k])
json.dump(out, open(OUT / "ablation_metadata.json", "w"), indent=1)
