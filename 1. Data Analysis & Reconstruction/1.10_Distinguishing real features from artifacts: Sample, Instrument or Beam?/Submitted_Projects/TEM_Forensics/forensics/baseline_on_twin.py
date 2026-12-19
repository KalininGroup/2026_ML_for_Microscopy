"""Run the organizer's public baseline (unchanged) on the twin series."""
import sys, json, importlib.util
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from paths import KIT_REPO, TWIN, OUT, jsonl
from scoring import score
spec = importlib.util.spec_from_file_location("baseline", KIT_REPO / "challenges/05-sample-instrument-beam/baseline.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
t, p, s, bk = [], [], [], {}
for fn in ("meta_nonbio.jsonl", "meta_bio.jsonl"):
    for l in jsonl(TWIN / fn):
        m = json.loads(l); d = np.load(TWIN / m["file"])
        q = B.classify(B.features(d["frames"], d["stage_nm"], float(m["pixel_A"])))
        t.append(m["origin"]); p.append(q); s.append(m["specimen"])
        bk.setdefault(m["kind"], [0, 0]); bk[m["kind"]][1] += 1; bk[m["kind"]][0] += int(q == m["origin"])
r = dict(n=len(t), correct=sum(a == b for a, b in zip(t, p)), score=score(t, p, s), by_kind=bk)
OUT.mkdir(exist_ok=True, parents=True); json.dump(r, open(OUT / "baseline_on_twin.json", "w"), indent=1); print(r)
