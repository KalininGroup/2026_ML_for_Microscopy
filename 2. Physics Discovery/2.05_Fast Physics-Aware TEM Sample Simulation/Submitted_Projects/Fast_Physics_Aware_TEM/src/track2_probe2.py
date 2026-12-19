"""Second track: best case without knowing the film's random texture (everything else exact, film drawn smooth), and empty test fields."""
import json, os, sys, numpy as np
from pathlib import Path
from mlm3 import hrtem as h2, hrtem_desc as hd
import hkgen as G
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); s = h2.SAMPLES[int(os.environ["SLURM_ARRAY_TASK_ID"])]; R = []
G.TEXTURE = "procedural"; tw = G.texture_window; G.texture_window = lambda T, c, n: np.zeros((n, n), np.float32)
empty = []
for seed in range(40, 50):
    for _, x, y, q in h2.test_set(seed, [s], 2):
        h = np.linspace(-44, 44, 45); X, Y = np.meshgrid(x + h, y + h); t = h2.tem(s).specimen.thickness_at(X.ravel(), Y.ravel()); ps = h2.tem(s).specimen.truth(x - 44, y - 44, x + 44, y + 44).get("particles") or []
        empty.append("vacuum" if np.nanmax(t) < 0.05 and not ps else "opaque grid" if np.isinf(t).mean() > .95 else "specimen")
for _, x, y, q in h2.test_set(31, [s], 2):
    pr = h2.make_pair(s, x, y, seed=q); m = pr["input_meta"]; h2._tems.clear(); d = hd.describe(s, x, y, defocus_nm=m["defocus_nm"])
    r = dict(sample=s, std_target=float(pr["target"].std()), smooth=h2.score_case(G.generate(d), pr)["improvement"], target=h2.score_case(pr["target"], pr)["improvement"]); R.append(r); print(json.dumps(r), flush=True)
(out / (s + ".json")).write_text(json.dumps(dict(R=R, empty={k: empty.count(k) for k in sorted(set(empty))})))
