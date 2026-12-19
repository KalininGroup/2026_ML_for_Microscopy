"""N control: gain of N = 18 over N = 6 (fits ctl18 and ctl6) on the movies with dt = 1 s."""
import json
import pandas as pd
import bondkin
d = bondkin.load_movies("data").set_index("movie_id")
nt = pd.read_csv(bondkin.REPO_ROOT / "config" / "n_test.csv").set_index("movie_id").N
F, R = bondkin.PROCESSED_DIR / "fits", []
for f in sorted((F / "ctl18").glob("*/*.json")):
    g = F / "ctl6" / f.parent.name / f.name
    if not g.exists():
        continue
    a, b, m = json.loads(f.read_text()), json.loads(g.read_text()), f.stem
    dt = f.parent.name == "data"
    R.append({"set": f.parent.name, "movie_id": m, "cond": d.condition_id[m] if dt else "",
              "N": int(d.max_multivalency[m] if dt else nt[m]),
              "dObj": a["objective"] - b["objective"], "dLL": a["loglik"] - b["loglik"],
              "delta18": a["delta"], "delta6": b["delta"]})
r = pd.DataFrame(R).sort_values(["set", "N", "dObj"])
r.to_csv(bondkin.REPO_ROOT / "results" / "tables" / "control_n.csv", index=False)
print(r.round(3).to_string(index=False))
