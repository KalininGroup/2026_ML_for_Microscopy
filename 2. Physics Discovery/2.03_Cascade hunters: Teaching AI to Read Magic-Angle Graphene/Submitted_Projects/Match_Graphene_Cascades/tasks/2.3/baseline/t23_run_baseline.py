"""2.3 Cascade hunters: re-run the organisers' Baseline matcher on the dev split and write a CSV for the local scorer."""
import csv, time, collections
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
t = time.time(); b = Baseline(); print(f"baseline built from {len(b.cand)} theory cascades in {time.time()-t:.1f}s")
ids = ch.pseudo_ids("dev"); rows = []; lev = collections.Counter()
t = time.time()
for pid in ids:
    pe = ch.load_pseudo(pid, "dev"); lev[pe["meta"]["level"]] += 1
    p = b.predict(pe["didv"], pe["gate"]); rows.append(dict(id=pid, theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"]))
print(f"predicted {len(ids)} dev pseudo-experiments in {time.time()-t:.1f}s; levels {dict(lev)}; didv shape {pe['didv'].shape}")
with open("t23_my_dev.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "theta", "eps", "w0w1"]); w.writeheader(); w.writerows(rows)
tl = collections.Counter(ch.load_pseudo(i, "test")["meta"].get("level") for i in ch.pseudo_ids("test"))
print("test split:", len(ch.pseudo_ids("test")), "ids; levels", dict(tl), "; meta keys", sorted(ch.load_pseudo(ch.pseudo_ids("test")[0], "test")["meta"].keys()))
