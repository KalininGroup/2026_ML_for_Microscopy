import json, sys; from pathlib import Path; from collections import defaultdict
g = defaultdict(list)
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    r = json.loads(f.read_text())
    if "error" in r: print(r["frame"], "ERROR", r["error"].strip().splitlines()[-1]); g[r["sample"]].append(0); continue
    g[r["sample"]].append(r["score"]); F = lambda v: "  -  " if v is None else "%+.2f" % v
    print("%-27s %+.3f (perfect %.2f) obj %s amo %s seam %4.1f corr %.4f>%.4f rms %.3f mean %.3f/%.3f t %5.1f/%5.1f k %s" % (r["frame"], r["score"], r["perfect"], F(r["obj"]), F(r["amo"]),
          r["seam"], *r["corr"], r["rms"], *r["mean"], r["t"], r["t_truth"], " ".join("%.1f>%.1f" % tuple(k) for k in r["k"][:6])))
m = {s: sum(v) / len(v) for s, v in g.items()}
print("\nmean over %d specimens: %.4f" % (len(m), sum(max(v, 0) for v in m.values()) / 17))
