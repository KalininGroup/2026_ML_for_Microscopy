import json, sys; from pathlib import Path; from collections import defaultdict
g = defaultdict(lambda: defaultdict(list)); tm = defaultdict(list)
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    v, s, q = f.stem.split("__"); r = json.loads(f.read_text())["cases"][0]; g[v][s].append(r)
for v in g:
    print("==", v)
    for s, rs in g[v].items(): print("  %-24s" % s, "  ".join("%.3f (obj %s amo %s S %.1f, %.0f s / %.2f GB, multislice %.0f s)%s" % (r["score"], *["-" if r.get(k) is None else "%.2f" % r[k] for k in ("objects", "amorphous")], r.get("seam_statistic", -1), r["solution_seconds"], r["solution_peak_gb"], r["multislice_seconds"], r.get("note", "")) for r in rs))
    m = [max(0, sum(r["score"] for r in rs) / len(rs)) for rs in g[v].values()]; a = [r for rs in g[v].values() for r in rs]
    print("  MEAN over %d specimens: %.4f   total time: solution %.0f s, multislice %.0f s" % (len(m), sum(m) / 17, sum(r["solution_seconds"] for r in a), sum(r["multislice_seconds"] for r in a)))
