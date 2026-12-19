import json, sys; from pathlib import Path; from collections import defaultdict
g = defaultdict(lambda: defaultdict(list))
for f in sorted(Path(sys.argv[1]).glob("*.json")): v, s, q = f.stem.split("__"); g[v][s] += json.loads(f.read_text())["cases"]
for v in g:
    for s, rs in g[v].items(): print("  %-24s" % s, "  ".join("%+.2f (%.2f>%.2f /nm, %.0f s vs %.0f s)%s" % (r["improvement"], r.get("k_input", 0), r.get("k_solution", 0), r["solution_seconds"], r["twin_seconds"], r.get("note", "")) for r in rs))
    m = [max(0, sum(r["improvement"] for r in rs) / len(rs)) for rs in g[v].values()]; print("==", v, "MEAN over %d specimens: %.4f" % (len(m), sum(m) / 17))
