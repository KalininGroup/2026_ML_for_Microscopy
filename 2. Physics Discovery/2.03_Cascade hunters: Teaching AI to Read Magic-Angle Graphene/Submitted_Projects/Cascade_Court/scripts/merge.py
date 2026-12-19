"""Merge shard outputs of fit_set.py:  python scripts/merge.py runs/dev.json runs/dev_s0.json runs/dev_s1.json"""
import json, sys
out, parts = sys.argv[1], sys.argv[2:]
D = [json.load(open(p)) for p in parts]
assert all(d["names"] == D[0]["names"] for d in D)
rows = [r for d in D for r in d["rows"]]
json.dump(dict(names=D[0]["names"], labels=D[0]["labels"], rows=rows), open(out, "w"))
print(f"{out}: {len(rows)} maps")
