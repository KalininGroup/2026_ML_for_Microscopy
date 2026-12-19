"""Join the per-microscope results of one test into one file: combine.py <name, e.g. v6_fresh> <output json>"""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parts = [json.loads((root / "runs" / f"{sys.argv[1]}_{g}" / "result.json").read_text()) for g in ("tem300", "tem200", "sem")]
per = {k: v for p in parts for k, v in p["per_gui"].items()}
out = dict(score=sum(per.values()) / 3, parse_score=sum(p["parse_score"] for p in parts) / 3, level=parts[0]["level"], per_gui=per, runs=[r for p in parts for r in p["runs"]])
t = [r for r in out["runs"] if r["task"] != "parse_gui"]
Path(sys.argv[2]).write_text(json.dumps(out, indent=1).replace(str(root) + "/", ""))
print("score %.3f, reading %.3f, tasks passed %d of %d" % (out["score"], out["parse_score"], sum(r["ok"] is True for r in t), len(t)))
