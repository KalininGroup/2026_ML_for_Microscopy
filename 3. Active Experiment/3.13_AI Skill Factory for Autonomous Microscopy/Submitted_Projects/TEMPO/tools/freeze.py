#!/usr/bin/env python3
"""Record the frozen submission: skills/ hashes, which profile they target, and the upstream commits. results/FROZEN.json"""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
h = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "skills").glob("*.py"))}
rel = {}
for r in ("V5", "V5.1-public"):
    m = ROOT / "releases" / r / "SHA256SUMS"
    if m.exists():
        rel[r] = {l.split()[1].split("/")[-1]: l.split()[0] for l in m.read_text().splitlines() if l.strip()}
match = [r for r, m in rel.items() if m == h]
c2 = h.get("center_c2_aperture.py", "")
target = "public-2286959" if c2 == rel.get("V5.1-public", {}).get("center_c2_aperture.py") else "pinned-d6834ac" if c2 == rel.get("V5", {}).get("center_c2_aperture.py") else "unknown"
out = dict(frozen=time.strftime("%Y-%m-%dT%H:%M:%S%z"), release=match[0] if match else "custom", c2_profile=target, skills=h,
           profiles=json.loads((ROOT / "compat" / "profiles.json").read_text())["profiles"])
(ROOT / "results" / "FROZEN.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("release", "c2_profile")}), "-> results/FROZEN.json")
if len(h) != 5:
    sys.exit("skills/ must contain exactly five files")
