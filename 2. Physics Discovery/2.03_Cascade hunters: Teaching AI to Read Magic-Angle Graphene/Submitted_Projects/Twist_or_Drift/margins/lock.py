"""Write LOCK.json once: digests of the protocol, the code, the fitter and the inputs, with the UTC time of the machine.

Usage: python lock.py --offgrid DIR --boundary DIR        (refuses to overwrite an existing lock)
       python lock.py --offgrid DIR --boundary DIR --check (compares the current files with the lock)
"""
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import mcommon as mc
import chid.fit, chid.posterior, chid.render, chreal.library
from cascade_hunters.io import data_dir

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--offgrid", required=True); ap.add_argument("--boundary", required=True); ap.add_argument("--check", action="store_true")
a = ap.parse_args()
cur = dict(
    sha256={n: mc.sha256(HERE / n) for n in ("PREREG.md", "mcommon.py", "run_test.py", "analyze.py", "pilot.py", "pilot.json")},
    fitter={m.__name__: mc.sha256(m.__file__) for m in (chid.fit, chid.posterior, chid.render, chreal.library)},
    inputs={},
)
for m in mc.MATERIALS:
    if m["kind"] == "offgrid":
        cur["inputs"][m["key"]] = mc.sha256(Path(a.offgrid) / m["src"])
    elif m["kind"] == "boundary":
        cur["inputs"][m["key"]] = mc.sha256(Path(a.boundary) / m["src"])
    elif m["kind"] == "qmc":
        cur["inputs"][m["key"]] = mc.sha256(data_dir() / "theory/qmc" / m["src"])
    else:
        cur["inputs"][m["key"]] = m["src"]
f = HERE / "LOCK.json"
if a.check:
    lock = json.loads(f.read_text())
    bad = [(k, n) for k in ("sha256", "fitter", "inputs") for n in cur[k] if cur[k][n] != lock[k].get(n)]
    print("lock", lock["utc"], "MATCH" if not bad else f"MISMATCH {bad}")
    sys.exit(1 if bad else 0)
if f.exists():
    raise SystemExit("LOCK.json exists; it is written once")
cur.update(utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), seed=mc.SEED, boot_seed=mc.BOOT_SEED,
           threshold=mc.THRESH, tolerance_deg=0.02, n_fits=sum(len(k) * 2 for k, _ in mc.GROUPS.values()) * len(mc.CONDITIONS),
           blocks=[list(c) for c in mc.CONDITIONS], windows=mc.WINDOWS, bias_half_width_mV=mc.BIAS_HALF)
f.write_text(json.dumps(cur, indent=1))
print("locked", cur["utc"], "PREREG", cur["sha256"]["PREREG.md"][:16], "fits", cur["n_fits"])
