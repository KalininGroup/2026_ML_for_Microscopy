"""Stamp the optics preregistration: sha256 of the protocol and of the input files, with the measured UTC.

Run once before any code reads the Hu reflectance matrix. Refuses to overwrite a stamp whose protocol hash differs.
The input files are hashed as bytes only; no array is opened here.

    python scripts/optics_stamp.py            # write results/optics/prereg_stamp.json
    python scripts/optics_stamp.py --verify   # check that protocol and inputs still match the stamp
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from cascade_hunters.io import data_dir

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "optics"
PROTOCOL = OUT / "PREREG_OPTICS.md"
STAMP = OUT / "prereg_stamp.json"
INPUTS = {
    "hu2025/fig1c.npz": "experiment/hu2025/fig1c.npz",
    "zhang2026/fig2c_mu.npz": "experiment/zhang2026/fig2c_mu.npz",
}
LOCAL = {"results/real/features.json": ROOT / "results" / "real" / "features.json"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current():
    rec = {"protocol_sha256": sha(PROTOCOL), "inputs": {}}
    for key, rel in INPUTS.items():
        rec["inputs"][key] = sha(data_dir() / rel)
    for key, path in LOCAL.items():
        rec["inputs"][key] = sha(path)
    return rec


def stamp_amendment(path):
    """Stamp an amendment written before unblinding: <name>_stamp.json next to it (never overwritten if changed)."""
    path = Path(path)
    out = path.with_name(path.stem.lower() + "_stamp.json")
    rec = {"file": path.name, "sha256": sha(path)}
    if out.exists():
        old = json.loads(out.read_text())
        assert old["sha256"] == rec["sha256"], "amendment changed after it was stamped"
        print("already stamped", old["utc"])
        return
    rec["utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["statement"] = "Written before any value of the Hu dR_over_R0 matrix was read."
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print("stamped", path.name, rec["utc"], rec["sha256"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--amendment", help="stamp an amendment file instead of the protocol")
    args = ap.parse_args()
    if args.amendment:
        stamp_amendment(args.amendment)
        return
    now = current()
    if args.verify:
        old = json.loads(STAMP.read_text())
        ok = old["protocol_sha256"] == now["protocol_sha256"] and old["inputs"] == now["inputs"]
        for extra in sorted(OUT.glob("amendment_*_stamp.json")):
            rec = json.loads(extra.read_text())
            same = sha(OUT / rec["file"]) == rec["sha256"]
            ok = ok and same
            print("amendment", rec["file"], rec["utc"], "MATCH" if same else "MISMATCH")
        print("stamp", old["utc"], "protocol", old["protocol_sha256"][:16], "MATCH" if ok else "MISMATCH")
        sys.exit(0 if ok else 1)
    if STAMP.exists():
        old = json.loads(STAMP.read_text())
        assert old["protocol_sha256"] == now["protocol_sha256"], "protocol changed after it was stamped"
        print("already stamped", old["utc"])
        return
    now["utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    now["statement"] = ("Written before any value of the Hu dR_over_R0 matrix was read: only keys, shapes, axes and "
                        "the finite count had been inspected.")
    STAMP.write_text(json.dumps(now, indent=2, sort_keys=True) + "\n")
    print("stamped", now["utc"], now["protocol_sha256"])


if __name__ == "__main__":
    main()
