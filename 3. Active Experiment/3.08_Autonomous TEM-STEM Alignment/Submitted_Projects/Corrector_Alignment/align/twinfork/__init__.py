# Connect to our TEM-view fork (vendor/TEM-view-coherence, branch coherence-scan): the Ronchigram uses the
# profile's sourceSize, and a 4D scan is one call. Same Microscope API as temview_kit.connect(); the kit's
# patches are applied to the fork the same way.
import os, sys, base64
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "TEM-view-coherence"
DRIVER = Path(__file__).with_name("driver.mjs")
sys.path.insert(0, str(ROOT / "vendor" / "TEM-view-hackathon-2026" / "kit"))


def connect():
    os.environ["TEMVIEW_ROOT"] = str(FORK)
    import temview_kit as K
    orig = K.Path.with_name
    # the kit starts the driver next to its own module; point it at ours
    K.Path.with_name = lambda self, name: DRIVER if name == "driver.mjs" else orig(self, name)
    try:
        m = K.connect()
    finally:
        K.Path.with_name = orig
    return m


def scan4d(m, ns=64, step=2, bin=8, drift=(0, 0)):
    """(ns, ns, nb, nb) float32 scan from the fork, and its step in A. drift: grid px (y, x) over the scan."""
    r = m._t.call("ronch_scan4d", {"ns": ns, "step": step, "bin": bin, "drift": [float(v) for v in drift]})
    raw = r["data"]
    b = base64.b64decode(raw["$bytes"]) if isinstance(raw, dict) else raw
    a = np.frombuffer(b, np.float32).reshape(r["ns"], r["ns"], r["nb"], r["nb"])
    return a, r["stepA"]
