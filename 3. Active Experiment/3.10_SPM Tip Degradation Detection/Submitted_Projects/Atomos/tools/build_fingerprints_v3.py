"""Build fingerprint v3 rows for the classifier bake-off (damaged scans only).

Rows:
  kind "onset+K" (K = 30, 80, 150, 250): pretend alarm at true onset + K, every
      damaged train AND val scan (training rows / val at known delays)
  kind "v1": v1's real alarm line (runs/v1_<split>, tau 0.6007...), damaged scans
      where it fired at or after the onset, plus premature ones (the classifier
      still has to name a class there; the official scorer counts it).
The fingerprint itself is always computed from the whole scan at the last line
(as the detector will); the anchor only sets the 'after' window.

Usage: python tools/build_fingerprints_v3.py [--workers 4]
Output: cache/fp3.npz with F (rows x V3_NAMES), names, scan_id, split, cls,
        kind, anchor, first_obs, sample (sample = analysis only).
"""
import argparse, json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from team.fingerprint import V3_NAMES, fingerprint_v3  # noqa: E402

TAU_V1 = 0.6007161235940992
OFFSETS = (30, 80, 150, 250)


def jobs():
    out = []
    for e in json.loads((ROOT / "cache" / "rows" / "index.json").read_text()):
        if e["degradation_class"] == 0:
            continue
        on = e["onset_line"]
        anchors = [(f"onset+{k}", min(on + k, 1023)) for k in OFFSETS]
        p = np.load(ROOT / "runs" / f"v1_{e['split']}" / f"{e['scan_id']}.npz")["p_deg"]
        hit = np.flatnonzero(p >= TAU_V1)
        if hit.size:
            anchors.append(("v1", int(hit[0])))
        out.append((e, anchors))
    return out


def one(job):
    e, anchors = job
    warnings.simplefilter("ignore", RuntimeWarning)
    d = np.load(ROOT / "cache" / "rows" / f"{e['scan_id']}.npz")
    feats = np.load(ROOT / "cache" / f"features_{e['split']}.npz")
    i = int(np.flatnonzero(feats["scan_id"] == e["scan_id"])[0])
    rows = []
    for kind, a in anchors:
        f = fingerprint_v3(d["trace"], d["retrace"], feats["X"][i], float(d["pixel_size_nm"]), a)
        rows.append((e["scan_id"], e["split"], e["degradation_class"], kind, a,
                     e["first_observable_line"], e["sample_category"], f))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    js = jobs()
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(one, js) for r in rs]
    print(f"{len(rows)} fingerprints from {len(js)} scans in {time.time() - t0:.0f} s")
    cols = list(zip(*rows))
    np.savez(ROOT / "cache" / "fp3.npz", F=np.array(cols[7]), names=np.array(V3_NAMES),
             scan_id=np.array(cols[0]), split=np.array(cols[1]), cls=np.array(cols[2]),
             kind=np.array(cols[3]), anchor=np.array(cols[4]), first_obs=np.array(cols[5]),
             sample=np.array(cols[6]))
    kinds, counts = np.unique(cols[3], return_counts=True)
    print("rows per kind:", dict(zip(kinds.tolist(), counts.tolist())))


if __name__ == "__main__":
    main()
