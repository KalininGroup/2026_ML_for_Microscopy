"""Build the evaluation case list: one case per scan, with its data files and its reference.

  exact  references: folders with a known molecule (PTCDA, H2Pc, TOAT_exp, TOAT-Cl-2Br) -> every scan in it
  expert references: pitch scans (CPTsample) matched to Zahl's structures by fraction + scan number
  none:              meteorite and misc scans (the real unknowns; run, but not scored)
Each case gets a fixed dev/test split (by hash), so we tune on dev and report test.

  python scripts/build_benchmark.py            # -> references/benchmark_cases.csv
"""
import argparse, csv, hashlib, re, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hrafm.io import GXSM_NAME, channel_of  # noqa: E402

PITCH = re.compile(r"(CPT|CTP|PP)-(TS|TI)(\d+)", re.I)
PNG_SCAN = re.compile(r"(\d{2,4})(?:-M)?-(X[pm])-.*\.(png|jpe?g)$", re.I)
IMG = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def split_of(case_id: str, test_frac: float = 0.5) -> str:
    h = int(hashlib.sha1(case_id.encode()).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "dev"


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/raw/HRAFM-exp-images")
ap.add_argument("--known", default="references/known_molecules.csv")
ap.add_argument("--expert", default="references/pitch_structures.csv")
ap.add_argument("--out", default="references/benchmark_cases.csv")
a = ap.parse_args()

known = {r["folder"]: r["smiles"] for r in csv.DictReader(open(a.known)) if r.get("smiles")}
expert = defaultdict(list)
if Path(a.expert).exists():
    for r in csv.DictReader(open(a.expert)):
        if r.get("label") and r.get("smiles") and r.get("scan"):
            expert[(r["fraction"], int(r["scan"]))].append(r["smiles"])
else:
    print(f"note: {a.expert} missing - run `make split-cdxml` first; pitch scans will have no reference")

cases = defaultdict(dict)   # (folder, fraction, scan) -> {channel: path}
for f in sorted(Path(a.data).rglob("*")):
    if f.suffix.lower() not in IMG | {".nc"} or "CDXML" in str(f):
        continue
    folder = f.relative_to(a.data).parts[0]
    pm = PITCH.search(f.name)
    gm = GXSM_NAME.match(f.name)
    im = PNG_SCAN.search(f.name) if f.suffix.lower() != ".nc" else None
    if pm:
        frac = ("CTP" if pm[1].upper() in ("CPT", "CTP") else "PP") + "-" + pm[2].upper()
        scan = int(pm[3])
    elif gm:
        frac, scan = "", int(gm["scan"])
    elif im:
        frac, scan = "", int(im.group(1))
    else:
        continue
    d = (gm["dir"] if gm else im.group(2) if im else "Xp")
    if d.lower() != "xp":                          # keep forward scans only
        continue
    if f.suffix == ".nc":
        cases[(folder, frac, scan)].setdefault(channel_of(gm["chan"]) if gm else "df", str(f))
    else:   # prefer Zahl's LoG-filtered PNG crop of the df channel
        cur = cases[(folder, frac, scan)].get("image", "")
        if "freq" in f.name.lower() and ("xlog" in f.name.lower() or not cur):
            cases[(folder, frac, scan)]["image"] = str(f)

rows = []
for (folder, frac, scan), files in sorted(cases.items()):
    cid = f"{frac or folder}-{scan}"
    if folder in known:
        kind, refs = "exact", [known[folder]]
    elif frac and expert.get((frac, scan)):
        kind, refs = "expert", expert[(frac, scan)]
    else:
        kind, refs = "none", []
    rows.append({"case_id": cid, "folder": folder, "fraction": frac, "scan": scan,
                 "df": files.get("df", ""), "current": files.get("current", ""), "topo": files.get("topo", ""),
                 "image": files.get("image", ""), "ref_kind": kind, "ref_smiles": "|".join(refs),
                 "n_refs": len(refs), "split": split_of(cid)})

with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["case_id"]); w.writeheader(); w.writerows(rows)
by = defaultdict(int)
for r in rows:
    by[(r["ref_kind"], r["split"])] += 1
print(f"{len(rows)} cases -> {a.out}")
for k in ("exact", "expert", "none"):
    print(f"  {k:6s}: dev {by[(k, 'dev')]:3d}  test {by[(k, 'test')]:3d}")
print(f"  with current map: {sum(1 for r in rows if r['current'])}, with df .nc: {sum(1 for r in rows if r['df'])}")
