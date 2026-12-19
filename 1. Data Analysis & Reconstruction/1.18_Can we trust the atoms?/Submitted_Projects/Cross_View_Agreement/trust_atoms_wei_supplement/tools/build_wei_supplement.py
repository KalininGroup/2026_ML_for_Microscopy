"""Assemble trust_atoms_wei_supplement/ (separate from the core package and the replication supplement),
write WEI_MANIFEST.json and zip it. Copies only; the frozen project and michack3_wei are read-only here.
The prepared Wei NPZ images are not redistributed: they are regenerated from wei_atom.h5 by scripts/w01_import_wei.py."""
import hashlib, json, shutil, sys, zipfile, datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
WEI = BASE.parent / "michack3_wei"
OUT = BASE / "trust_atoms_wei_supplement"
ZIP = BASE / "trust_atoms_wei_supplement.zip"
V4 = "bc48798089c99f53e80d76dc8cfe73ebaa6a6d489e058f02bfc7997b2cf7e651"

INCLUDE = [
    "config/wei_protocol.json", "config/wei_protocol.sha256",
    "scripts/w01_import_wei.py", "scripts/w02_metadata.py", "scripts/w03_overlay_check.py",
    "scripts/w03b_overlay_zoom.py", "scripts/w04_wei_eval.py", "scripts/w05_compare.py",
    "scripts/as_run/w01_import_wei.py", "scripts/as_run/w02_metadata.py", "scripts/as_run/w04_wei_eval.py",
    "scripts/as_run/SHA256SUMS.txt",
    "logs/w01_import.json", "logs/w02_metadata.json", "logs/w03_overlay_review.json",
    "logs/w04_run1_aborted.log", "logs/w04_run1_view_predictions.sha256", "logs/w04_run.log",
    "data/wei_metadata.csv", "data/prepared/wei-experimental/manifest.csv", "data/prepared/wei-experimental/metadata.json",
    "outputs/overlay_check/overlay_proxy.csv", "outputs/overlay_check/zoom_check.png", "outputs/addendum/fig_wei_scores.png",
    *[f"outputs/overlay_check/contact_sheet_{i}.png" for i in range(1, 5)],
]
TREES = ["outputs/wei_eval"]  # full evaluation outputs (predictions, official per-image evaluation, results)
EXTRA = {"deliverables/WEI_ADDENDUM.pdf": BASE / "_tools" / "_wei_addendum.pdf",
         "WEI_SUPPLEMENT_README.md": BASE / "_tools" / "_wei_readme.md",
         "tools/build_wei_addendum.py": BASE / "_tools" / "build_wei_addendum.py",
         "tools/build_wei_supplement.py": BASE / "_tools" / "build_wei_supplement.py"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


if OUT.exists():
    shutil.rmtree(OUT)
for rel in INCLUDE:
    (OUT / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(WEI / rel, OUT / rel)
for t in TREES:
    shutil.copytree(WEI / t, OUT / t)
for rel, src in EXTRA.items():
    (OUT / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, OUT / rel)
files = {p.relative_to(OUT).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
         for p in sorted(OUT.rglob("*")) if p.is_file()}
man = {"package": "trust_atoms_wei_supplement",
       "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "relation": "post-freeze supplement; the frozen v4 project and the core submission package are unchanged",
       "freeze_v4_manifest_sha256": V4,
       "wei_protocol_sha256": sha(WEI / "config/wei_protocol.json"),
       "n_files": len(files), "total_bytes": sum(v["bytes"] for v in files.values()), "files": files}
(OUT / "WEI_MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
if ZIP.exists():
    ZIP.unlink()
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, "trust_atoms_wei_supplement/" + p.relative_to(OUT).as_posix())
# verify: re-read zip members against the manifest
with zipfile.ZipFile(ZIP) as z:
    bad = [n for n, v in files.items() if hashlib.sha256(z.read("trust_atoms_wei_supplement/" + n)).hexdigest() != v["sha256"]]
    n_members = len(z.namelist())
print(json.dumps({"files": len(files), "zip_members": n_members, "zip_bytes": ZIP.stat().st_size,
                  "zip_sha256": sha(ZIP), "manifest_mismatches": bad}, indent=1))
sys.exit(1 if bad or n_members != len(files) + 1 else 0)
