"""Write FREEZE_MANIFEST.json: SHA-256 of all code, configuration, documentation, notebook,
results, figures, tables, data manifests and logs of the submission package.

    python -I -B scripts/make_freeze_manifest.py            # write manifest (+ .sha256)
    python -I -B scripts/make_freeze_manifest.py --verify   # re-hash and compare with the manifest

Large prediction CSV trees (outputs/*/methods, outputs/*/final, view caches) are covered
indirectly: Path B (scripts/reproduce_all.py) recomputes and byte-compares them. Input data:
data/dataset_hashes.csv (included) holds a per-file SHA-256 for each of the 370 original-benchmark
NPZs. The 5640 replication NPZs have NO per-file hash. Only the replication manifest and its
summary integrity checks (logs/replication_integrity.json) are included, so a modified replication
NPZ would not be detected by --verify.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "FREEZE_MANIFEST.json"
GLOBS = ["*.md", "config/*", "src/trust_atoms/*.py", "scripts/*.py", "tests/*.py", "notebooks/*.ipynb",
         "outputs/*.json", "outputs/*.md", "outputs/validation/*.json", "outputs/validation/*.csv",
         "outputs/synthetic_test/per_image_final.csv", "outputs/synthetic_test/column_level.csv",
         "outputs/experimental/per_image_final.csv", "outputs/experimental/column_level.csv",
         "outputs/replication/replication_results.json", "outputs/replication/per_image_final.csv",
         "outputs/posthoc/*.json", "outputs/tables/*.csv", "outputs/figures/*", "outputs/figures_supplementary/*",
         "outputs/regression_experimental/*", "data/*.csv", "data/*.txt", "data/prepared/*/manifest.csv",
         "data/prepared/*/metadata.json", "logs/*", "reproduction/full_check/reproduction_report.json",
         "starter/src/atoms_challenge/*.py"]
EXCLUDE = {"FREEZE_MANIFEST.json", "FREEZE_MANIFEST.sha256"}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def collect():
    files = sorted({p for g in GLOBS for p in ROOT.glob(g) if p.is_file() and p.name not in EXCLUDE},
                   key=lambda p: str(p.relative_to(ROOT)).lower())
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in files}


ap = argparse.ArgumentParser()
ap.add_argument("--verify", action="store_true")
a = ap.parse_args()
if a.verify:
    m = json.loads(MAN.read_text(encoding="utf-8"))
    now = collect()
    bad = {k: "changed" for k, h in m["files"].items() if now.get(k) != h and k in now}
    bad.update({k: "missing" for k in m["files"] if k not in now})
    bad.update({k: "new (not in manifest)" for k in now if k not in m["files"]})
    print(json.dumps({"n_files": len(m["files"]), "problems": bad, "status": "PASS" if not bad else "FAIL"}, indent=2))
    sys.exit(0 if not bad else 1)

starter_status = subprocess.check_output(["git", "-C", str(ROOT / "starter"), "status", "--porcelain", "--ignored"], text=True)
starter_head = subprocess.check_output(["git", "-C", str(ROOT / "starter"), "rev-parse", "HEAD"], text=True).strip()
manifest = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "frozen_config_sha256": sha(ROOT / "config/frozen_config.json"),
            "replication_protocol_sha256": sha(ROOT / "config/replication_protocol.json"),
            "starter_commit": starter_head, "starter_worktree_clean": starter_status == "",
            "python": sys.version, "n_files": 0, "files": collect()}
manifest["n_files"] = len(manifest["files"])
MAN.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
(ROOT / "FREEZE_MANIFEST.sha256").write_text(f"{sha(MAN)}  FREEZE_MANIFEST.json\n", encoding="utf-8")
print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2), "\nmanifest sha256:", sha(MAN))
