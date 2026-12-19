"""Run the official, unmodified starter Wei importer (commit cd3a286) into michack3_wei/data/prepared.
Run with the separate import venv: wei_import/Scripts/python.exe -I -B scripts/w01_import_wei.py
Optional path arguments (portability edit after the run; defaults = the paths used in the original run):
  --core DIR  frozen project root containing starter/src (default ../michack3; or the extracted trust_atoms_submission)
  --h5 FILE   wei_atom.h5 (default ../wei_atom.h5)   --out DIR  prepared output (default data/prepared/wei-experimental)
  --log FILE  import log (default logs/w01_import.json)
The as-run version is kept in scripts/as_run/."""
import argparse, json, sys, warnings
from pathlib import Path
W = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--core", type=Path, default=W.parent / "michack3")
ap.add_argument("--h5", type=Path, default=W.parent / "wei_atom.h5")
ap.add_argument("--out", type=Path, default=W / "data" / "prepared" / "wei-experimental")
ap.add_argument("--log", type=Path, default=W / "logs" / "w01_import.json")
A = ap.parse_args()
STARTER_SRC = A.core.resolve() / "starter" / "src"
sys.path.insert(0, str(STARTER_SRC))
from atoms_challenge import prepare  # noqa: E402
SRC = A.h5.resolve()
OUT = A.out.resolve()
SHA = "1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f"
assert not OUT.exists(), "output exists; refusing to overwrite"
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = prepare.wei(SRC, OUT, SHA)
meta = json.loads((OUT / "metadata.json").read_text(encoding="utf-8"))
rows = (OUT / "manifest.csv").read_text(encoding="utf-8").strip().splitlines()[1:]
rec = {"result": str(result), "warnings": [str(w.message) for w in caught], "n_images": len(rows),
       "matches_audited_snapshot": meta.get("matches_audited_snapshot"),
       "excluded_keys": [e["key"] for e in meta.get("excluded_records", [])],
       "python": sys.version, "executable": sys.executable,
       "numpy": __import__("numpy").__version__, "h5py": __import__("h5py").__version__}
ok = (rec["n_images"] == 94 and rec["matches_audited_snapshot"] is True
      and rec["excluded_keys"] == [f"{i:04d}" for i in range(145, 155)])
rec["integrity_ok"] = ok
A.log.parent.mkdir(parents=True, exist_ok=True)
A.log.write_text(json.dumps(rec, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in rec.items() if k != "warnings"}, indent=1))
sys.exit(0 if ok else 2)
