"""Run the official, unmodified starter Wei importer (commit cd3a286) into michack3_wei/data/prepared.
Run with the separate import venv: wei_import/Scripts/python.exe -I -B scripts/w01_import_wei.py"""
import json, sys, warnings
from pathlib import Path
W = Path(__file__).resolve().parents[1]
STARTER_SRC = W.parent / "michack3" / "starter" / "src"
sys.path.insert(0, str(STARTER_SRC))
from atoms_challenge import prepare  # noqa: E402
SRC = W.parent / "wei_atom.h5"
OUT = W / "data" / "prepared" / "wei-experimental"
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
(W / "logs").mkdir(exist_ok=True)
(W / "logs" / "w01_import.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in rec.items() if k != "warnings"}, indent=1))
sys.exit(0 if ok else 2)
