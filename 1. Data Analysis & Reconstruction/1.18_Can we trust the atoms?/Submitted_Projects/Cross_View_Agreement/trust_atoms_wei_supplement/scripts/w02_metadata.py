"""Read-only extraction of the Wei HDF5 metadata table for the imported (experimental) keys, using the
starter's restricted load_names exactly as the importer does. Records every field; no images or labels read.
Optional path arguments (portability edit after the run; defaults = original paths): --core DIR (frozen project or
extracted trust_atoms_submission), --h5 FILE, --manifest FILE (w01 output manifest.csv), --out-csv FILE, --log FILE.
The as-run version is kept in scripts/as_run/."""
import argparse, csv, json, sys
from pathlib import Path
W = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--core", type=Path, default=W.parent / "michack3")
ap.add_argument("--h5", type=Path, default=W.parent / "wei_atom.h5")
ap.add_argument("--manifest", type=Path, default=W / "data/prepared/wei-experimental/manifest.csv")
ap.add_argument("--out-csv", type=Path, default=W / "data" / "wei_metadata.csv")
ap.add_argument("--log", type=Path, default=W / "logs" / "w02_metadata.json")
A = ap.parse_args()
sys.path.insert(0, str(A.core.resolve() / "starter" / "src"))
import h5py  # noqa: E402
from atoms_challenge.restricted_pickle import load_names  # noqa: E402
keys = {r["image_id"][4:] for r in csv.DictReader(A.manifest.open(encoding="utf-8"))}
out = []
with h5py.File(A.h5, "r") as f:
    table = f["metadata/table"]
    numbers = load_names(table.attrs["values_block_0_kind"]); strings = load_names(table.attrs["values_block_1_kind"])
    for row in table:
        meta = dict(zip(numbers, map(float, row["values_block_0"]), strict=True))
        meta.update(zip(strings, [x.decode().rstrip("\x00") for x in row["values_block_1"]], strict=True))
        if meta["key"] in keys:
            out.append(meta)
fields = sorted({k for m in out for k in m})
with A.out_csv.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(out)
string_fields = strings
pick = next((s for s in string_fields if "material" in s.lower()), None) \
    or next((s for s in string_fields if "sample" in s.lower() or "name" in s.lower()), None)
rec = {"n_rows": len(out), "numeric_fields": numbers, "string_fields": strings, "stratum_field": pick or "pixel_size_nm (fallback)"}
A.log.write_text(json.dumps(rec, indent=2), encoding="utf-8")
print(json.dumps(rec, indent=1))
