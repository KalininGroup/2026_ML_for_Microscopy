"""Creates or checks data/raw/MANIFEST.csv (path, size, SHA-256, registration date, source).

Usage:  python scripts/fase1_manifest.py crear      -> writes the manifest
        python scripts/fase1_manifest.py verificar  -> checks that data/raw has not changed (includes the BNL Box data,
                                                       registered in data/processed/bnlbox_2026_MANIFEST.csv)
"""
import csv, datetime, hashlib, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1] / "data/raw"
MAN = ROOT / "MANIFEST.csv"
ORIGEN = {"zenodo_18891055": "https://doi.org/10.5281/zenodo.18891055 (CC-BY-4.0)"}
EXTRA = [(ROOT.parents[0] / "processed/bnlbox_2026_MANIFEST.csv", "bnlbox_2026")]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name not in ("MANIFEST.csv", ".gitkeep"))
if sys.argv[1] == "crear":
    hoy = datetime.date.today().isoformat()
    with open(MAN, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "bytes", "sha256", "fecha_registro", "origen"])
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            org = ORIGEN.get(rel.split("/")[0], "desconocido")
            if "/MurchisonAcetonHRAFMMaps/" in rel:
                org += " · extraído de MurchisonAcetonHRAFMMaps.zip"
            w.writerow([rel, p.stat().st_size, sha(p), hoy, org])
    print(f"{len(files)} archivos registrados en {MAN}")
else:
    ref = {r["ruta"]: r for r in csv.DictReader(open(MAN))}
    # Datos añadidos después (2026-12-16): su manifiesto vive en data/processed para no escribir en data/raw
    for extra_man, carpeta in EXTRA:
        if extra_man.exists():
            for r in csv.DictReader(open(extra_man)):
                rel = f"{carpeta}/{r['ruta_relativa_a_data_raw_bnlbox_2026']}"
                ref[rel] = {"ruta": rel, "sha256": r["sha256"]}
    now = {p.relative_to(ROOT).as_posix(): p for p in files}
    falt, extra = set(ref) - set(now), set(now) - set(ref)
    mal = [k for k in set(ref) & set(now) if sha(now[k]) != ref[k]["sha256"]]
    print(f"registrados {len(ref)} | presentes {len(now)} | faltan {len(falt)} | nuevos {len(extra)} | alterados {len(mal)}")
    sys.exit(1 if (falt or extra or mal) else 0)
