from pathlib import Path
import argparse, csv, shutil, hashlib

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "WSe2"
p = argparse.ArgumentParser()
p.add_argument("--source", required=True, type=Path, help="Original WSe2 folder containing image, label, bbox")
a = p.parse_args()
source = a.source.resolve()
if source == DEST.resolve() or DEST.resolve() in source.parents or source in DEST.resolve().parents:
    raise SystemExit("Source and destination must be separate folders.")
with (DEST / "split.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
mapping = {int(r["image_id"]): r["split"] for r in rows}
assert len(rows) == 107 and set(mapping) == set(range(1,108))
assert [list(mapping.values()).count(s) for s in ("train","validation","test")] == [75,11,21]
plan = []
for kind, ext in (("image",".png"),("label",".png"),("bbox",".txt")):
    folder = source / kind
    if not folder.is_dir(): raise SystemExit(f"Missing folder: {folder}")
    found = {}
    for f in folder.iterdir():
        if f.is_file() and f.suffix.lower() == ext and f.stem.isdigit():
            i = int(f.stem)
            if i in found: raise SystemExit(f"Duplicate ID in {folder}: {i}")
            found[i] = f
    if set(found) != set(mapping):
        raise SystemExit(f"{kind}: missing IDs {sorted(set(mapping)-set(found))}; unexpected IDs {sorted(set(found)-set(mapping))}")
    for i, f in found.items():
        plan.append((i, kind, f, DEST / mapping[i] / kind / f.name))
def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
expected = {dst for _,_,_,dst in plan}
for s in ("train","validation","test"):
    for k in ("image","label","bbox"):
        folder = DEST/s/k
        for f in folder.glob("*"):
            if f not in expected: raise SystemExit(f"Unexpected existing file: {f}")
for i,k,src,dst in plan:
    if dst.exists() and digest(src)!=digest(dst): raise SystemExit(f"Conflicting file: {dst}")
for i,k,src,dst in plan:
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists(): shutil.copy2(src,dst)
    if digest(src)!=digest(dst): raise SystemExit(f"Copy verification failed: {dst}")
with (DEST/"inventory.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f); w.writerow(["image_id","split","kind","relative_path","sha256"])
    for i,k,src,dst in sorted(plan): w.writerow([i,mapping[i],k,dst.relative_to(DEST).as_posix(),digest(dst)])
for s in ("train","validation","test"):
    print(s, list(mapping.values()).count(s), "images + corresponding labels and bbox")
print("Verified",len(plan),"files. Original dataset unchanged.")
