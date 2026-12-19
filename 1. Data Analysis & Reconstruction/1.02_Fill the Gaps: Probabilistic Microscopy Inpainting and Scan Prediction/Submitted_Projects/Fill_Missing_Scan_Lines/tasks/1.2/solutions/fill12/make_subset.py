"""Rebuild the 24-image 1.2 test subset (random.seed(0) draw from the 590 images) into run12/clean.
usage (repo root): .venv-shared/bin/python recon-a/fill12/make_subset.py [variant]"""
import random, shutil, sys
from pathlib import Path
src = Path('recon-a/data12/Images'); dst = Path('recon-a/run12/clean')
files = sorted(p for p in src.iterdir() if p.suffix.lower() in ('.png', '.tif', '.tiff'))
assert len(files) == 590, len(files)
variant = sys.argv[1] if len(sys.argv) > 1 else 'sample'
random.seed(0)
if variant == 'sample':
    pick = random.sample(files, 24)
elif variant == 'shuffle':
    f = list(files); random.shuffle(f); pick = f[:24]
dst.mkdir(parents=True, exist_ok=True)
for p in dst.iterdir(): p.unlink()
for p in pick: shutil.copy2(p, dst / p.name)
print(len(pick), [p.name for p in pick][:5])
