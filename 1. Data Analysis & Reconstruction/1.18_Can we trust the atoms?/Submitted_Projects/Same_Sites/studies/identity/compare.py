from pathlib import Path
import hashlib,sys
expected=Path(__file__).parent/'outputs'
actual=Path(sys.argv[1]).resolve()
if actual==expected.resolve():raise SystemExit('Choose the new replay folder')
files=[f.relative_to(expected)for f in expected.rglob('*')if f.is_file()and f.name not in ['trained.json','predictions.json','scored.json']]
def digest(p):
    with p.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
bad=[str(f)for f in files if not (actual/f).is_file() or digest(expected/f)!=digest(actual/f)]
print(len(files)-len(bad),'of',len(files),'numerical files reproduced byte for byte')
if bad:raise SystemExit(str(bad))
