"""Read-only distribution check for an extracted copy."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
files=json.loads((root/'manifest.json').read_bytes())['files']
for nm,h in files.items():
    p=(root/nm).resolve()
    if not p.is_relative_to(root) or not p.is_file() or sha(p)!=h:raise SystemExit('Mismatch: '+nm)
print(len(files),'packaged files verified. Additional local files are ignored.')
