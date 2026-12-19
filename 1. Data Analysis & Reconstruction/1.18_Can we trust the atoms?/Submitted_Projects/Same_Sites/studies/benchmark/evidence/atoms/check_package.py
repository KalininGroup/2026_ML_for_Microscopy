"""Check the bundle and source lock without reading raw microscope files."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
def verify(folder,name,h):
    f=(folder/name).resolve()
    if not f.is_relative_to(folder) or not f.is_file():raise ValueError(name)
    with f.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=h:raise ValueError('File mismatch '+name)
def doc(n):return json.loads((root/n).read_bytes())
manifest=(root/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
for line in manifest:
    h,n=line.split('  ',1)
    verify(root,n,h)
lock=doc('frozen.json')
receipt=doc('results/receipt.json')
verify(root,'frozen.json',receipt['lock'])
for field,path in [('sources',root),('development',root/'development')]:
    for n,h in lock[field].items():verify(path,n,h)
for n,h in doc('pinned.json')['hashes'].items():verify(root,n,h)
for n,h in receipt['hashes'].items():verify(root/'results',n,h)
print('Verified',len(manifest),'files, including all pinned source, decision and test records.')
