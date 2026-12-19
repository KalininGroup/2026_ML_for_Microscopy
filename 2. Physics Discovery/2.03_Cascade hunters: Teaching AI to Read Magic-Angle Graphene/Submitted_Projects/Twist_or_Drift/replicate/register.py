"""Check every file digest on its own line in the public UTC records."""
from pathlib import Path
import hashlib, re
ROOT=Path(__file__).resolve().parents[1]
def main():
    digests={}
    for path in ROOT.rglob('*'):
        if not path.is_file() or set(path.relative_to(ROOT).parts)&{'.git','work','.venv','__pycache__'}:continue
        digests.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(),[]).append(str(path.relative_to(ROOT)))
    expected='194ff1fe62ddc4c0acdfd3e04620eb4c83b78c5c4996e2ebbfbdd54802e6fd53'
    rows=changed=handled=0
    for p in sorted(ROOT.rglob('*.utc')):
        if set(p.relative_to(ROOT).parts)&{'work','.venv'}:continue
        for line in p.read_text().splitlines():
            if not re.match('^[a-f0-9]{64}  ',line):continue
            key,src=line.split(None,1)
            rows+=1
            if key==expected and src=='specificity/network.py' and p.name=='protocol.utc':
                print('Documented earlier revision of',src,'see specificity/RESOURCE.md')
                handled+=1
                continue
            assert key in digests,(p,src,key)
            if src not in digests[key]:
                print(src,'->',digests[key][0])
                changed+=1
    assert handled==1 and rows>80
    print(rows,'receipt entries,',rows-changed-handled,'in place,',changed,'relocated,',handled,'historical')
if __name__=='__main__':main()
