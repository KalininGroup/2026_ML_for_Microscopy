"""Inventory only the historical training-panel allowlist before splitting."""
import hashlib, json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def reader(root):
    kit = root/'kit12m'
    if sha(kit/'evaluate.py') != '817eb4631c6b6164a1544a43c4affbf852c2cb39a4c2c53296a83178093c6f09':
        raise ValueError("unexpected evaluator")
    sys.path.insert(0, str(kit))
    import evaluate
    return evaluate

def pixels(x):
    h = hashlib.sha256(str(x.shape).encode())
    h.update(x.astype('<f8').tobytes())
    return h.hexdigest()

def inventory(root):
    kit = reader(root)
    names = json.loads((HERE/'allow.json').read_text())
    unique, duplicates, seen = [], [], {}
    for name in sorted(names):
        source = root/'data12/Images'/name
        x = kit._channels_last(kit.load(source))
        assert np.isfinite(x).all()
        digest = pixels(x)
        if digest in seen:
            duplicates.append([name, seen[digest]])
            continue
        seen[digest] = name
        unique.append(dict(name=name, pixels=digest, sha=sha(source), shape=x.shape))
    seq = 0
    prev = None
    for row in unique:
        date = row['name'][:10]
        n = int(re.search(r'__(\d+)', row['name'])[1])
        if (date,n,row['shape']) != prev:
            seq += 1
        prev = (date,n+1,row['shape'])
        row.update(sequence=seq, split=('review' if date in ('2020-06-11','2022-04-22')
                    else 'confirm' if date in ('2020-06-04','2020-06-05') else 'dev'))
    return dict(duplicates=duplicates, cases=unique)

if __name__ == '__main__':
    Path(sys.argv[2]).write_text(json.dumps(inventory(Path(sys.argv[1])), indent=2))
