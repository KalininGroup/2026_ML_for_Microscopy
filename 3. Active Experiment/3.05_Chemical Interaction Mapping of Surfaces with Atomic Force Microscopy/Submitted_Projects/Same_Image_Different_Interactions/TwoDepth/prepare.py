"""Check field construction and freeze array fingerprints, without starting TipVoxel."""
import json,tempfile
from pathlib import Path
from field import create
from route import plan, pose_guard
from branch import bounds
from truth import audit_orientation
from settings import HEIGHTS
from hashlib import sha256

BASE=Path(__file__).resolve().parent
ALIASES={'A':-1,'B':1}
def construct(folder):
    return {a:create(folder/(a+'.h5'),s)for a,s in ALIASES.items()}

if __name__=='__main__':
    assert __debug__
    with tempfile.TemporaryDirectory()as t:
        out=construct(Path(t))
    data=dict(tables=out,admission=bounds(),truth={a:audit_orientation(s)for a,s in ALIASES.items()},
        schedules={k:dict(commands=plan(k),nominal=pose_guard(plan(k)))for k in HEIGHTS})
    f=BASE/'preflight.json'
    if f.exists():
        assert json.loads(f.read_text())==data
    else:
        with f.open('x')as w:
            json.dump(data,w,indent=2,sort_keys=True,allow_nan=False)
    print(sha256(f.read_bytes()).hexdigest(),f.name)
