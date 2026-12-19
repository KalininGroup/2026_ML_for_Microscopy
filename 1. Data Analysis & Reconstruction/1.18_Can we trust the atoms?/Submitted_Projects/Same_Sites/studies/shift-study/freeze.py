"""One-time dated record of the intervention, readouts and input revisions."""
from pathlib import Path
import datetime,hashlib,json,sys,os
wd=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
dest=wd/'protocol.lock.json'
items={p.name:sha(p)for p in (wd/'read.py',wd/'render.py',wd/'Protocol.md')}
src=Path(os.environ['ASROOT'])/'pairs/evidence/Learned'
det={p.name:sha(p)for p in (src/'detector.py',src/'starter_fast.py')}
with dest.open('x')as file:json.dump(dict(time=datetime.datetime.now().astimezone().isoformat(),files=items,detectors=det,weight_sha256='855fc8088acd7bf75bc8ae80a1c5102cf1c5029beb910a98ad3ae1f0ab9d1ac0'),file,indent=2)
print(sha(dest))
