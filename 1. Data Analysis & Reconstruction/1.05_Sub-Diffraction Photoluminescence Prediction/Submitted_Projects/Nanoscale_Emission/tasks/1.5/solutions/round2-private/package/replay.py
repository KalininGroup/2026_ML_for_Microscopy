"""One panel per invocation, only after independent authorization and ledger charge."""
import importlib,sys,json,numpy as np
from pathlib import Path
from run import run
from score import measure
from check import sha,audit
panel,m,raw,inputs,dst=sys.argv[1:]
assert panel in ('dev','confirm','review')
assert m in json.loads((Path(__file__).resolve().parents[1]/'freeze.json').read_text())['arms']
assert sha(Path(raw))=='2573f247d562a43e661eefb8224717b44de27b7e3e6b42896b25532a59ecf53a'
assert sha(Path(inputs))=='03f1b2f31a2c723294c05cf9495e16d7262348f71dae2e47b4046c70fd12b683'
y=np.load(raw)
model=importlib.import_module(m)
with Path(dst).open('x') as out:
    obj=run(model,dict(np.load(inputs)),y,panel)
    json.dump(obj,out,allow_nan=False)
scores=measure(obj,y,panel)
q=audit(obj,y)
assert abs(scores['score']-q['rmse'])<1e-8
print(json.dumps(q))
