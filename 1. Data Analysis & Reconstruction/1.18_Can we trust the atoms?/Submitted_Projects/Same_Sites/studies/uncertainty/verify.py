from pathlib import Path
import json,sys,hashlib,os
root=Path(__file__).parent.resolve()
repo=Path(os.environ.get('PM_ARCHIVE',root.parent)).resolve()
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def inputs():
    source=repo/'identity/inputs/bfo'
    used=[source/x for x in ('unet.npz','starter.npz','images.npz','index.json')]
    used+=[repo/'cells/results/cells.csv',*sorted((repo/'cells/results').glob('*.npz'))]
    used+=[repo/'cells'/f for f in ('propose.py','libcell.py','template.py')]
    used+=[repo/'pairs/evidence/Learned'/f for f in ('detector.py','matching.py','starter_fast.py','atoms_challenge/metrics.py')]
    files=['test_features.py','features.py','test_group.py','registration.py','predict.py','archive.py',
           'evaluate.py','external.py','prepare_stack.py','verify.py','Protocol.md','searches.json']
    return dict(code={f:digest(root/f) for f in files},source={p.relative_to(repo).as_posix():digest(p) for p in used})
def check():
    if not __debug__:raise SystemExit('Enable assertions')
    if inputs()!=json.loads((root/'Lock.json').read_bytes())['inputs']:
        raise RuntimeError('Study code or data changed')
    return True
if __name__=='__main__':print('Recorded input checks passed:',check())
