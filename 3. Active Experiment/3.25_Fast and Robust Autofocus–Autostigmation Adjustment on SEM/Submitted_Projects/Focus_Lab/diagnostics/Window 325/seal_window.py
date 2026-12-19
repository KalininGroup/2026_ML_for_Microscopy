"""One-time local protocol record. No remote timestamp or fresh data claim."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from layout import *
from importlib.metadata import version
lockfile=home/'lock.json'
def record():
    from lock import check as verify_earlier
    verify_earlier()
    assert sha(margin/'protocol.lock.json')=='7a5e2b33928b90ce24de45d8da7cf0b05a47595124e1651da7ddd707ea283e51'
    rec=load(home/'recorded.json')
    assert len(rec['checks'])==40 and rec['total']==25346
    assert {r['v']:r['feature_sha256']for r in rec['checks']}=={v:sha(features(v))for v in vols}
    names=['Protocol.md','frames.py','recorded.json','layout.py','motion.py','run.py','test_motion.py','seal_window.py',
           'check_pixels.py','summarize_window.py','tune.py']
    return dict(files={n:sha(home/n)for n in names},dates=date,half={v:half(v)for v in vols},previous=sha(margin/'protocol.lock.json'),
                versions={n:version(n)for n in ('numpy','scipy','scikit-learn')},python=sys.version,opencv=cv2.__version__)
def check():
    data=load(lockfile)
    del data['created']
    current=record()
    assert data==current, [k for k in current if current[k]!=data[k]]
    return sha(lockfile)
if __name__=='__main__':
    if 'check' not in sys.argv:
        assert not (home/'results').exists()
        write(lockfile,dict(created=now(),**record()))
    print(check())
