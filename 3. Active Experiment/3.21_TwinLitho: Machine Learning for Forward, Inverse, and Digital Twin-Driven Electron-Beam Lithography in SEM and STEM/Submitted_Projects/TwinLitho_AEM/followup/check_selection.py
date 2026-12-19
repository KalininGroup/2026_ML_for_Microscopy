"""Regression checks in a disposable copy. Do not tune or rescore test layouts."""
import sys,subprocess,zipfile,runpy,io
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path.cwd()))
from selection import load_curve,choose
from unittest.mock import patch
import score
curve=load_curve()
base,idx=choose(curve)
assert (base,idx)==(0,57)
reverse=curve[::-1]
assert choose(reverse)==(63,6)
with zipfile.ZipFile('TwinLitho_AEM_TU_Darmstadt.zip') as archive:
    for name in ['evidence/GUIDE.md','evidence/METHODS.md']:
        assert Path(name).read_bytes()==archive.read(name)
    for name in ['validation_curve.csv','SEM_dots.json','SEM_dots_adjusted.json']:
        path=Path('trade')/name
        path.write_bytes(archive.read(path.as_posix()))
    assert np.array_equal(load_curve(),curve)
    subprocess.run([sys.executable,'-B','plot.py'],check=True)
    for name in ['trade/curve.png','trade/dots.png']:
        old=Image.open(io.BytesIO(archive.read(name)))
        assert np.array_equal(np.asarray(old),np.asarray(Image.open(name))), name
    # Compare against the submitted scorer at boundaries and across the full interval.
    raw=np.linspace(0,4,6400).reshape(80,80)
    raw[0,:3]=[np.nextafter(.25,0),.25,np.nextafter(.25,1)]
    old={'__name__':'archived_score'}
    exec(compile(archive.read('score.py'),'score.py','exec'),old)
    old['predict']=lambda *args:raw
    with patch.object(score,'predict',return_value=raw):
        assert np.array_equal(old['final_plan'](None,raw,1),score.final_plan(None,raw,1))
print('Selection, reordered rows, CSV fallback, original scorer, plots and evidence verified.')
