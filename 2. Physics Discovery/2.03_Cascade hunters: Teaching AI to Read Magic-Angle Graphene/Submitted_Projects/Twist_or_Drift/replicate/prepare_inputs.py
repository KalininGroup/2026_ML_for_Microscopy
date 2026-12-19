"""Use unfiltered converged CPU curves only for the historical paired change and reference studies."""
import shutil,json
from pathlib import Path
assert Path('.scratch-experiment').exists()
out=Path('offgrid')
out.mkdir(exist_ok=True)
for path in sorted([*Path('runs').glob('theta_*'),*Path('external').glob('*/theta_*')]):
    m=json.loads((path/'finished.json').read_text())
    stem='ipt_%03d_%02d_%02d.npz'%(round(m['theta']*100),round(m['eps']*10),round(m['w0w1']*100))
    shutil.copyfile(path/'spectrum.npz',out/stem)
ref=Path('results/solver/ladder')
ref.mkdir(exist_ok=True,parents=True)
for name in ['ipt_103_60_80','ipt_105_60_85','ipt_107_60_80']:
    shutil.copyfile(out/(name+'.npz'),ref/(name+'.npz'))
