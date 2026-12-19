"""Export only already calibrated constants and two archived examples for offline use."""
from pathlib import Path
import sys,json,io,base64
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ramp
def blob(x):
    return base64.b64encode(np.asarray(x,dtype='<f8').tobytes()).decode('ascii')
def material(p):
    return {key:blob(getattr(p,key))for key in ('lo','hi','sl','sh','base_lo','base_hi')}
def main():
    solver,t=ramp.frozen_gate(np)
    info=dict(pad=solver.PAD,lo=blob(t.point_lo),hi=blob(t.point_hi),common=material(t.common),signed=material(t.signed),W=blob(t.W))
    with np.load(io.BytesIO(ramp.verified('study/data.npz')),allow_pickle=False)as data:
        info.update(clean=data['clean'][0,[0,2]].tolist(),noise=data['perturb'][0].tolist())
        if '--test-cases' in sys.argv:
            folder=Path(sys.argv[sys.argv.index('--test-cases')+1])
            with (folder/'fixtures.json').open('x')as f:
                json.dump(dict(clean=blob(data['clean']),noise=blob(data['perturb']),expected=data['outputs'].tolist()),f,separators=(',',':'))
    html=(HERE/'ramp-template.txt').read_text()
    (HERE/'ramp.html').write_text(html.replace('%%SOURCE%%',(HERE/'check-ramp.js').read_text()).replace('%%COEFFICIENTS%%',json.dumps(info,separators=(',',':'))))
if __name__=='__main__':main()
