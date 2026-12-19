"""Post hoc: is the 16-to-32 step larger than the scatter between seed blocks? Written after results.json was read. Not part of the protocol.
Usage: python -E -B posthoc.py"""
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;R=json.loads((here/'results.json').read_text());C=R['convergence']['by_configs'];T=3.182446   # two-sided 95% t, 3 degrees of freedom
out={'note':'post hoc, four seed blocks, paired by block','tolerance':R['convergence']['tolerance'],'planes':{}}
for nm in R['valid_nm']:
    i=R['nm'].index(nm);a=np.array(C['16']['blocks'])[:,i];b=np.array(C['32']['blocks'])[:,i];d=b-a;se=d.std(ddof=1)/2
    out['planes'][str(nm)]=dict(step_by_block=d.tolist(),mean_step=float(d.mean()),se=float(se),interval=[float(d.mean()-T*se),float(d.mean()+T*se)],
        interval_contains_zero=bool(abs(d.mean())<=T*se),se_of_gain_at_32=C['32']['se'][i],tolerance_over_se_at_32=R['convergence']['tolerance']/C['32']['se'][i])
    p=out['planes'][str(nm)];print('%.1f nm: step 16 to 32 by block %s, mean %+.4f, 95%% interval %+.4f to %+.4f; standard error of the 32-configuration gain %.4f'%(nm,np.round(d,4).tolist(),p['mean_step'],*p['interval'],p['se_of_gain_at_32']))
(here/'posthoc.json').write_text(json.dumps(out,indent=1)+'\n')
