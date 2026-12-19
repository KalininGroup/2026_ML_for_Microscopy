"""Confirms the per-site, per-axis thermal amplitudes abTEM applies. No multislice."""
import sys,json
from pathlib import Path
import numpy as np,abtem
sys.path.insert(0,str(Path(__file__).resolve().parent))
import render118 as r
amp=json.loads(Path(sys.argv[1]).read_text());at=r.cell(0,0,0,nz=8);site=at.get_array('site')
d=[]
for seed in range(400):
    d.append(abtem.FrozenPhonons(at,num_configs=1,sigmas=r.sigmas(amp,at),seed=seed).randomize(at).positions-at.positions)
d=np.array(d);want=np.array(amp['site_sigmas_angstrom']);got=np.array([[d[:,site==s,ax].std() for ax in range(3)] for s in range(5)])
print(np.round(got,4));print('max relative error %.3f'%np.abs(got/want-1).max());assert np.abs(got/want-1).max()<0.02
a=abtem.FrozenPhonons(at,num_configs=4,sigmas=r.sigmas(amp,at),seed=118001);b=abtem.FrozenPhonons(at,num_configs=4,sigmas=r.sigmas(amp,at),seed=118001)
print('seeds',a.seed,'repeatable',a.seed==b.seed)
