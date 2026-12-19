"""Writes calibration.json for the trust tool from results.json and extra.json. Usage: python -E -B calibrate118.py"""
import json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent;R=json.loads((here/'results.json').read_text());X=json.loads((here/'extra.json').read_text())
c=X['Ti10_by_configs'];conv=[abs(a-b)<=0.02 for a,b in zip(c['16'],c['8'])]
out=dict(source='physics-118/results.json and extra.json',results_sha256=hashlib.sha256((here/'results.json').read_bytes()).hexdigest(),
 regime='SrTiO3 [001], Ti-O column, 200 kV, 22 mrad, HAADF 60-110 mrad, Jauch and Reehuis 2005 room-temperature amplitudes, archived Gaussian fit at 15.625 pm per pixel',
 nm=R['nm'],valid_as_registered=R['valid_as_registered'],converged_16_vs_8=conv,valid=[bool(a and b) for a,b in zip(R['valid_as_registered'],conv)],
 noise_floor_pm=[max(v) for v in R['null_block_sd_pm']],gains={k:dict(mean=v['mean'],lo=v['lo'],hi=v['hi']) for k,v in R['gains'].items()},
 note='95% intervals across four seed blocks, four configurations each. valid = registered gates and the post hoc convergence rule. A model bound, not a measured correction.')
(here/'calibration.json').write_text(json.dumps(out,indent=1));print('registered valid (nm):',[t for t,v in zip(out['nm'],out['valid_as_registered']) if v]);print('converged (nm):',[t for t,v in zip(out['nm'],conv) if v]);print('used (nm):',[t for t,v in zip(out['nm'],out['valid']) if v]);print('noise floor pm:',[round(x,2) for x in out['noise_floor_pm']])
