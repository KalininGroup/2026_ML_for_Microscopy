from dataclasses import replace
import numpy as np
from twinlitho import Process,TwinLitho,geometry
from calibration import coupon,calibrate,uncertainty_map
from lithoguard import optimize
p=Process(dx=2,dy=-1); hidden=replace(p,dx=-1,dy=1,core=1.28,gain=.83)
d=coupon()
obs=TwinLitho(hidden).forward(d)+np.random.default_rng(72).normal(0,.04,d.shape)
estimated,rmse=calibrate(d,obs,p)
assert (estimated.dx,estimated.dy)==(hidden.dx,hidden.dy)
assert abs(estimated.gain-hidden.gain)<.03 and abs(estimated.core-hidden.core)<.1
assert rmse<.06
m=geometry('bowtie',203);d=optimize(m,TwinLitho(estimated),False)
risk=uncertainty_map(d,estimated)
assert risk.shape==m.shape and np.isfinite(risk).all() and risk.min()>=0 and risk.max()<=1
print('PASS — independent noisy calibration, bounded dose and scenario disagreement')
