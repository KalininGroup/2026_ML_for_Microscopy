from imaging import wrap,norm,look
import numpy as np
def complete_orbits(u,template,C,L):
 # Only whole missing projected site orbits are added. Prefer special positions and positive correlated residual.
 opts=[]
 for sites,special in template['orbits']:
  p=np.array(template['uv'])[sites]
  missing=norm(wrap(p[:,None]-u)@L).min(1)>.42
  if missing.any():opts.append((look(C,p[missing]).mean()+.4*special,p[missing]))
 return np.vstack([u,max(opts,key=lambda b:b[0])[1]]) if opts else u
