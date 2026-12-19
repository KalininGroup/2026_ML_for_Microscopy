import sys, json, numpy as np
from dmace import *
from ase.io import read
env,K,c0=sys.argv[1],float(sys.argv[2]),float(sys.argv[3])
g=read(f'../env/hole_H_MACE_{env}.xyz'); si=[k for k,s in enumerate(g.get_chemical_symbols()) if s=='Si'][0]
if K>0: g.positions[si,2]+=0.8
g.calc=calc_for(K,c0); FIRE(g,logfile=None).run(fmax=0.02,steps=2000)
out=dict(env=env+'_H',K=K,ratio=ratio(g,si),height=float(g.positions[si,2]-np.median(g.positions[np.array(g.get_chemical_symbols())=='C',2])),angles=angles(g,si))
print(json.dumps(out)); open('runs.jsonl','a').write(json.dumps(out)+'\n')
