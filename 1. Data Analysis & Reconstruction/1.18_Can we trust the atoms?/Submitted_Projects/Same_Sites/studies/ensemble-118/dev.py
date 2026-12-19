"""Development pass on Zhang blocks 1 and 2 only. Usage: python -E -B dev.py synthetic|blindspot   (needs ZHANG118 and the GPU)"""
import sys,json
from pathlib import Path
import numpy as np
import ens118 as E
K=E.K;kind=sys.argv[1];ms=E.load(E.HERE/('weights-%s.pt'%kind));get=E.R.frames();rows=[];sites=[]
for b in(1,2):
    r,i,s=E.block_rows(get,b,ms);rows+=r;sites+=s;print(i,flush=True)
(E.HERE/('dev_rows-%s.json'%kind)).write_text(json.dumps(dict(rows=rows,sites=sites)))
old={(r['block'],r['frame'],r['i'],r['j']):r for r in json.loads((E.ROOT/'ranking-118'/'dev_rows.json').read_text())['rows']}
M=[r for r in rows if r['state']=='measurable'];assert all(abs(r['evidence']-old[(r['block'],r['frame'],r['i'],r['j'])]['evidence'])<1e-9 for r in M),'rows differ from ranking-118'
L=K.loss(M);rk=lambda n:np.argsort(np.argsort([r[n] for r in M])).astype(float)
for r,a,b,c in zip(M,rk('ens_height'),rk('ens_spread'),rk('evidence')):r['ens_rank2']=a+b;r['ens_ev']=a+c
names=('evidence','margin','confidence')+E.NEW+('ens_rank2','ens_ev');S=K.summary(M,names);real=[r for r in M if r['kind']=='real'];Sr=K.summary(real,names)
print('n',S['n'],'false',S['false'],'no ranking %.3f oracle %.3f'%(S['mean_loss'],S['oracle']))
for n in names:print('%-14s AURC %.4f gain %.3f | real only AURC %.4f gain %.3f'%(n,S['scores'][n]['aurc'],S['scores'][n]['gain'],Sr['scores'][n]['aurc'],Sr['scores'][n]['gain']))
tot={a:{k:sum(s[a][k] for s in sites) for k in sites[0][a]} for a in('raw','starter','ensemble')}
for a,t in tot.items():print('%-9s columns found %d of %d (%.1f%%), spurious %d, position error %.3f px, spacings %d of %d (%.1f%%), spacing error %.3f px'%(a,t['found'],t['columns'],100*t['found']/t['columns'],t['spurious'],t['position_error_sum']/max(t['found'],1),t['pairs_measured'],t['pairs'],100*t['pairs_measured']/t['pairs'],t['spacing_error_sum']/max(t['pairs_measured'],1)))
