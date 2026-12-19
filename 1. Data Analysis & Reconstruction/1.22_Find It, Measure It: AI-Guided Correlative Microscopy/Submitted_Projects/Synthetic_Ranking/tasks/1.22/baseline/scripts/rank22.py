from pathlib import Path
import numpy as np,tifffile
from scipy.stats import spearmanr,rankdata
p=next(Path('dl_qd/unz').glob('*/data/Brass'))
def tiles(a):
    return a.reshape(20,50,20,50).transpose(0,2,1,3).reshape(400,-1)
def contrast(name):
    return tiles(tifffile.imread(p/'SEM_BSD_AFM'/(name+'.tif'))).std(1)
s=contrast('sem_secondary_electron')
b=contrast('composition_processed')
valid=np.flatnonzero(np.isfinite(s+b))
score=rankdata(s[valid])+rankdata(b[valid])
cu,zn=[np.load(p/'EDS'/f'eds_{e}_map_on_sem_grid.npy') for e in ('Cu','Zn')]
target=tiles(zn/(cu+zn)).std(1)[valid]
idx=np.argsort(-score)[:40]
print('brass tiles',len(score),'budget',len(idx),'Spearman %.5f'%spearmanr(score,target).statistic)
print('Zn fraction SD selected %.6f all %.6f lift %.4fx'%(target[idx].mean(),target.mean(),target[idx].mean()/target.mean()))
print('top 5 centers (x,y) px',[(int(i%20*50+25),int(i//20*50+25)) for i in valid[idx[:5]]])
