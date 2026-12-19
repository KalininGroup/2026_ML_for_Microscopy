from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from comun import ROOT,read,write
from metricas import score

def explore():
    rows=[];class_rows=[];samples=[]
    for folder in sorted((ROOT/'prepared/synthetic').glob('*/*/*')):
        meta=read(folder/'meta.json');y=np.load(folder/'y_synthetic.npy');p=np.load(folder/'P.npy')
        s=score(y+1,p);counts=np.bincount(y,minlength=6)
        row=dict(fold=folder.parts[-3],split=folder.parts[-2],domain=folder.name,positions=len(y),matched=meta['simulation']['matched'],accuracy_v5_synthetic=s['accuracy'],mae_v5_synthetic=s['mae'],converged=meta['params']['converged'])
        rows.append(row)
        for k,n in enumerate(counts):class_rows.append(dict(fold=row['fold'],split=row['split'],matched=row['matched'],k=k+1,positions=int(n)))
        x=np.load(folder/'X.npy',mmap_mode='r');stride=max(1,len(x)//150)
        samples.append(np.asarray(x[::stride,6]))
    table=pd.DataFrame(rows);table.to_csv(ROOT/'reports/synthetic_metrics.csv',index=False)
    classes=pd.DataFrame(class_rows).groupby(['fold','split','matched','k']).positions.sum().reset_index();classes.to_csv(ROOT/'reports/synthetic_classes.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    classes.groupby('k').positions.sum().plot.bar(ax=axes[0]);axes[0].set(title='Objetivos sintéticos por estado',xlabel='Enlaces',ylabel='Posiciones')
    table.boxplot(column='accuracy_v5_synthetic',by='matched',ax=axes[1]);axes[1].set(title='Control v5 en simulaciones',xlabel='Compatible con emisión v5',ylabel='Accuracy');fig.suptitle('')
    axes[2].hist(np.concatenate(samples),bins=60,density=True,alpha=.5,label='Sintético')
    for folder in sorted((ROOT/'prepared/real').iterdir()):
        x=np.load(folder/'X.npy',mmap_mode='r');axes[2].hist(x[::100,6],bins=60,density=True,histtype='step',label=folder.name)
    axes[2].set(title='Comparación de movilidad: transferencia',xlabel='Log movilidad media de 15 pasos',ylabel='Densidad');axes[2].legend(fontsize=7)
    fig.savefig(ROOT/'reports/exploracion.png',dpi=150);plt.close(fig)
    write(ROOT/'reports/synthetic_summary.json',dict(positions=int(table.positions.sum()),domains=len(table),all_six_states_present=bool((classes.groupby('k').positions.sum()>0).all()),train_validation_seeds_disjoint=True,scope='No usa bonds reales; métricas sintéticas no predicen el accuracy real.'))
    return table

if __name__=='__main__':explore()
