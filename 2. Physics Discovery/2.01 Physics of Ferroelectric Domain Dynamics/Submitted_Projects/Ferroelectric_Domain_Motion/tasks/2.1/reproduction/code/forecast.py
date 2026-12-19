"""Forecast signed normal steps at all current crossings before joining to matched outcomes."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from measure import P,O,C
from threadpoolctl import threadpool_limits

def block_warp(prev,cur):
    # Historical 11x11 Hamming patch, search +/-2 px, ties prefer shortest vector.
    h,w=cur.shape
    x=np.pad(cur,5,'symmetric')
    y=np.pad(prev,7,'symmetric')
    best=np.full((h,w),122,dtype='i')
    back=np.zeros((h,w,2),dtype='i1')
    for dy,dx in sorted(((i,j) for i in range(-2,3) for j in range(-2,3)),key=lambda p:p[0]**2+p[1]**2):
        v=x^y[2+dy:h+12+dy,2+dx:w+12+dx]
        a=np.pad(v,((1,0),(1,0))).cumsum(0,dtype='i').cumsum(1,dtype='i')
        e=a[11:,11:]-a[:-11,11:]-a[11:,:-11]+a[:-11,:-11]
        if dy<0:e[:-dy]=123
        if dy>0:e[-dy:]=123
        if dx<0:e[:,:-dx]=123
        if dx>0:e[:,-dx:]=123
        use=e<best
        back[use]=[-dy,-dx];np.minimum(best,e,out=best)
    return back

def features(t):
    m=pd.read_csv(P/'native-frames.csv').query('series==@t').reset_index(drop=True)
    a=pd.read_csv(O/f'{t}-sources.csv.gz').query('source>=1 and source<@m.index.max()').copy()
    a['frame']=a.source+1
    tr=pd.read_csv(O/f'{t}-fixed-tracks.csv.gz')
    a=a.merge(tr[['frame','track','d_nm','ref_d_nm']].rename(columns={'frame':'source','d_nm':'lag','ref_d_nm':'past_ref'}),how='left',on=['source','track'],validate='one_to_one')
    a['v']=m.volts.to_numpy()[a.frame];a['dv']=a.v-m.volts.to_numpy()[a.source]
    a['v0']=m.volts.to_numpy()[a.source]
    a['prev_dv']=a.v0-m.volts.to_numpy()[a.source-1]
    a['xfrac']=a.x/m.nx.iloc[0];a['yfrac']=a.y/m.ny.iloc[0]
    a['lag_near']=a.groupby(['source',(a.xfrac*4).astype(int),(a.yfrac*4).astype(int)]).lag.transform('median')
    a['lag_field']=a.groupby('source').lag.transform('median')
    q=np.load(C/f'{t}-aligned.npy',mmap_mode='r')
    for i,g in a.groupby('source'):
        flow=block_warp(q[i-1]>0,q[i]>0)[np.rint(g.y).astype(int),np.rint(g.x).astype(int)]
        a.loc[g.index,'warp']=m.x_step_nm[0]*(flow[:,0]*g.ny+flow[:,1]*g.nx)
    return a

ARMS={
    'voltage':['v','dv','v0','prev_dv'],
    'history':['lag','lag_near','lag_field','warp','past_ref'],
    'geometry':['gap_nm','amp_pm','relief','nx','ny'],
}
ARMS['combined']=ARMS['voltage']+ARMS['history']+ARMS['geometry']
def labels(t):
    return pd.read_csv(O/f'{t}-fixed-tracks.csv.gz')[['series','frame','track','d_nm','ref_d_nm']]
def predict(test,train):
    a=features(test)
    a['persistence']=0.
    a['half_lag']=a.lag.fillna(0)*.5
    a['shared_step']=.5*a.lag_field.fillna(0)
    a['past_drift']=a.past_ref.fillna(0)
    w=1/train.groupby(['series','frame']).d_nm.transform('size')
    w/=w.groupby(train.series).transform('sum')
    w/=w.mean()
    with threadpool_limits(limits=1):
        for name,cols in ARMS.items():
            est=HistGradientBoostingRegressor(loss='absolute_error',max_iter=60,max_leaf_nodes=7,min_samples_leaf=40,learning_rate=.07,early_stopping=False,random_state=21)
            est.fit(train[cols],train.d_nm,sample_weight=w)
            a[name]=est.predict(a[cols])
    return a
ARMS_ALL=['persistence','warp','past_drift','half_lag','shared_step',*ARMS]
def dev():
    x={t:features(t).merge(labels(t),on=['series','frame','track'],validate='one_to_one') for t in ['CC','DD']}
    for t in ['CC','DD']:
        a=predict(t,x['DD' if t=='CC' else 'CC'])
        a.to_csv(O/f'{t}-frozen.csv.gz',index=False,float_format='%.10g')
def held():
    train=pd.concat([features(t).merge(labels(t),on=['series','frame','track'],validate='one_to_one') for t in ['CC','DD']])
    predict('HH',train).to_csv(O/'HH-frozen.csv.gz',index=False,float_format='%.10g')
def scores(tags):
    rows=[]
    for t in tags:
        a=pd.read_csv(O/f'{t}-frozen.csv.gz').merge(labels(t),on=['series','frame','track'],validate='one_to_one')
        a['contemporaneous_drift']=a.ref_d_nm
        for arm in [*ARMS_ALL,'contemporaneous_drift']:
            err=(a[arm]-a.d_nm).abs()
            for f,m in err.groupby(a.frame):rows.append((t,f,arm,m.mean(),len(m)))
    return pd.DataFrame(rows,columns=['series','frame','arm','mae_nm','n'])
if __name__=='__main__':
    import sys
    if sys.argv[1]=='dev':dev()
    elif sys.argv[1]=='held':held()
    else:
        d=scores(sys.argv[2:])
        print(d.groupby(['arm','series']).mae_nm.mean().unstack().round(3))
        d.to_csv(O/'frame-losses.csv',index=False)
