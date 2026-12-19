from common import *
import pandas as pd
def main():
    failures=pd.read_csv(D/'diagnosis.csv.gz')
    current=[]
    for v in VOLS:
        a=read(v)[2:-2,2:-2,2:-2];m=len(a)//2
        origin=(m,m,m)
        local=np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)])
        peaks=failures[(failures.v==v)&(~failures.ok)]
        if len(peaks)==0:continue
        pos=peaks.groupby(['dz','dx','dy']).size().idxmax()
        i=tuple(np.array(pos)+m)
        if max(map(abs,pos))>m:continue
        q=local+np.array(i);inside=(q.min(1)>=0)&(q.max(1)<=2*m)
        cand=a[tuple(q[inside].T)]
        out={'v':v,'end':str(pos),'n':len(peaks),'common_n':int(peaks.groupby(['dz','dx','dy']).size().max())}
        for feature,label in [(0,'multi'),(17,'weak')]:
            out[label+'_expert_rank']=int((a[...,feature]>a[origin][feature]).sum()+1)
            out[label+'_endpoint_rank']=int((a[...,feature]>a[i][feature]).sum()+1)
            out[label+'_endpoint_excess']=float(a[i][feature]-a[origin][feature])
            out[label+'_best_local_gain']=float(cand[:,feature].max()-a[i][feature])
        current.append(out)
    z=pd.DataFrame(current)
    z.to_csv(D/'geometry_by_volume.csv',index=False)
    print(z[z.v.isin(['vol_14','vol_16','vol_21','vol_24','vol_35','vol_32'])].round(4).to_string(index=False))
    for label in ('routes','second'):
        ys=[]
        for v in VOLS:
            tab=failures[failures.v==v]
            b=pd.read_csv(D/label/(v+'.csv.gz'),keep_default_na=False)
            keys=['seed','z','x','y']
            q=b.merge(tab[keys+['why','ok']],on=keys,validate='many_to_one')
            q['saved']=(q.outcome=='success')&~q.ok;q['spoiled']=(q.outcome!='success')&q.ok
            ys.append(q.groupby(['volume','rule','why'])[['saved','spoiled']].sum())
        y=pd.concat(ys)
        y.to_csv(D/(label+'_rescues.csv'))
        print(y.groupby('rule').sum().to_string())
        print(y.reset_index().query("why=='weak_peak_only'").groupby('rule').saved.sum())
if __name__=='__main__':main()

