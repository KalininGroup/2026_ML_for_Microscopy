from paths325 import *
import pandas as pd
def calculate(data,spec='old'):
    rows=[]
    for (site,flat),g in data[(data.x==0)&(data.y==0)&(data.source=='frame')&(data.z.abs()<=1)].groupby(['site','flat']):
        F=g.pivot(index='rep',columns=['window','z'],values='low')
        assert F.shape==(16,30)
        # 16 repeated renders, split-half 8+8 to retain 2 independent groups and full 16 as descriptive
        for n in (1,8,16):
            for rep in range(0,16,n):
                block=F.iloc[rep:rep+n].mean()
                z=block['full']
                tile=block.drop(index='full',level=0).unstack()
                den=2*tile[0]-tile[-1]-tile[1]
                vertex=((tile[1]-tile[-1])/(2*den))[den>0]
                inside=vertex[abs(vertex)<=1]
                spread=float(inside.max()-inside.min())if len(inside)>=3 else -1
                rows.append(dict(site=site,flat=flat,n=n,rep=rep,stable=int(z.idxmax()==0),winner=int(z.idxmax()),tile_votes=int((tile.idxmax(axis=1)==0).sum()),usable=len(inside),S=spread,ambiguous=int(spread>1),untested=int(spread<0),opposite=int(z.idxmax()!=0 and 0<=spread<=1)))
    df=pd.DataFrame(rows)
    df.to_csv(R/(spec+'_brackets.csv'),index=False)
    print(df.groupby(['flat','n'])[['stable','untested','ambiguous','opposite']].mean())
    print(df.query('n==16 and flat==0').round(3).to_string(index=False))
if __name__=='__main__':
    calculate(pd.read_csv(R.parent/'Paper visibility 325/poses.csv'))

