from common import *
from collections import Counter
import inspect
def check():
    count=0
    for v in VOLS:
        model=load(v,'date','full',325)
        grid=read(v);m=len(grid)//2
        a=np.array(MATS['date'][v])
        def obs(p,t):return grid[tuple(q+m for q in p)]
        res=ref(v)
        for k in [0,len(res)//2,len(res)-1]:
            start=list(res)[k]
            assert compare(start,m-2,obs,model,25,'agreement',a)==res[start]
            count+=1
    print(count,'independent wrapper replays exactly matched')
if __name__=='__main__':check()

