from focus_eval import *
import branch
A=Path(__file__).parent
B=WORK/'agreement-v1'
TEST=[('date',k)for k in (325,326,327)]+[('volume',k)for k in (325,326,327)]+[('dual',325)]
def run_one(start,table,net,matrix,mask,fixed):
    m=len(table)//2
    path=[];info=Counter();pos=start;ext=0
    def frame():return table[pos[0]+m,pos[1]+m,pos[2]+m]
    def move(d):
        nonlocal pos,ext
        assert len(path)<24 and sum(i!=0 for i in d)==1 and max(map(abs,d))<=2
        path.append(d)
        pos=tuple(i+j for i,j in zip(pos,d))
        if max(map(abs,pos))>m:raise Exit()
        ext+=int(max(map(abs,pos))>m-2)
        return frame()
    try:
        branch.tune_focus(frame(),move,25,'jump2',net,matrix,None,info,mask,fixed)
        out='success'if pos==(0,0,0)else 'wrong_stop'
    except Exit:out='left_area'
    return tuple(info[k]for k in ('ready','spent','dx','dy','match')),(out,len(path)+1,ext,sum(map(abs,pos)),encode(path))
def simulate(v):
    table=read(v)
    align=json.loads((W/'align.json').read_text())
    starts=cases(v)
    dest=B/(v+'.csv.gz');n=0
    with gzip.open(dest.with_suffix('.partial'),'xt',newline='',compresslevel=2)as stream:
        writer=csv.writer(stream)
        writer.writerow(['split','seed','z','x','y','ready','spent','dx','dy','match','fixed','mask','outcome','requests','synthetic','error','path'])
        for s,k in TEST:
            if s=='dual'and v not in mag:continue
            net=load(v,s,'full',k);mat=np.array(align[s][v])
            for start in starts:
                # The unconstrained first run reveals the network proposal before either jump.
                design,all_moves=run_one(start,table,net,mat,3,False)
                ready,spent,dx,dy,match=design
                available=int(dx!=0)+2*int(dy!=0)
                outcomes={(0,available):all_moves}
                for fixed in range(2):
                    for mask in range(4):
                        applied=mask&available
                        mode=int(fixed and (applied&~match)!=0)
                        if (mode,applied)not in outcomes:
                            d,out=run_one(start,table,net,mat,mask,fixed)
                            assert d==design
                            outcomes[mode,applied]=out
                        writer.writerow([s,k,*start,*design,fixed,mask,*outcomes[mode,applied]])
                        n+=1
    dest.with_suffix('.partial').replace(dest)
    return v,n
