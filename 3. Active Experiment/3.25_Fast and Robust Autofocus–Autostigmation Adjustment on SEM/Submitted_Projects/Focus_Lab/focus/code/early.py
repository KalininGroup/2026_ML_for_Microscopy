"""Earlier exploratory test. At the end of one sweep use partial evidence."""
from escape import *
def hint(obs,p):
    choices=[]
    center=obs[p][17]
    for k in range(3):
        q=[(float(center-obs[shift(p,k,d)][17]),d) for d in (-1,1) if shift(p,k,d) in obs]
        if not q:continue
        loss,d=min(q)
        if loss<=0:return []
        if (len(q)==2 and 3*loss<=max(q)[0]) or (len(q)==1 and loss<=.05):
            choices.append((loss,k,d))
    return [(k,d) for _,k,d in sorted(choices)] if len(choices)>=2 else []
def run_early(first,request,cap,step,method,info,coin):
    s=Walk(first,request,cap,step,17)
    try:
        while True:
            p=s.p
            for k in range(3):s.line(k,1)
            if info['attempt']==0 and s.p==s.best:
                moves=hint(s.obs,s.p)
                if moves:
                    info['flag']=1
                    if s.left>=2*len(moves):
                        info['attempt']=1
                        info['k']=len(moves)
                        if method=='early_random':
                            moves=[(k,d if coin&(1<<k) else -d) for k,d in moves]
                        dest=trial(s.obs.copy(),s.p,request,moves,info,method)
                        s.left-=info['spent']
                        if info['accepted']:
                            s.p=s.best=dest
                            return 'early_accepted'
                        # On rejection resume at the exact pivot with the pre-test history.
            if p==s.p:
                s.finish()
                return 'peak'
    except End:
        s.finish()
        return 'reserve'
