
import itertools
LOW_VIEWS=['se_low','inlens_low']   # cheap (<=0.17 C) extra views, always acquired if present
COLLAPSE=0.03     # fractions below this are treated as segmentation collapse (untrusted)
STD_MAX=0.02      # max ensemble std for a view to be used as evidence
TOL=0.03          # max spread of an agreeing cluster of views
CONFIRM_STD=0.01  # buy se_high only when bse_high itself looks confident
MIN_SEM_ACC=0.5   # skip high-dwell views on microscopes where bse_high is rarely within 5 pp

def fit(train_episodes):
    acc={}
    for e in train_episodes:
        v=e['views'].get('bse_high')
        if v is None: continue
        acc.setdefault(e['sem'],[]).append(abs(v['fraction']-e['reference_fraction'])<=0.05)
    return {'sem_bse_high_acc':{k:sum(v)/len(v) for k,v in acc.items()}}

def agreeing_estimate(obs):
    items=[(n,o['fraction']) for n,o in obs.items()
           if o['fraction']>=COLLAPSE and o['fraction_std']<=STD_MAX]
    for r in range(len(items),1,-1):          # largest cluster first
        for c in itertools.combinations(items,r):
            fs=sorted(f for _,f in c)
            if fs[-1]-fs[0]<=TOL:
                m=len(fs); return fs[m//2] if m%2 else (fs[m//2-1]+fs[m//2])/2
    return None

def act(state, episode, observe):
    views=episode['views']
    obs={'bse_low':observe('bse_low')}
    for v in LOW_VIEWS:
        if v in views: obs[v]=observe(v)
    f=agreeing_estimate(obs)
    if f is not None: return {'action':'accept','fraction':f}
    sem_acc=state['sem_bse_high_acc'].get(episode['sem'],1.0)
    if sem_acc<MIN_SEM_ACC or 'bse_high' not in views:
        return {'action':'abstain'}
    obs['bse_high']=observe('bse_high')
    f=agreeing_estimate(obs)
    if f is not None: return {'action':'accept','fraction':f}
    b=obs['bse_high']
    if 'se_high' in views and b['fraction']>=COLLAPSE and b['fraction_std']<=CONFIRM_STD:
        obs['se_high']=observe('se_high')
        f=agreeing_estimate(obs)
        if f is not None: return {'action':'accept','fraction':f}
    return {'action':'abstain'}
