
import numpy as np
VIEWS=['bse_low','bse_high','se_low','se_high','inlens_low','inlens_high']
LO,HI=0.03,0.85   # plausibility band for a predicted carbide fraction
TH=0.67           # accept only if P(within 5 pp) >= break-even 2/3

def plausible(d):
    return LO <= d['fraction'] <= HI

def feats(v,d,ref_low,ep):
    f=d['fraction']; s=d['fraction_std']; u=d['uncertain_px']
    oh=[1.0 if v==w else 0.0 for w in VIEWS]
    if v=='bse_low': agree=0.0
    elif LO<=ref_low<=HI: agree=min(abs(f-ref_low),0.2)
    else: agree=0.1   # bse_low collapsed/saturated: agreement uninformative, neutral value
    return np.array(oh+[np.log10(s+1e-4)+2, u, min(abs(f-d['fraction_soft']),0.1)*10, agree*10,
                     1.0 if ep['condition_seen_by_segmenter'] else 0.0], float)

def fit(train):
    X=[];Y=[]
    for ep in train:
        V=ep['views']; rl=V['bse_low']['fraction']
        for v in VIEWS:
            if v in V and plausible(V[v]):
                X.append(feats(v,V[v],rl,ep))
                Y.append(1.0 if abs(V[v]['fraction']-ep['reference_fraction'])<=0.05 else 0.0)
    X=np.array(X);Y=np.array(Y); w=np.zeros(X.shape[1])
    for _ in range(3000):
        p=1/(1+np.exp(-X@w)); g=X.T@(p-Y)/len(Y)+0.01*w; w-=0.5*g
    return {'w':w.tolist()}

def act(state,ep,observe):
    w=np.array(state['w']); V=ep['views']
    bl=observe('bse_low'); rl=bl['fraction']
    def P(v,d):
        return float(1/(1+np.exp(-feats(v,d,rl,ep)@w))) if plausible(d) else 0.0
    best=(P('bse_low',bl),rl)
    if best[0]<TH and 'bse_high' in V:
        d=observe('bse_high'); p=P('bse_high',d)
        if p>best[0]: best=(p,d['fraction'])
    if best[0]>=TH:
        return {'action':'accept','fraction':float(best[1])}
    return {'action':'abstain'}
