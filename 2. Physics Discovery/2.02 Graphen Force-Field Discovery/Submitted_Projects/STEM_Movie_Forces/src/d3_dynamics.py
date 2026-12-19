"""Class-resolved Si motion: moves per frame and class-to-class transitions (needs si_sites.json with 'cls' from d2_cluster.py and si_moves.json from d1_track.py)."""
import json, numpy as np
R=json.load(open('si_sites.json')); M=json.load(open('si_moves.json'))
# class names were assigned by inspecting class means in si_classes.json (nSi_near, nC_bonded, gap)
names={0:'lattice Si-C3',2:'Si next to Si (edge)',5:'edge Si (2-fold)',1:'Si cluster (2 Si)',3:'Si at hole',4:'Si cluster (3+ Si)'}
order=[0,2,5,1,3,4]
cls={(r['f'],r['idx']):r['cls'] for r in R}
K=len(order); cnt=np.zeros((K,K)); moves={names[c]:[] for c in order}
for m in M:
    c0=cls[(m['from_']['f'],m['from_']['idx'])]; c1=cls[(m['to']['f'],m['to']['idx'])]
    moves[names[c0]].append(m['d'])
    if m['d']<1.4: cnt[order.index(c0),order.index(c1)]+=1   # transitions: stays and nearest-neighbour hops only (<1.4 bond lengths)
T=(cnt/np.maximum(cnt.sum(1,keepdims=True),1)).tolist()
for c in order: print(f"{names[c]:22s} median move {np.median(moves[names[c]]):.2f} C-C units, n={len(moves[names[c]])}")
json.dump(dict(names={str(k):v for k,v in names.items()},order=order,transition=T,counts=cnt.tolist(),moves=moves),open('si_dynamics.json','w'))
