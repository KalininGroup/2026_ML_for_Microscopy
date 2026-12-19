"""Step 6-1: compute the trend of our measurements for each series. Only panels in the same figure with the same technique are grouped."""
import json,csv,os,collections,itertools
from scipy.stats import spearmanr
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'; TEN=json.load(open(R+'data/step3_papers.json'))
M={r['panel_id']:r for r in csv.DictReader(open(R+'data/measurements.csv'))}
def val(r):
    t=r['technique']
    if t in('particle','fiber'): return (float(r['value_um']),'um') if r.get('value_um') else ((float(r['value_px']),'px') if r.get('value_px') else None)
    if t=='pore': return (float(r['area_fraction']),'fraction') if r.get('area_fraction') else None
    if t=='crack': return (float(r['value_px']),'length per px') if r.get('value_px') else None
edges=[]
for p in TEN:
    g=json.load(open(R+f'eval/gold_step3/{p}.json'))
    byfig=collections.defaultdict(list)
    for pid,v in g['panels'].items():
        m=M.get(pid)
        if m and v['sample'] and not str(v['sample']).startswith('RAW') and m['status']!='hold' and val(m): byfig[(m['item_id'],m['technique'])].append((v['sample'],val(m),m['status'],pid))
    for si,s in enumerate(g['series']):
        order={n:i for i,n in enumerate(s['samples'])}
        for (fig,tech),lst in byfig.items():
            pts=collections.defaultdict(list)
            for name,(x,u),stt,pid in lst:
                if name in order: pts[name].append((x,u,stt,pid))
            units={u for v in pts.values() for _,u,_,_ in v}
            if len(pts)<3 or len(units)!=1: 
                if len(pts)>=3: edges.append(dict(paper=p,figure=fig,series=si,variable=s['variable'],technique=tech,n_samples=len(pts),trend='mixed units',detail=''))
                continue
            names=sorted(pts,key=order.get); xs=[order[n] for n in names]; ys=[sum(a for a,_,_,_ in pts[n])/len(pts[n]) for n in names]
            rho=spearmanr(xs,ys)[0] if len(set(ys))>1 else 0.0
            trend='increase' if rho>=0.6 else 'decrease' if rho<=-0.6 else 'no clear trend'
            allpass=all(st=='pass' for v in pts.values() for _,_,st,_ in v)
            edges.append(dict(paper=p,figure=fig,series=si,variable=s['variable'],technique=tech,unit=units.pop(),n_samples=len(names),samples=' < '.join(names),values=' , '.join(f'{y:.4g}' for y in ys),rho=round(float(rho),2),trend=trend,all_pass=int(allpass)))
keys=[];[keys.append(k) for e in edges for k in e if k not in keys]
w=csv.DictWriter(open(R+'data/step6_our_trends.csv','w'),fieldnames=keys); w.writeheader(); w.writerows(edges)
print('series x figure x technique',len(edges),collections.Counter(e['trend'] for e in edges)); print('per paper',collections.Counter(e['paper'] for e in edges))
for e in edges[:60]: print(e['paper'][-14:],e['figure'].split('/')[-1],e['technique'],e['variable'][:28],'|',e.get('values',''),'|',e['trend'])
