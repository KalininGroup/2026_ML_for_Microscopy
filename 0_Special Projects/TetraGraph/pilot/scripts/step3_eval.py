"""Step 3 scoring: sample-name set, series, panel->sample. Names are compared after keeping only letters and digits."""
import json,glob,os,re,sys,collections
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
TEN=json.load(open(R+'data/step3_papers.json'))
nz=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower()) if s is not None else None
def same(a,b):
    a,b=nz(a),nz(b)
    if a is None or b is None: return a is None and b is None
    if a.startswith('raw') or b.startswith('raw'): return a.startswith('raw') and b.startswith('raw')
    return a==b
def load(d):
    o={}
    for p in TEN:
        f=d+'/'+p+'.json'
        if os.path.exists(f): o[p]=json.load(open(f))
    return o
G=load(R+'eval/gold_step3'); print('gold papers',len(G))
FREE={'10.1016_j.cemconres.2026.108143','10.1039_d6ra06330f','10.3390_polym16141984'}  # papers without sample IDs, where gold names are written out: names cannot be matched, so check them separately
rows=[]
for d in sorted(glob.glob(R+'data/step3_cand/*/')):
    C=load(d.rstrip('/')); name=os.path.basename(d.rstrip('/')); t=collections.Counter(); per={}
    for p,g in G.items():
        c=C.get(p)
        if not c: continue
        gs={nz(s['name']) for s in g['samples']}; cs={nz(s.get('name')) for s in c.get('samples',[]) if isinstance(s,dict)}
        gser={frozenset(nz(x) for x in s['samples']) for s in g['series']}; cser={frozenset(nz(x) for x in s.get('samples',[])) for s in c.get('series',[]) if isinstance(s,dict)}
        ok=bad=miss=0
        for pid,gv in g['panels'].items():
            cv=(c.get('panels',{}).get(pid) or {}).get('sample'); gv=gv['sample']
            if cv in (None,'','null'): miss+= gv is not None; ok+= gv is None
            elif same(cv,gv): ok+=1
            else: bad+=1
        per[p]=(len(gs&cs),len(gs),len(cs),len(gser&cser),len(gser),ok,bad,miss)
        if p not in FREE:
            t['s_hit']+=len(gs&cs); t['s_gold']+=len(gs); t['s_pred']+=len(cs); t['ser_hit']+=len(gser&cser); t['ser_gold']+=len(gser); t['ok']+=ok; t['bad']+=bad; t['miss']+=miss
    n=t['ok']+t['bad']+t['miss']
    print(f"| {name} | {t['s_hit']}/{t['s_gold']} (predicted {t['s_pred']}) | {t['ser_hit']}/{t['ser_gold']} | {t['ok']}/{n} | {t['bad']} | {t['miss']} |")
    if '-v' in sys.argv:
        for p,v in per.items(): print('    ',p,v)
