"""Metric-only conditional HKL connectivity, not branch resolution or intensity merging."""
import argparse,csv,json,io,os,sys,hashlib,itertools
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np

T=lambda h:(h[2],-h[1],h[0])

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def atomic(p,text):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(text,encoding='utf-8');os.replace(t,p)
def dump(p,v):atomic(p,json.dumps(v,indent=2,allow_nan=False))
def table(p,rs,fields):
    b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=fields);w.writeheader();w.writerows(rs);atomic(p,b.getvalue())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sound(kind):
    try:
        import winsound
        for f in {'success':[1000,1500],'warning':[750],'error':[350,350,350]}[kind]:winsound.Beep(f,220)
    except (ImportError,OSError,RuntimeError):pass

def hkl(r,b):return tuple(int(r[k+'_'+b]) for k in 'hkl')
def key(h,mode):return min(h,(-h[0],h[1],-h[2])) if mode=='metric2' else h

def components(ids,edges,threshold):
    adj={i:set() for i in ids}
    for e in edges:
        if e['max_overlap']>=threshold:
            a,b=e['i'],e['j'];adj[a].add(b);adj[b].add(a)
    unseen=set(ids);groups=[]
    while unseen:
        root=min(unseen);unseen.remove(root);stack=[root];g=[]
        while stack:
            x=stack.pop();g.append(x);ns=adj[x]&unseen;unseen-=ns;stack.extend(ns)
        groups.append(sorted(g))
    groups.sort(key=lambda g:(-len(g),g[0]))
    return groups,adj

def graph(sets,threshold,mode):
    ids=sorted(sets);edges=[]
    for i,j in itertools.combinations(ids,2):
        a,b=sets[i];c,d=sets[j];n=[len(x&y) for x,y in ((a,c),(a,d),(b,c),(b,d))]
        if max(n):edges.append(dict(i=i,j=j,AA=n[0],AB=n[1],BA=n[2],BB=n[3],max_overlap=max(n),same=max(n[0],n[3]),swapped=max(n[1],n[2])))
    groups,adj=components(ids,edges,threshold);inventory=defaultdict(set)
    for i,(a,b) in sets.items():
        for h in a:inventory[h].add(i)
    count=Counter(map(len,inventory.values()));obs=sum(len(a) for a,b in sets.values());unique=len(inventory)
    union_orbit={min(h,key(T(h),mode)) for h in inventory}
    stats=dict(nodes=len(ids),edges=sum(e['max_overlap']>=threshold for e in edges),components=len(groups),largest_component=max(map(len,groups),default=0),isolated=sum(not v for v in adj.values()),observations_A=obs,unique_HKL_all_local_A=unique,repeated_HKL_all_local_A=sum(n for k,n in count.items() if k>=2),mean_multiplicity_all_local_A=obs/unique if unique else 0,ambiguity_orbits_observed=len(union_orbit),multiplicity_histogram={str(k):v for k,v in sorted(count.items())},edge_counts_by_threshold={str(t):sum(e['max_overlap']>=t for e in edges) for t in (1,2,3,4,5,10)})
    return stats,edges,groups,adj,inventory

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results');p.add_argument('--limit',type=int,default=0);p.add_argument('--allow-partial',action='store_true');p.add_argument('--min-shared',type=int,default=3);p.add_argument('--no-sound',action='store_true');a=p.parse_args()
    if a.limit<0 or a.min_shared<1:p.error('Invalid limit/threshold')
    b=Path(a.results);out=b/'step10';out.mkdir(parents=True,exist_ok=True)
    paths={k:b/v for k,v in dict(frames='frames.csv',ori='step07/frame_orientation.csv',old='step07/orientation_spots.csv',val='step09b/reflection_validation.csv',vf='step09b/frame_validation.csv',vm='step09b/manifest.json',meta='step02/reciprocal_summary.json').items()}
    hashes={k:sha(v) for k,v in paths.items()};frames=read(paths['frames']);ori={r['frame']:r for r in read(paths['ori'])};vf={r['frame']:r for r in read(paths['vf'])};manifest=json.loads(paths['vm'].read_text());
    for k in ('frames','ori','old','meta'):
        if manifest.get('inputs',{}).get(k)!=hashes[k]:raise RuntimeError('Step 09B input differs: '+k+'; rerun Step 09B.')
    if not a.allow_partial and (set(ori)!={r['frame'] for r in frames} or set(vf)!={r['frame'] for r in frames}):raise RuntimeError('Finish Steps 07 and 09B first; --allow-partial is for a pilot only.')
    old=defaultdict(list);new=defaultdict(list)
    for r in read(paths['old']):old[r['frame']].append(r)
    for r in read(paths['val']):new[r['frame']].append(r)
    for f,r in vf.items():
        if len(new[f])!=int(r['recovered']) or sum(x['status']=='conditionally_consistent' for x in new[f])!=int(r['consistent']):raise RuntimeError('Step 09B tables inconsistent: '+f)
    meta=json.loads(paths['meta'].read_text());B=np.array(meta['reciprocal_basis_columns_A^-1']);G=B.T@B;S=np.diag([-1,1,-1]);has2=np.allclose(S.T@G@S,G,atol=1e-10,rtol=1e-8)
    ids={i:f['frame'] for i,f in enumerate(frames,1) if f['frame'] in ori and f['frame'] in vf and ori[f['frame']]['status']=='candidate_indexed'};ids=dict(list(ids.items())[:a.limit]) if a.limit else ids
    raw={};nodes=[];excluded=Counter()
    for i,f in ids.items():
        orig=set();add=set()
        for source,rs,ss in [('original',old[f],orig),('recovered',new[f],add)]:
            for r in rs:
                if source=='original' and int(r['B_passes_gate'])!=1:excluded['original_B_gate_failed']+=1;continue
                if source=='recovered' and (r['status']!='conditionally_consistent' or not(int(r['compatible_A']) and int(r['compatible_B']))):excluded['recovered_not_both_compatible']+=1;continue
                h=hkl(r,'A');j=hkl(r,'B')
                if j!=T(h) or h==(0,0,0):raise RuntimeError('Unexpected HKL transformation: '+f)
                if h in ss or (source=='recovered' and h in orig):excluded['duplicate_HKL']+=1;continue
                ss.add(h)
        if not orig:excluded['empty_common_original_frame']+=1;continue
        raw[i]=(orig,add);nodes.append(dict(i=i,frame=f,original=len(orig),recovered=len(add),combined=len(orig|add)))
    if not raw:raise RuntimeError('No candidate frames with shared compatible observations.')
    result={};fields=['i','j','AA','AB','BA','BB','max_overlap','same','swapped'];graph_data={}
    for mode in ['exact']+(['metric2'] if has2 else []):
        sets0={i:(set(key(h,mode) for h in o),set(key(T(h),mode) for h in o)) for i,(o,w) in raw.items()};sets1={i:(set(key(h,mode) for h in o|w),set(key(T(h),mode) for h in o|w)) for i,(o,w) in raw.items()}
        s0,e0,g0,d0,inv0=graph(sets0,a.min_shared,mode);s1,e1,g1,d1,inv1=graph(sets1,a.min_shared,mode)
        oldedges={(e['i'],e['j']):e for e in e0};edges=[]
        for e in e1:
            olde=oldedges.get((e['i'],e['j']),{});edges.append(dict(e,original_max_overlap=olde.get('max_overlap',0),new_overlap=e['max_overlap']-olde.get('max_overlap',0)))
        table(out/f'pair_connectivity_{mode}.csv',edges,fields+['original_max_overlap','new_overlap'])
        inventory=[]
        for h,fs in sorted(inv1.items()):
            n0=len(inv0.get(h,set()));inventory.append(dict(h=h[0],k=h[1],l=h[2],g_Ainv=float(np.linalg.norm(B@h)),original_frames=n0,combined_frames=len(fs),new_frames=len(fs)-n0,frame_ids=';'.join(map(str,sorted(fs)))))
        table(out/f'hkl_inventory_{mode}.csv',inventory,['h','k','l','g_Ainv','original_frames','combined_frames','new_frames','frame_ids'])
        result[mode]={'original':s0,'combined':s1,'new_edges':s1['edges']-s0['edges'],'new_unique_local_A':s1['unique_HKL_all_local_A']-s0['unique_HKL_all_local_A']}
        graph_data[mode]={'edges':edges,'components':g1,'nodes':[dict(n,degree_original=len(d0[n['i']]),degree_combined=len(d1[n['i']])) for n in nodes], 'top_hkl':sorted(inventory,key=lambda x:(-x['combined_frames'],x['h'],x['k'],x['l']))[:100]}
        print(f'{mode}: {len(raw)} frames | {s0["edges"]} -> {s1["edges"]} edges | {s0["unique_HKL_all_local_A"]} -> {s1["unique_HKL_all_local_A"]} conditional unique HKL',flush=True)
    summary=dict(frames_total=len(frames),frames_with_step09b=len(vf),candidate_frames=len(ids),graph_frames=len(raw),min_shared=a.min_shared,excluded=dict(excluded),original_observations=sum(n['original'] for n in nodes),recovered_observations=sum(n['recovered'] for n in nodes),modes=result,warning='Conditional geometry only. A/B labels local. Overlap is potential under alternative labels, not evidence selecting a branch. All-local-A inventory is hypothetical, not completeness or final HKL. Metric2 identifies only proper twofold symmetry of the lattice; no Friedel or intensity merging. Common-support filter excludes branch-specific observations. No atomic positions, space group, strain or intensity correlations.')
    table(out/'frame_connectivity.csv',graph_data['exact']['nodes'],['i','frame','original','recovered','combined','degree_original','degree_combined']);dump(out/'connectivity_dashboard.json',dict(summary=summary,graphs=graph_data));dump(out/'connectivity_summary.json',summary);dump(out/'manifest.json',dict(version='1.0',inputs=hashes,settings=vars(a)));print(json.dumps(summary,indent=2),flush=True)
    if not a.no_sound:sound('success')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise
