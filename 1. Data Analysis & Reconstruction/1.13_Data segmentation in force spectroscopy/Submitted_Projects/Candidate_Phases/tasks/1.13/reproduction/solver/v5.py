"""Version 5 = version 4 inputs + one extra rule, for small second phases:
if the frozen gates say 1, but the two-region split is found again in the backward scan (independent fit: ARI >= 0.70, worst-region overlap >= 0.75)
and is compact (interior >= 0.26, neighbour excess >= 0.60) and separated (d >= 1.7), answer 2, "not sure, 1-2".
Development values: droplets 0.85 / 0.88, one-material crops 0.52-0.54 / 0.55-0.57."""
import sys; sys.path.insert(0,__file__.rsplit('/',1)[0])
from v4 import *
def extra(r):
    if r["k"]!=1: return False
    c=[x for x in r["cand_summary"] if x["k"]==2]
    return bool(c and c[0]["pass_ari"]>=.70 and c[0]["min_dice"]>=.75 and c[0]["min_int"]>=.26 and c[0]["min_nb_rel"]>=.60 and c[0]["min_d"]>=1.7)
def answer(M):
    r,P=count(M); r=dict(r); r["extra"]=extra(r)
    if r["extra"]:
        W=V._weighted_subspace(P["full_Za_sm"],P["r_pass_ch"])[0]; l,_,_=V._fit_gmm_grid(W,P["full_valid"],2,seed=0); c=[x for x in r["cand_summary"] if x["k"]==2][0]
        if (l==1).sum()>(l==0).sum(): l=1-l
        r.update(k=2,k_low=1,k_high=max(2,r["k_high"]),status="not_sure",labels=l,area_fracs=[float((l==k).mean()) for k in (0,1)],ver_pass_ari=c["pass_ari"],reason="repeatable small phase")
    return r,P
def summ(r): return dict(k=r["k"],low=r["k_low"],high=r["k_high"],status=r["status"],extra=r["extra"],areas=[round(x,3) for x in r["area_fracs"]],pass_ari=None if np.isnan(r["ver_pass_ari"]) else round(float(r["ver_pass_ari"]),3),cand=r["cand_summary"][:3])
def run5(target):
    import ref
    M,m,step=load(target); (a,_),(b,_)=answer(M),answer(swap(M)); o=dict(target=target,fwd=summ(a),bwd=summ(b)); o["fb_ari"]=float(ARI(a["labels"].ravel(),b["labels"].ravel())) if min(a["k"],b["k"])>1 else None
    np.savez_compressed(f"out/v5_{target.replace(':','_')}.npz",a=a["labels"],b=b["labels"])
    if ":" not in target:
        R=ref.reference(target)[0][::step,::step]; o["ps_height"]=float(R.mean()); z=np.load(f"out/lab_{target}.npz"); o["ref"]={"v5":scores(a["labels"],R),"v5_b":scores(b["labels"],R),**{k:scores(z[k],R) for k in ("ours","ours_b","kmeans","kmeans2","height","otsu_adh")}}
    json.dump(o,open(f"out/v5_{target.replace(':','_')}.json","w"),indent=1,default=float); print(target,"v5",o["fwd"]["k"],[o["fwd"]["low"],o["fwd"]["high"]],o["fwd"]["status"],o["fwd"]["areas"],"bwd",o["bwd"]["k"],"fb",o["fb_ari"],"PS by height",o.get("ps_height"),o.get("ref"),flush=True)
if __name__=="__main__":
    for k in sys.argv[1:]: run5(k)
