"""usable-frame rule vs half-set CC1/2 on real data (CC1/2 is internal, no CIF)."""
import sys,json,pickle,numpy as np; sys.path.insert(0,__file__.rsplit('/',1)[0]); import ambiguity,merge,pipeline
R=sys.argv[1]; F=pickle.load(open(R+'/index_true.pkl','rb')); D=pickle.load(open(R+'/index_decoy.pkl','rb')); out=[]
rules={'current':lambda f,d:pipeline.usable(f),
 'L60_r1.5':lambda f,d:pipeline.usable(f) and f['L']>60 and f['L']/f['n']>1.5,
 'L80_r1.5':lambda f,d:pipeline.usable(f) and f['L']>80 and f['L']/f['n']>1.5,
 'margin30':lambda f,d:pipeline.usable(f) and f['L']-d.get('L',-99)>30,
 'margin60':lambda f,d:pipeline.usable(f) and f['L']-d.get('L',-99)>60,
 'L60_margin30':lambda f,d:pipeline.usable(f) and f['L']>60 and f['L']-d.get('L',-99)>30}
for k,r in rules.items():
    U=[dict(f) for f,d in zip(F,D) if r(f,d)]; ambiguity.normalise(U); s,z,info=ambiguity.solve(U,nstart=10)
    T=merge.table(merge.apply(U,s)); c=merge.cc_half(T,nrep=8); o=dict(rule=k,n=len(U),cc_half=c[0],sd=c[1],n_unique=c[2],median_z=float(np.median(z)),obj_over_null=info['objective']/info['null_mean'],agree=info['agree'])
    print(o,flush=True); out.append(o)
json.dump(out,open(R+'/selection_test.json','w'),indent=1)
