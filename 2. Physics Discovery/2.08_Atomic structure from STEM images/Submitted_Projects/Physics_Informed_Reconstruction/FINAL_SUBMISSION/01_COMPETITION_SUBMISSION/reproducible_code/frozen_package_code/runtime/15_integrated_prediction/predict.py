from export_frame import standard
import sys
sys.path[:0]=['.','10_ML2_candidate_pool','12_multi_objective_ranking','15_integrated_prediction']
from ml2 import *
from physical_only import physical,finish
from api import generate_candidates
from enrich import calc,info
def predict(image,formula,n=400,mode='ML2'):
 im=np.array(image,float);assert im.shape==(256,256)
 d=generate_candidates(im,formula);fx,s=physical(d,-1);rs=list(map(json.loads,s));p=finish(pd.DataFrame(fx))
 ex=pd.DataFrame(calc(im,rs,3),columns=['sample_id','candidate_id',*info]).drop(columns='seed_area')
 x=p.merge(ex,on=['sample_id','candidate_id']);candidates,index=query(rs,x,im)
 x=make_frame(x,pd.DataFrame(index,columns=fields));x=x[x.valid].reset_index(drop=True)
 if not len(x):raise ValueError('No valid projected template')
 bundle=joblib.load(dest/str(n)/'frozen.joblib');r,z,m=infer(x,bundle)
 if mode=='ML2':mode=bundle[2]
 if mode=='H3':z['H3']=x.tag.eq('BH3').astype(float)
 j=z[mode].idxmax()
 if not np.isfinite(z[mode][j]) or (mode in ('B3','H3') and z[mode][j]==0):j=z.B3.idxmax()
 t=next(t for t in candidates if t['uid']==x.uid[j])
 L=np.array(t['L']);c=t['c'];frac=np.c_[np.array(t['xy'])%1,(.5+np.array(t['z'])/c)%1]
 L,frac=standard(L,frac)
 return dict(uid=t['uid'],scorer=mode,lattice=[[float(a),float(b),0] for a,b in L]+[[0,0,c]],elements=t['elements'],frac=frac.tolist(),candidate_calibrated_score=float(r.cal_hit[j]),score=float(z[mode][j]))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('formula');p.add_argument('--n',type=int,default=400);p.add_argument('--mode',default='ML2')
 a=p.parse_args();print(json.dumps(predict(Image.open(a.image),a.formula,a.n,a.mode)))
