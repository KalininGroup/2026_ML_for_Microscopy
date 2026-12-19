from controls import *
from blind_solver import *
def solve(im):
 start=time.perf_counter();B0,score,spots,cols=analyze(im);base=[]
 if cols:
  cell=Cell(im,B0[:,::-1]*S);u=np.array(cols)[:,:2];base=row(0,'G4','original',cell,cell.fit(u),start);base['weights']=js(np.array(cols)[:,2]/np.max(np.array(cols)[:,2]))
 sparse=list(convs(im))[-1][1];lat=lattices(im,np.array([r[1:3][::-1] for r in spots])[:150]);records=[];events=[];images={}
 for j,((quality,corr,ft,hit),P,_) in enumerate(lat,1):
  c=Cell(im,P*S);z=c.fold(sparse);fit=c.fit(maxes(z,c.L,.08),4);r=row(0,'G4','joint',c,fit,start,rank=j)
  ev=[];f,name,gs,R,t,g,az=refine(c,z,ev);s=row(0,'G4','symmetry',c,f,start,name,j)
  for e in [r,s]:e.update(quality=quality,ac=corr,fft=ft,peak_support=hit,fold=c.fold_error,groups=js(gs),loss=e['RMSE']+.65*c.fold_error+.15*e['Mhat']+4*(1-quality))
  s.update(rotations=js(R),translations=js(t),orbit_sizes=js([len(o[2]) for o in g]),representatives=js(f[0][np.cumsum([0]+[len(o[2]) for o in g[:-1]])]))
  events.extend([[j,*v] for v in ev]);records.extend([r,s]);images[j]=[c.y,z,az,c.render(f),c.render(fit),look(c.y,c.x).reshape(im.shape),avg(c.y,R,t),f[2]]
 if not base:
  base=dict(records[0],method='original',Mhat=0,uv='[]',weights='[]',L='[[0.1,0],[0,0.1]]',pearson=0,RMSE=im.std(),seconds=0)
 return [base]+records,events,images
