"""Post-freeze check of the charge-flipping map against the CIF (the CIF never enters the phasing).
Map CC over all origin shifts (and inversion) vs a random-phase null; atom recovery = CIF non-H atoms within 0.5 A of a map peak."""
import sys,os,json,numpy as np,gemmi; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from cell import *
import charge_flip as cf
from scipy import ndimage as ndi
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=H+'/results'; N=np.array(cf.N)
st=gemmi.read_small_structure(H+'/data/sealed_cif/aspirin.cif'); st.change_occupancies_to_crystallographic(); c=gemmi.StructureFactorCalculatorE(st.cell)
Fc=np.zeros(cf.N,complex)
for h in cf.idx: Fc[tuple(h%N)]=c.calculate_sf_from_small_structure(st,[int(x) for x in h])
Fc[0,0,0]=0; rc=np.fft.ifftn(Fc).real; rc=(rc-rc.mean())/rc.std()
def best_cc(rho):
    r=(rho-rho.mean())/rho.std(); o=[]
    for s in (r,r[::-1,::-1,::-1]):
        x=np.fft.ifftn(np.fft.fftn(rc)*np.conj(np.fft.fftn(s))).real/r.size; i=np.unravel_index(x.argmax(),x.shape); o.append((x.max(),i,s))
    return max(o,key=lambda t:t[0])
sites=[s for s in st.get_all_unit_cell_sites() if s.element.name!='H']; Fr=np.array([[s.fract.x,s.fract.y,s.fract.z] for s in sites])%1
orth=np.linalg.inv(Bmat(CELL)).T   # fractional -> Cartesian (A)
if __name__=='__main__':
    out={}
    for f in sorted(x for x in os.listdir(R) if x.startswith('cf_map_A_')):
        rho=np.load(R+'/'+f); cc,shift,s=best_cc(rho); s=np.roll(s,shift,axis=(0,1,2))
        pk=(s==ndi.maximum_filter(s,size=3,mode='wrap'))&(s>0); P=np.argwhere(pk); v=s[pk]; P=P[np.argsort(-v)][:len(sites)+8]/N
        d=[np.min(np.linalg.norm(((P-x+.5)%1-.5)@orth.T,axis=1)) for x in Fr]; out[f]=dict(map_cc=float(cc),n_nonH_atoms_P1=len(sites),atoms_within_0p5A=int(np.sum(np.array(d)<.5)),atoms_within_0p8A=int(np.sum(np.array(d)<.8)),median_dist=float(np.median(d)))
    rng=np.random.default_rng(0); null=[]
    for k in range(10):
        F=np.zeros(cf.N,complex); F[cf.ix]=cf.A*np.exp(1j*rng.uniform(0,2*np.pi,len(cf.A))); null.append(best_cc(np.fft.ifftn(F).real)[0])
    out['null_random_phases_map_cc']=dict(mean=float(np.mean(null)),max=float(np.max(null)))
    json.dump(out,open(R+'/charge_flip_validation.json','w'),indent=1); print(json.dumps(out,indent=1))
