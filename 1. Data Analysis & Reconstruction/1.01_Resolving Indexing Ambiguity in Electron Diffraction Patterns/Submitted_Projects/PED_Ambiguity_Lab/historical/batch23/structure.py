"""Aspirin CIF electron structure factors (neutral-atom Peng 1996, five Gaussians).
Source DOI 10.1107/S0108767395014371; coefficients https://yseto.net/en/elements-e/el-7.
"""
from pathlib import Path
import numpy as np,re,shlex,collections
P=Path('batch23/CSD_ACSALA33_Acetylsalicylic acid .cif')
# a_i, b_i; s=|g|/2 in Angstrom^-1
COEFF={'H':([.0349,.1201,.197,.0573,.1195],[.5347,3.5867,12.3471,18.9525,38.6269]),'C':([.0893,.2563,.757,1.0487,.3575],[.2465,1.71,6.4094,18.6113,50.2523]),'O':([.0974,.2921,.691,.699,.2039],[.2067,1.3815,4.6943,12.7105,32.4726])}
def num(s):return float(s.split('(')[0])
def cifloop(text,tag):
 lines=text.splitlines();i=next(i for i,v in enumerate(lines) if v.strip()==tag)
 start=i
 while start>0 and lines[start-1].strip().startswith('_'):start-=1
 end=i
 while end<len(lines) and lines[end].strip().startswith('_'):end+=1
 keys=[v.strip() for v in lines[start:end]];rows=[]
 for l in lines[end:]:
  l=l.strip()
  if not l or l.startswith(('_','loop_','data_','#',';')):break
  v=shlex.split(l);assert len(v)==len(keys),(keys,l)
  rows.append(dict(zip(keys,v)))
 return rows
def load(B):
 txt=P.read_text();sites=cifloop(txt,'_atom_site_label');aniso=cifloop(txt,'_atom_site_aniso_label')
 A={r['_atom_site_aniso_label']:r for r in aniso}
 sy=[r['_space_group_symop_operation_xyz'].replace(' ','') for r in cifloop(txt,'_space_group_symop_operation_xyz')]
 assert sy==['x,y,z','-x,y+1/2,-z+1/2','-x,-y,-z','x,-y-1/2,z-1/2'],sy
 rs=np.array([np.diag([1,1,1]),np.diag([-1,1,-1]),np.diag([-1,-1,-1]),np.diag([1,-1,1])]);ts=np.array([[0,0,0],[0,.5,.5],[0,0,0],[0,-.5,-.5]])
 atom=[]
 for s in sites:
  label=s['_atom_site_label'];el=s['_atom_site_type_symbol'];x=np.array([num(s['_atom_site_fract_'+j]) for j in 'xyz']);u=num(s['_atom_site_U_iso_or_equiv']);occ=num(s['_atom_site_occupancy'])
  if label in A:
   r=A[label];a=lambda j:num(r['_atom_site_aniso_U_'+j]);U=np.array([[a('11'),a('12'),a('13')],[a('12'),a('22'),a('23')],[a('13'),a('23'),a('33')]])
   assert np.min(np.linalg.eigvalsh(U))>0
  else:U=None
  for R,t in zip(rs,ts):atom.append((el,(R@x+t)%1,occ,u,U,R))
 assert collections.Counter(t[0] for t in atom)=={'C':36,'H':32,'O':16}
 return atom
def factors(h,B,atoms,anisotropic=True):
 h=np.asarray(h,dtype=float);gl=np.linalg.norm(h@B.T,axis=1);s2=(gl/2)**2
 F=np.zeros(len(h),complex)
 for el,x,occ,u,U,R in atoms:
  a,b=map(np.asarray,COEFF[el]);fe=np.exp(-s2[:,None]*b)@a
  if anisotropic and U is not None:
   k=(h@R)*np.linalg.norm(B,axis=0);d=np.einsum('ni,ij,nj->n',k,U,k)
  else:d=gl**2*u
  F+=occ*fe*np.exp(-2*np.pi**2*d+2j*np.pi*(h@x))
 return np.abs(F)**2
def tests(B,atoms):
 h=np.array([[0,1,0],[0,3,0],[1,0,1],[2,0,1],[1,0,2],[2,3,4]])
 I=factors(h,B,atoms)
 assert max(I[:4])<1e-18,I
 assert np.allclose(I,factors(-h,B,atoms),atol=1e-10)
 return {'atoms':len(atoms),'composition':'C36 H32 O16','systematic_absence_max_I':float(max(I[:4])),'friedel_max_difference':float(max(abs(I-factors(-h,B,atoms))))}
