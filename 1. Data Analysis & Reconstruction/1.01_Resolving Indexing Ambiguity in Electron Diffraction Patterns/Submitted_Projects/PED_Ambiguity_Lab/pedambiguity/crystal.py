"""CIF unit cell, optional H/C/O electron factors with explicit symmetry operations."""
from pathlib import Path
from fractions import Fraction
import shlex,re
import numpy as np
T=np.array([[0,0,1],[0,-1,0],[1,0,0]],int)
COEFF={'H':([.0349,.1201,.197,.0573,.1195],[.5347,3.5867,12.3471,18.9525,38.6269]),'C':([.0893,.2563,.757,1.0487,.3575],[.2465,1.71,6.4094,18.6113,50.2523]),'O':([.0974,.2921,.691,.699,.2039],[.2067,1.3815,4.6943,12.7105,32.4726])}
def num(s):
    return float(re.sub(r"\(\d+\)$","",s))
def tokens(text):
    lines=text.splitlines();i=0
    while i<len(lines):
        line=lines[i];i+=1
        if line.startswith(";"):
            body=[]
            while i<len(lines) and not lines[i].startswith(";"):
                body.append(lines[i]);i+=1
            if i==len(lines): raise ValueError("Unterminated CIF text")
            i+=1
            yield "\n".join(body)
        else:
            lex=shlex.shlex(line,posix=True);lex.whitespace_split=True;lex.commenters="#"
            yield from lex
def parse(path):
    t=list(tokens(Path(path).read_text(encoding="utf-8",errors="replace")));sc={};loops=[];i=0
    if sum(v.lower().startswith("data_") for v in t)!=1:
        raise ValueError("Supply a single-block CIF")
    def boundary(x):return x.lower().startswith(("_","data_","save_")) or x.lower() in ("loop_","stop_")
    while i<len(t):
        k=t[i].lower();i+=1
        if k=="loop_":
            tags=[]
            while i<len(t) and t[i].startswith("_"):tags.append(t[i].lower());i+=1
            vals=[]
            while i<len(t) and not boundary(t[i]):vals.append(t[i]);i+=1
            if not tags or len(vals)%len(tags):raise ValueError("Malformed CIF loop")
            loops.append([dict(zip(tags,vals[j:j+len(tags)])) for j in range(0,len(vals),len(tags))])
        elif k.startswith("_"):
            if i>=len(t):raise ValueError("Missing CIF value")
            sc[k]=t[i];i+=1
    return sc,loops
def basis(sc):
    a,b,c=[num(sc["_cell_length_"+x]) for x in "abc"]
    al,be,ga=np.deg2rad([num(sc["_cell_angle_"+x]) for x in ("alpha","beta","gamma")])
    if min(a,b,c)<=0 or abs(np.sin(ga))<1e-8:raise ValueError("Invalid CIF cell")
    z=c*(np.cos(al)-np.cos(be)*np.cos(ga))/np.sin(ga)
    v=c*c-(c*np.cos(be))**2-z*z
    if v<=0:raise ValueError("Invalid unit-cell angles")
    D=np.array([[a,b*np.cos(ga),c*np.cos(be)],[0,b*np.sin(ga),z],[0,0,np.sqrt(v)]])
    return D,np.linalg.inv(D).T
def _op(expr):
    xyz=expr.lower().replace(" ","").split(",")
    if len(xyz)!=3:raise ValueError("Unsupported symmetry operation")
    R=np.zeros((3,3));t=np.zeros(3)
    for i,part in enumerate(xyz):
        for tok in re.findall(r"[+-]?[^+-]+",part):
            if re.fullmatch("[+-]?[xyz]",tok):R[i,"xyz".index(tok[-1])]+= -1 if tok[0]=="-" else 1
            else:t[i]+=float(Fraction(tok))
    if abs(abs(np.linalg.det(R))-1)>1e-8:raise ValueError("Malformed symmetry")
    return R,t
class Crystal:
    def __init__(self,path):
        self.scalars,self.loops=parse(path);self.D,self.B=basis(self.scalars)
        self.volume=abs(np.linalg.det(self.D));self.atoms=[];self.intensity_note=""
        self.ops=[]
        try:
            sym=[v[k] for lp in self.loops for v in lp for k in ("_space_group_symop_operation_xyz","_symmetry_equiv_pos_as_xyz") if k in v]
            if not sym:
                if self.scalars.get("_space_group_it_number","")=="1" or self.scalars.get("_space_group_name_h-m_alt","").replace(" ","").lower()=="p1":sym=["x,y,z"]
                else:raise ValueError("CIF lacks explicit symmetry operations")
            self.ops=[_op(x) for x in sym]
            rows=[v for lp in self.loops for v in lp if "_atom_site_fract_x" in v]
            adp={v["_atom_site_aniso_label"]:v for lp in self.loops for v in lp if "_atom_site_aniso_label" in v}
            if not rows:raise ValueError("No atomic sites")
            for v in rows:
                el=re.match(r"[A-Za-z]+",v.get("_atom_site_type_symbol","")).group().capitalize()
                if el not in COEFF:raise ValueError("Electron intensity model currently supports only H, C and O")
                x=np.array([num(v["_atom_site_fract_"+k]) for k in "xyz"])
                occ=num(v.get("_atom_site_occupancy","1")); u=num(v.get("_atom_site_u_iso_or_equiv","0"))
                U=None
                if v.get("_atom_site_label") in adp:
                    row=adp[v["_atom_site_label"]];a=lambda j:num(row["_atom_site_aniso_u_"+j])
                    U=np.array([[a("11"),a("12"),a("13")],[a("12"),a("22"),a("23")],[a("13"),a("23"),a("33")]])
                seen=[]
                for R,t in self.ops:
                    pos=(R@x+t)%1
                    if any(np.linalg.norm((pos-z+.5)%1-.5)<1e-7 for z in seen):continue
                    seen.append(pos);self.atoms.append((el,pos,occ,u,U,R))
            self.intensity_note="H/C/O model with explicit CIF symmetry"
        except (ValueError,KeyError,AttributeError,ZeroDivisionError) as e:
            self.atoms=[];self.intensity_note=str(e)
    def lattice(self,qmax):
        lim=np.ceil(qmax*np.linalg.norm(self.D,axis=0)).astype(int)
        if np.prod(2*lim+1)>2_000_000:raise ValueError("Reciprocal enumeration too large: check calibration/qmax")
        h=np.stack(np.meshgrid(*[np.arange(-i,i+1) for i in lim],indexing="ij"),-1).reshape(-1,3)
        r=np.linalg.norm(h@self.B.T,axis=1)
        return h[(r>1e-10)&(r<=qmax)]
    def F(self,h):
        if not self.atoms:raise ValueError(self.intensity_note)
        h=np.asarray(h,float);r=np.linalg.norm(h@self.B.T,axis=1);s2=(r/2)**2
        f=np.zeros(len(h),complex)
        for el,x,occ,u,U,R in self.atoms:
            a,b=map(np.asarray,COEFF[el]);fe=np.exp(-s2[:,None]*b)@a
            if U is None:dw=r*r*u
            else:
                q=(h@R)*np.linalg.norm(self.B,axis=0)
                dw=np.einsum("ni,ij,nj->n",q,U,q)
            f+=occ*fe*np.exp(-2*np.pi**2*dw+2j*np.pi*(h@x))
        return f
    def point_key(self,h):
        h=np.asarray(h,int)
        # Include actual point symmetries and Friedel pairing for grouping.
        return min(tuple(np.rint(sign*(h@R)).astype(int)) for R,_ in (self.ops or [(np.eye(3),None)]) for sign in (1,-1))
    def group(self,h,swap=True):
        return min(self.point_key(h),self.point_key(h@T.T)) if swap else self.point_key(h)
