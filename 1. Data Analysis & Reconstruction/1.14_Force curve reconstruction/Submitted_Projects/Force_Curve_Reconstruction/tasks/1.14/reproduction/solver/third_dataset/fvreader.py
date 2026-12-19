"""Reader for Bruker Force Volume .spm (NanoScope 10). Parses header text and int32 blocks only; nothing in the file is executed.
Storage of each curve, checked in check_reader.py: approach (na samples, missing ones = -2^31 at its end), retract (nr samples), hold (nh samples)."""
import sys,os,re,pathlib; [os.environ.setdefault(k,"3") for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS")]
sys.dont_write_bytecode=True; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE.parent/"offset"),str(HERE.parent/"second_dataset/code")]; OUT=HERE/"out"; OUT.mkdir(exist_ok=True)
import numpy as np; from pfc import header,sec,num
D3=pathlib.Path(os.environ.get("AFM114_THIRD",HERE/"data")); BAD=-2**31
def info(p):
    S=header(p); ch=sec(S,"Ciao force image list"); 
    if not ch: return dict(path=p,force=False,images=[d.get("@2:Image Data") for d in sec(S,"Ciao image list")])
    f=sec(S,"Ciao force list")[0]; a=sec(S,"Ciao scan list")[0]; allk={k:v for _,d in S for k,v in d.items()}; im=sec(S,"Ciao image list")[0]
    nx=int(a["Samps/line"]); ny=int(im["Number of lines"]); na,nr=map(int,ch[0]["Samps/line"].split()); c={re.search(r'"(.*?)"',d["@4:Image Data"])[1]:d for d in ch}; d=c["Deflection Error"]
    n=int(d["Data length"])//int(d["Bytes/pixel"])/(nx*ny); lsb=lambda d:float(re.search(r"\(([\d.eE-]+)",d["@4:Z scale"])[1])
    return dict(path=p,force=True,nx=nx,ny=ny,n=n,na=na,nr=nr,nh=int(f["Hold Samples"]),bpp=int(d["Bytes/pixel"]),off=int(d["Data offset"]),size=os.path.getsize(p),lsb=lsb(d),sens=num(allk["@Sens. DeflSens"]),k=float(d["Spring Constant"]),
      zoff=int(c["Height Sensor"]["Data offset"]) if "Height Sensor" in c else None,zlsb=lsb(c["Height Sensor"]) if "Height Sensor" in c else None,zsens=num(allk["@Sens. ZsensSens"]),channels=list(c),trig_nm=num(f["@4:Trig Threshold Deflection"])*num(allk["@Sens. DeflSens"]),ramp_nm=num(d["@4:Ramp Size"])*num(allk["@Sens. Zsens"]),
      rate=float(f["Scan rate"]),vr=float(f["Reverse vel."]),scan=a["Scan Size"],xo=num(a["X Offset"]),yo=num(a["Y Offset"]),date=allk["Date"],wn=num(allk["@2:SpirLaserWavelength"].replace("cm-1","")),start=im.get("Frame direction"),holdtype=f["Hold Type"],hold_s=f["Hold Time"],fdp=a.get("Force Data Points"),zdir=f.get("Z direction"),fvdir=f.get("FV Line Direction"))
def block(i,step=1,height=False):
    """(rows, cols, n) int32 of every step-th row and column; missing samples stay -2^31"""
    n=int(i["n"]); A=np.memmap(i["path"],"<i4","r",i["zoff" if height else "off"],(i["ny"],i["nx"],n)); s=step//2; return np.array(A[s::step,s::step])
def force(i,step=1):
    """nN, missing = nan; raw level kept (no baseline removed)"""
    A=block(i,step); F=A.astype("f8")*(i["lsb"]*i["sens"]*i["k"]); F[A==BAD]=np.nan; return F
