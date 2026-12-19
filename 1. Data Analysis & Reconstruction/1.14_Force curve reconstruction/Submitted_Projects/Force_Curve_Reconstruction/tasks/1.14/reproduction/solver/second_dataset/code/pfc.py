"""Minimal reader for Bruker PeakForce Capture (.pfc, NanoScope 9.4) + the matching .spm images. Reads data only; runs nothing from the files."""
import os; os.environ.setdefault("OMP_NUM_THREADS","2"); os.environ.setdefault("VECLIB_MAXIMUM_THREADS","2"); os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import re, pathlib, numpy as np
H=pathlib.Path(os.environ.get("AFM114_WORK",pathlib.Path(__file__).resolve().parents[1]/"work")); U=H/"unpacked"
def rawdir(s): return U/s/s/"RAW AFM"
MAPS={ # short name: (folder, file stem, FD export folders)
 "S0":("Surface","PPP-FMR-4_IW-0.0_00166"),"S2":("Surface","PPP-FMR-4_IW-2_B3535.0_00000"),"S5":("Surface","PPP-FMR-4_IW-5_B3535.0_00082"),
 "S10":("Surface","PPP-FMR-4_IW-10_B3535.0_00000"),"S15":("Surface","PPP-FMR-19_IW-15_B3535.0_00000"),
 "X0":("X-AFM","PPP-FMR-1_X-AFM_IW-0.0_00002"),"X1":("X-AFM","PPP-FMR-4_X-AFM_IW-1_B3535.0_00002"),"X1b":("X-AFM","PPP-FMR-4_X-AFM_IW-1_B333.0_00011"),
 "X2":("X-AFM","PPP-FMR-2_X-AFM_IW-2_B3535.0_00001"),"X5":("X-AFM","PPP-FMR-4_X-AFM_IW-5_B3535.0_00002"),"X10":("X-AFM","PPP-FMR-4_X-AFM_IW-10_B3535.0_00001"),
 "X15":("X-AFM","PPP-FMR-19_X-AFM_IW-15_B3535.0_00002")}
def header(p):
    with open(p,"rb") as f: t=f.read(1<<20)
    t=t[:t.index(b"\\*File list end")].decode("latin1"); S=[]
    for l in t.splitlines():
        l=l.strip()
        if l.startswith("\\*"): S.append((l[2:],{}))
        elif l.startswith("\\") and S and ":" in l:
            k,v=(l[1:].split(": ",1)+[""])[:2]; S[-1][1].setdefault(k.strip(),v.strip())
    return S
def sec(S,n): return [d for k,d in S if k==n]
def num(s): return float(re.findall(r"[-+]?\d[\d.]*(?:[eE][-+]?\d+)?",s)[-1])
def info(name):
    folder,stem=MAPS[name]; p=rawdir(folder)/(stem+".pfc"); S=header(p); f=sec(S,"Ciao force image list")[0]; a=sec(S,"Ciao scan list")[0]
    allk={k:v for _,d in S for k,v in d.items()}
    ny=int(sec(S,"Ciao image list")[0]["Number of lines"]); nx=int(sec(S,"Ciao image list")[0]["Samps/line"])
    off,ln=int(f["Data offset"]),int(f["Data length"]); lsb=float(re.search(r"\(([\d.eE-]+) V/LSB",f["@4:Z scale"])[1])
    return dict(path=p,nx=nx,ny=ny,off=off,len=ln,hdr_bpp=f["Bytes/pixel"],samps=f["Samps/line"],lsb_V=lsb,k=num(f["Spring Constant"]),sens=num(allk["@Sens. DeflSens"]),
      setpoint_nN=num(allk["@2:SoftHarmoniXSetpoint"])*num(allk["@Sens. ForceDeflSens"]),amp=float(allk["Peak Force Amplitude"]),
      sync=float(allk["Sync Distance"]),syncq=float(allk["Sync Distance QNM"]),f_kHz=num(allk["@2:DriveFrequency3SoftHarmoniX"]),lp_kHz=num(allk["@2:DeflLowPassFrequencySoftHarmoniX"]),
      rate=float(a["Scan Rate"]),size=a.get("Scan Size"),linedir=f.get("Line Direction"),imgdir=sec(S,"Ciao image list")[0].get("Line Direction"),ver=allk["Version"],capdir=a.get("Capture direction"),
      fvdir=allk.get("FV Line Direction"),date=allk.get("Date"),tipR=allk.get("Tip Radius"))
def raw(name):
    i=info(name); n=i["len"]//4//(i["nx"]*i["ny"]); return np.memmap(i["path"],"<i4","r",i["off"],(i["ny"],i["nx"],n)),i
def spm(name):
    folder,stem=MAPS[name]; p=rawdir(folder)/(stem+".spm"); S=header(p); sens={k:v for _,d in S for k,v in d.items() if k.startswith("@Sens.")}; o=[]
    for d in sec(S,"Ciao image list"):
        z=d["@2:Z scale"]; o.append(dict(name=d["@2:Image Data"],off=int(d["Data offset"]),len=int(d["Data length"]),ny=int(d["Number of lines"]),nx=int(d["Samps/line"]),z=z,
          sens=sens.get("@"+re.search(r"\[(.*?)\]",z)[1]) if "[" in z else None,dir=d.get("Line Direction")))
    return p,o
N=255                                        # real samples per curve (one of the 256 is padding)
def series(B):
    """raw (...,256) -> time-ordered counts (...,255): stored approach half is time-reversed, its last entry is padding"""
    return np.concatenate([B[...,126::-1],B[...,128:]],-1)
T=np.arange(1,256)                            # sample times, units of 2 us, inside the 256-sample period
def far_phase(i): return (i["syncz"]+128)%256
