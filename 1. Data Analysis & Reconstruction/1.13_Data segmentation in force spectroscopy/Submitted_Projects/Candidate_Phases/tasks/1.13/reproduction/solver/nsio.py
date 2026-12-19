"""Reader for the nine 2026 Nanosurf .nhf maps (file layout 2.x) and the old example map.
interaction (int16 counts) = Fast In Deflection - Free Wave - (NMA Deflection Baseline - Free Wave Baseline)
That is exactly how the stored 'NMA Interaction' of the 2023 example file was made (checked there: constant offset, zero spread).
Only index slices are read. Closed maps raise unless OPEN_CLOSED=1 is set (by run_final.py)."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v,"3")
import pathlib, numpy as np, h5py
D=pathlib.Path(os.environ["NHF_DIR"])
F={"S20":"2026-10-20_13-55-19_WMNMA_WM0.8PTD_SBS-PS_10kHz.nhf",
   "S13":"2026-10-13_11-47-28_WMNMA_WM0.8PTD_SBS-PS_SP0.06.nhf",
   "P22a":"fast_WNMA_self_adjust_air_PS-LDPE_106.0deg_2026-02-22_12-31-40.nhf",
   "P22b":"fast_WNMA_self_adjust_air_PS-LDPE_95.41176470588235deg_2026-02-22_17-05-32.nhf",
   "P22c":"fast_WNMA_self_adjust_air_PS-LDPE_104.875deg_2026-02-22_19-28-08.nhf",
   "P22d":"fast_WNMA_self_adjust_air_PS-LDPE_96.47058823529412deg_2026-02-22_22-28-13.nhf",
   "P23a":"fast_WNMA_self_adjust_air_PS-LDPE_106.0deg_2026-02-23_09-00-56.nhf",
   "P23b":"fast_WNMA_self_adjust_air_PS-LDPE_95.41176470588235deg_2026-02-23_11-41-17.nhf",
   "P23c":"fast_WNMA_self_adjust_air_PS-LDPE_106.0deg_2026-02-23_12-57-24.nhf"}
DEV=("S20","P22a","P22d"); CLOSED=tuple(k for k in F if k not in DEV)
SEG={"fwd":"subgroup_0000","bwd":"subgroup_0001"}
class Map:
    def __init__(s,key,seg="fwd",topo_only=False):
        if key in CLOSED and not topo_only and os.environ.get("OPEN_CLOSED")!="1": raise PermissionError(f"{key} is closed until the final run")
        s.key=key; s.f=h5py.File(D/F[key],"r"); g=s.g=s.f["group_0000"]; a=s.a=g.attrs
        s.S=float(a["spm_probe_calibration_deflection_sensitivity"])*1e9; s.k=float(a["spm_probe_calibration_spring_constant"])
        s.c=5/32768*s.S*s.k                       # nN per count
        q=g[SEG[seg]]; assert q.attrs["segment_name"]=={"fwd":"Forward","bwd":"Backward"}[seg]
        s.ch={q[n].attrs["signal_name"]:q[n] for n in q if "signal_name" in q[n].attrs}
        s.nx,s.ny=(int(v) for v in q.attrs["rect_axis_size"]); s.size_um=float(a["rect_axis_range"][0])*1e6
        s.fw=g["dataset_0000"][:].astype("f8"); s.n=len(s.fw); s.fwb=float(g["dataset_0002"][0])
        s.free_nm=s.fw*5/32768*s.S
        s.topo_only=topo_only
    def topo(s): return s.ch["Topography"][:].reshape(s.ny,s.nx)*1e9
    def pos(s):
        o=[]
        for c in "XY":
            d=s.ch["Position "+c]; m=d.attrs["signal_calibration_max"]; o.append(d[:].reshape(s.ny,s.nx)/2**31*m*1e6)
        return o
    def rows(s,r0,r1,step=1):
        """interaction force, nN, float32, (rows, nx//step, n); every step-th pixel of rows r0..r1 step"""
        assert not s.topo_only
        d=s.ch["Fast In Deflection (16bit)"]; b=s.ch["NMA Deflection Baseline"]; o=[]
        for r in range(r0,r1,step):
            x=d[r*s.nx*s.n:(r+1)*s.nx*s.n].reshape(s.nx,s.n)[::step].astype("f4")
            o.append((x-s.fw.astype("f4")-(b[r*s.nx:(r+1)*s.nx][::step,None].astype("f4")-s.fwb))*s.c)
        return np.stack(o).astype("f4")
    def cube(s,step=1,off=0): return s.rows(off,s.ny,step)
