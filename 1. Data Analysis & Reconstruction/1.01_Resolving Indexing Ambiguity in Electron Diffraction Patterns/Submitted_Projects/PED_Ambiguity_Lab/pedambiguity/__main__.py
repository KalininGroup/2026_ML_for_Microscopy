import argparse,json,sys
from .pipeline import run
def main():
    a=argparse.ArgumentParser(description="PED ambiguity screening (candidate assignments only)")
    p=a.add_subparsers(dest="cmd",required=True)
    v=p.add_parser("serve");v.add_argument("--port",type=int,default=8765)
    r=p.add_parser("run");r.add_argument("--cif",required=True);r.add_argument("--input",nargs="+",required=True);r.add_argument("--output",required=True)
    r.add_argument("--calibration",type=float,required=True);r.add_argument("--voltage",type=float,required=True);r.add_argument("--precession",type=float,required=True);r.add_argument("--mode",choices=["geometry","kinematic","dynamic"],default="kinematic")
    r.add_argument("--limit",type=int,default=0);r.add_argument("--center",type=float,nargs=2);r.add_argument("--no-ac",action="store_true")
    r.add_argument("--seed-limit",type=int,default=1100);r.add_argument("--snr",type=float,default=5.);r.add_argument("--tolerance",type=float,default=2.)
    ns=a.parse_args()
    if ns.cmd=="serve":
        from .server import serve;serve(ns.port)
    else:
        cfg=dict(calibration=ns.calibration,voltage_kv=ns.voltage,precession_deg=ns.precession,mode=ns.mode,limit=ns.limit,exchange=not ns.no_ac,seed_limit=ns.seed_limit,snr=ns.snr,tolerance_px=ns.tolerance)
        if ns.center:cfg.update(center_x=ns.center[0],center_y=ns.center[1])
        print(json.dumps(run(ns.input,ns.cif,ns.output,cfg,lambda p:print(f"Frame {p['processed']}: {p['row']['status']}",flush=True)),indent=2))
if __name__=="__main__":main()
