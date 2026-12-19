"""Cross-check through the official command line: scar.py-style manifest + evaluate.py --manifest, test scenes only."""
from model import *; import json, csv, subprocess
O=ROOT/"results/official_cli"; M=json.load(open(ROOT/"models/final.json")); cal=json.load(open(ROOT/"results/calibration.json")); rows=[]; D=O/"scarred"; (D/"masks").mkdir(parents=True,exist_ok=True); (D/"gt").mkdir(exist_ok=True)
for d in ("unet","unet_std","biharmonic"): (O/d).mkdir(exist_ok=True)
nets=[load(n) for n in M["SICM"]]
for i,k in enumerate(eval_subset("test",6).key):
    g=images()[k]; stem=k.split("|")[1].split(".gwy")[0]; np.save(D/f"gt/{stem}.npy",g)
    for p,f in [("random_rows",.5),("regular_rows",.75),("pixel_runs",.5),("lakes",None)]:
        s=zlib.crc32(f"cli{k}{p}".encode()); dm,m=scar.scar_array(g,pattern_specs(p,f),seed=s); o=f"{stem}__{p}"
        scar.write_image(D/f"{o}.npy",dm); scar.write_image(D/f"masks/{o}_mask.png",m.astype(np.uint8)*255); rows.append(dict(source=str(D.relative_to(ROOT)/f"gt/{stem}.npy"),output=f"{o}.npy",mask=f"masks/{o}_mask.png",seed=s,coverage=round(float(m.mean()),5),label=p))
        r,a,e=predict(nets,dm.astype(float),m,0); np.save(O/f"unet/{o}.npy",r); np.save(O/f"unet_std/{o}.npy",apply_cal(np.sqrt(a**2+e**2),g[~m],m,cal["SICM"])); np.save(O/f"biharmonic/{o}.npy",run_fill(biharmonic,g.astype(float),m))
with open(D/"manifest.csv","w",newline="") as fh: w=csv.DictWriter(fh,rows[0]); w.writeheader(); w.writerows(rows)
for n,u in (("biharmonic",[]),("unet",["--uncertainty",str((O/"unet_std").relative_to(ROOT))])):
    c=[".venv/bin/python","starter_kit/evaluate.py","--manifest","results/official_cli/scarred/manifest.csv","--recon",f"results/official_cli/{n}",*u]; print("\n$"," ".join(c),flush=True); subprocess.run(c,cwd=ROOT,check=True)
