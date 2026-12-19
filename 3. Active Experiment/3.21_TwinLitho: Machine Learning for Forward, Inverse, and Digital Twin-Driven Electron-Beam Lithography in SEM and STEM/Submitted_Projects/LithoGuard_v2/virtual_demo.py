"""Simulated dwell quantization only; no SEM/STEM hardware integration."""
from twinlitho import *
from lithoguard import optimize
import json,csv
from pathlib import Path
out=Path(__file__).parent/'results';out.mkdir(exist_ok=True)
t=TwinLitho(Process(dx=2,dy=-1))
target=geometry('bowtie',200)
d=optimize(target,t,True)
# Teaching-only normalized dose, illustrative tick and a 100-tick upper bound.
# The values are not calibrated physical instrument settings.
tick=.04; cap=t.process.cap
n=np.minimum(np.floor(cap/tick),np.rint(d/tick)).astype(int)
delivered=n*tick
commands=[]
for y in range(80):
    for x in (range(80) if y%2==0 else range(79,-1,-1)):
        if n[y,x]:commands.append(dict(index=len(commands),row=y,col=x,x_nm=(x-39.5)*.5,y_nm=(y-39.5)*.5,dwell_ticks=int(n[y,x]),virtual_only=True))
with (out/'virtual_scan.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(commands[0]));w.writeheader();w.writerows(commands)
record=dict(virtual_only=True,normalized_dose_per_tick=tick,command_count=len(commands),dose_rmse=float(np.sqrt(np.mean((d-delivered)**2))),planned_iou=metrics(t.forward(d)>=1,target,.5)['IoU'],delivered_iou=metrics(t.forward(delivered)>=1,target,.5)['IoU'])
(out/'virtual_summary.json').write_text(json.dumps(record,indent=2))
np.savez_compressed(out/'virtual_demo.npz',target=target,planned=d,delivered=delivered,pattern=t.forward(delivered)>=1)
print(record)
