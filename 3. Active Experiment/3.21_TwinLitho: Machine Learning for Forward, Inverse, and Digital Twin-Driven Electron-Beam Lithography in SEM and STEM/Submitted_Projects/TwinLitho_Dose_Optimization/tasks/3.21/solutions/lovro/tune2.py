import numpy as np, json
from dataclasses import replace
from solver import plan, PRESETS, TwinLitho, geometry, metrics
process = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1); twin = TwinLitho(process)
val = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(300, 304)]
for margin in [0.0, 0.02, 0.035, 0.05]:
    for cs in [(4, 8, 16, 32), (4, 8, 16, 32, 64)]:
        iou = np.mean([metrics(twin.forward(plan(geometry(f, s, 80, .5), process, margin=margin, c_schedule=cs)) >= 1, geometry(f, s, 80, .5), .5)["IoU"] for f, s in val])
        print(margin, cs, round(iou, 4), flush=True)
