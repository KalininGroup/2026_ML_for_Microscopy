import numpy as np, itertools, json
from dataclasses import replace
from solver import plan, PRESETS, TwinLitho, geometry, metrics
process = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1); twin = TwinLitho(process)
val = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(300, 304)]
res = {}
for margin, pen in itertools.product([0.05, 0.1, 0.15, 0.25], [0.0, 1e-3, 1e-2]):
    iou = np.mean([metrics(twin.forward(plan(geometry(f, s, 80, .5), process, margin=margin, penalty=pen)) >= 1, geometry(f, s, 80, .5), .5)["IoU"] for f, s in val])
    res[f"{margin}_{pen}"] = iou; print(margin, pen, round(iou, 4), flush=True)
json.dump(res, open("tune_val.json", "w"), indent=1)
