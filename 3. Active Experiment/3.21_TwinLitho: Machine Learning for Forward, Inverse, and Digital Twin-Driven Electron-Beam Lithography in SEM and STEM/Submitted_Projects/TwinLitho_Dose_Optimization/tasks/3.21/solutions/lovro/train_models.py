import torch, sys
from dataclasses import replace
from mlmodel import train, PRESETS
torch.set_num_threads(4)
p = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1)
kind = sys.argv[1]
net = train(p, steps=2000, batch=16, randomize=(kind == "robust"), generic=True, seed=1 if kind == "robust" else 0)
torch.save(net.state_dict(), f"unet_{kind}.pt"); print("saved")
