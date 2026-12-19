"""Train the physics-loss U-Net on the nominal process. CPU, ~30 min on 4 cores."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
from tli.bench import twins
from tli.cnn import train, save

torch.set_num_threads(4)
nominal, _ = twins()
t0 = time.time()
log = open(ROOT / 'results/cnn_training.log', 'w')
def p(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()
net = train(nominal, n_layouts=2000, epochs=25, batch=32, lr=2e-3, seed=0, log=p)
save(net, ROOT / 'models/unet_nominal.pt')
p(f'training time {time.time() - t0:.0f} s')
