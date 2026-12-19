"""Failure analysis under the public process shift: open-loop plan vs closed-loop (rule-based agent) result."""
import numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from agent_loop import Episode, RuleAgent, PUBLIC_SHIFT, UNet
from twin_torch import TwinLitho, metrics, geometry
from make_figures import error_map
torch.set_num_threads(2)
net = UNet(); net.load_state_dict(torch.load('weights/unet_nominal.pt')); net.eval()
cases = [('lines', 103), ('dots', 101), ('rings', 100)]
ev = TwinLitho(PUBLIC_SHIFT)
fig, ax = plt.subplots(len(cases), 7, figsize=(13, 2.15 * len(cases)), constrained_layout=True, squeeze=False)
for r, (fam, seed) in enumerate(cases):
    ep = Episode(fam, seed, PUBLIC_SHIFT, net, 6); RuleAgent().run(ep, lambda s: None)
    tgt = geometry(fam, seed); first, last = ep.log[0], ep.log[-1]
    cols = [(tgt, f'target ({fam} {seed})', 'gray'), (first['dose'], 'open-loop dose (nominal plan)', 'viridis'),
            (first['developed'], f"developed under shift\nIoU {first['out']['IoU']:.2f}", 'gray'), (error_map(first['developed'], tgt), 'blue missed / red unintended', 'coolwarm'),
            (last['dose'], f"closed-loop dose (exposure {len(ep.log)})", 'viridis'), (last['developed'], f"developed under shift\nIoU {last['out']['IoU']:.2f}", 'gray'),
            (error_map(last['developed'], tgt), 'error after closed loop', 'coolwarm')]
    for a, (im, t, cm) in zip(ax[r], cols):
        a.imshow(im, origin='lower', cmap=cm, vmin=-1 if cm == 'coolwarm' else None, vmax=1 if cm == 'coolwarm' else None); a.set_title(t, fontsize=7); a.axis('off')
fig.suptitle('Failure under process shift (drift +2,+1 px vs belief, gain 0.87, wider core): open loop vs measure-diagnose-replan loop', fontsize=9)
fig.savefig('results/fig_failure_process_shift.png', dpi=150); print('ok')
