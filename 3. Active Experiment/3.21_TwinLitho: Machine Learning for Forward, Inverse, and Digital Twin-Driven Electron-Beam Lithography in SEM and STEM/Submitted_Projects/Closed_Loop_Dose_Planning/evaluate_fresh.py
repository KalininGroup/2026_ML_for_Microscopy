"""Fresh held-out evaluation (seeds and processes never used for any design decision).
Fresh layouts: lines/dots/rings seeds 300-303, bowties 300-307. Fresh processes: FRESH_A, FRESH_B (declared in twin_torch.py)."""
import csv, torch
from evaluate import *
from twin_torch import FRESH_A, FRESH_B
F = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(300, 304)]
FB = [('bowtie', s) for s in range(300, 308)]
SPL = {'Fresh layouts (nominal)': (F, NOMINAL), 'Fresh bowties (nominal)': (FB, NOMINAL),
       'Fresh shift A': (F, FRESH_A), 'Fresh shift B': (F, FRESH_B)}
if __name__ == '__main__':
    torch.set_num_threads(2)
    net = UNet(); net.load_state_dict(torch.load('weights/unet_nominal.pt')); net.eval()
    rows = run({'Hybrid-nominal': net}, splits=SPL, methods=['Uniform', 'Physics 35 (official)', 'Physics-TA 35', 'Hybrid-nominal', 'Hybrid-nominal + refine 5'])
    print_summary(rows)
    with open('results/benchmark_fresh.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
