"""Main results figures: IoU by split and nominal-process example panels."""
import torch
from make_figures import *
torch.set_num_threads(2)
rows = read_rows('results/benchmark_ours.csv')
bar_chart(rows, 'results/fig_iou_by_split.png',
          ['Uniform', 'Physics 35 (official)', 'Physics-TA 35', 'Hybrid-nominal', 'Hybrid-nominal + refine 5'],
          labels={'Physics 35 (official)': 'Physics 35 (official baseline)', 'Physics-TA 35': 'Physics-TA 35 (threshold-aware)',
                  'Hybrid-nominal': 'U-Net (ours)', 'Hybrid-nominal + refine 5': 'U-Net + 5 refine steps (ours)'})
nom = load('weights/unet_nominal.pt')
planners = {'Physics 35 (official)': lambda t: NOM_NP.inverse(t)[0], 'U-Net + refine 5': torch_planner(nom, 5)}
example_panels('results/fig_examples_nominal.png', [('rings', 100), ('dots', 101), ('bowtie', 205)], planners, NOMINAL,
               'Nominal process: official physics baseline vs hybrid (weakest held-out layouts and a bowtie)')
print('main figures ok')
