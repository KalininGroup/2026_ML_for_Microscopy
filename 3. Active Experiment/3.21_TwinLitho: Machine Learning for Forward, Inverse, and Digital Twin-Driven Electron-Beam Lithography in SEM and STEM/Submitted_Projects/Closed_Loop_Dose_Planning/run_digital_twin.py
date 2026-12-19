"""Step 4: digital-twin-driven lithography demo + instrument study. Writes results/digital_twin_*.csv|json and a figure."""
import csv, json, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from twin_torch import *
from digital_twin import *
from instrument_aware import instrument_refine
from make_figures import load, torch_planner, error_map
from evaluate import HELD, BOW, refine
torch.set_num_threads(2)
nom_np, nom_t = TwinLitho(NOMINAL), TorchTwin(NOMINAL)
plan5 = torch_planner(load('weights/unet_nominal.pt'), 5)
cases = HELD + BOW

# (1) planned vs delivered at the default instrument (10 pA) on all 20 nominal layouts
rows = []
for fam, seed in cases:
    tgt = geometry(fam, seed); d = plan5(tgt)
    r, e, dev = execute(d, nom_np)
    rows.append(dict(family=fam, seed=seed, rmse=r['rmse'], skipped=r['skipped'], clipped=r['clipped'], points=r['n_points'],
                     est_time_us=r['estimated_us'], travel_nm=r['beam_travel_nm'],
                     IoU_planned=metrics(nom_np.forward(d) >= 1, tgt, .5)['IoU'], IoU_delivered=metrics(dev, tgt, .5)['IoU']))
with open('results/digital_twin_default_10pA.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
m = lambda k: np.mean([r[k] for r in rows])
print(f"10 pA, serpentine: RMSE {m('rmse'):.4f}  skipped/layout {m('skipped'):.1f}  clipped {m('clipped'):.1f}  points {m('points'):.0f}  "
      f"time {m('est_time_us'):.0f} us  IoU planned {m('IoU_planned'):.3f} -> delivered {m('IoU_delivered'):.3f}")

# (2) beam-current study: naive rounding vs instrument-aware planning
study = []
for I in (1, 10, 50, 100):
    inst = Instrument(current_pA=I); acc = dict(naive=[], aware=[], rmse_n=[], rmse_a=[], skip_n=[], skip_a=[], t=[])
    for fam, seed in cases:
        tgt = geometry(fam, seed); t = to_t(tgt); d0 = plan5(tgt)
        r, _, dev = execute(d0, nom_np, inst)
        da = instrument_refine(to_t(d0), t, nom_t, inst, steps=30)[0, 0].numpy().astype(float)
        ra, _, deva = execute(da, nom_np, inst)
        acc['naive'].append(metrics(dev, tgt, .5)['IoU']); acc['aware'].append(metrics(deva, tgt, .5)['IoU'])
        acc['rmse_n'].append(r['rmse']); acc['rmse_a'].append(ra['rmse']); acc['skip_n'].append(r['skipped']); acc['skip_a'].append(ra['skipped']); acc['t'].append(r['estimated_us'])
    study.append(dict(current_pA=I, dose_step=inst.tick_us / unit_dwell_us(inst), write_time_us=np.mean(acc['t']),
                      IoU_naive=np.mean(acc['naive']), IoU_instrument_aware=np.mean(acc['aware']),
                      rmse_naive=np.mean(acc['rmse_n']), rmse_aware=np.mean(acc['rmse_a']),
                      skipped_naive=np.mean(acc['skip_n']), skipped_aware=np.mean(acc['skip_a'])))
    s = study[-1]; print(f"{I:4d} pA  dose step {s['dose_step']:.3f}  write {s['write_time_us']:.0f} us  IoU naive {s['IoU_naive']:.3f} -> aware {s['IoU_instrument_aware']:.3f}  skipped {s['skipped_naive']:.1f}->{s['skipped_aware']:.1f}")
with open('results/digital_twin_current_study.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(study[0])); w.writeheader(); w.writerows(study)

# (3) exported recipe + planned/delivered figure for one example (bowtie 205) at 50 pA, where quantisation is visible
fam, seed = 'bowtie', 205; tgt = geometry(fam, seed); inst = Instrument(current_pA=50); d = plan5(tgt)
r, e, dev = execute(d, nom_np, inst); save_recipe(r, 'results/virtual_recipe_bowtie205_50pA.json', 'results/virtual_recipe_bowtie205_50pA.csv')
da = instrument_refine(to_t(d), to_t(tgt), nom_t, inst, 30)[0, 0].numpy().astype(float); ra, _, deva = execute(da, nom_np, inst)
planned_dev = nom_np.forward(d) >= 1
fig, ax = plt.subplots(2, 5, figsize=(11, 4.6), constrained_layout=True)
for a, im, t, cm in zip(ax[0], [d, r['delivered_dose'], r['delivered_dose'] - d, dev, error_map(dev, tgt)],
        ['planned dose', 'delivered dose (50 pA)', 'delivered - planned', f"executed pattern IoU {metrics(dev,tgt,.5)['IoU']:.2f}", 'error'],
        ['viridis', 'viridis', 'coolwarm', 'gray', 'coolwarm']):
    a.imshow(im, origin='lower', cmap=cm, vmin=-1 if cm == 'coolwarm' else None, vmax=1 if cm == 'coolwarm' else None); a.set_title(t, fontsize=8); a.axis('off')
for a, im, t, cm in zip(ax[1], [da, ra['delivered_dose'], ra['delivered_dose'] - da, deva, error_map(deva, tgt)],
        ['instrument-aware plan', 'delivered dose', 'delivered - planned', f"executed pattern IoU {metrics(deva,tgt,.5)['IoU']:.2f}", 'error'],
        ['viridis', 'viridis', 'coolwarm', 'gray', 'coolwarm']):
    a.imshow(im, origin='lower', cmap=cm, vmin=-1 if cm == 'coolwarm' else None, vmax=1 if cm == 'coolwarm' else None); a.set_title(t, fontsize=8); a.axis('off')
fig.suptitle('Digital twin: bowtie 205 at 50 pA. Top: naive rounding of the plan. Bottom: plan made through the dwell quantisation', fontsize=9)
fig.savefig('results/fig_digital_twin.png', dpi=150); plt.close(fig)
print('recipe points', r['n_points'], 'est time us', round(r['estimated_us']), '| 50 pA naive IoU', round(metrics(dev,tgt,.5)['IoU'],3), 'aware', round(metrics(deva,tgt,.5)['IoU'],3))
