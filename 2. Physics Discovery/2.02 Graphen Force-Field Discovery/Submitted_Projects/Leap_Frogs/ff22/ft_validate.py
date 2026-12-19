"""Fine-tuned MACE vs DFT vs MACE-MP-0: straight-kick displacement thresholds (eV) side by side.
Reads md_thr_ft_*.json (md_threshold.py CALC=mace_ft), dft_out/md_thr_dft_*_ot.json or md_thr_dft_*_ot.json (dft_threshold.py),
md_thr_pristine_p.json and curta_out/md_thr_si_nb_[pm].json (MACE-MP-0). The +z si_nb case is held out of training."""
import json, os

def thr(*paths):
    for p in paths:
        if os.path.exists(p):
            lo, hi = json.load(open(p))["threshold"]; return f"{lo:g}-{hi:g}" if hi is not None else f">{lo:g}"
    return "-"

print(f"{'case':28s} {'MACE-MP-0':>12s} {'fine-tuned':>12s} {'DFT (PBE)':>12s}")
for case, mp, note in [("pristine_p", "md_thr_pristine_p.json", ""), ("si_nb_p", "curta_out/md_thr_si_nb_p.json", " (held out)"),
                       ("si_nb_m", "curta_out/md_thr_si_nb_m.json", "")]:
    print(f"{case + note:28s} {thr(mp):>12s} {thr(f'md_thr_ft_{case}.json', f'curta_out/md_thr_ft_{case}.json'):>12s} "
          f"{thr(f'dft_out/md_thr_dft_{case}_ot.json', f'md_thr_dft_{case}_ot.json'):>12s}")
print("Experiment, pristine: 21.1 eV (Meyer et al. 2012)")
