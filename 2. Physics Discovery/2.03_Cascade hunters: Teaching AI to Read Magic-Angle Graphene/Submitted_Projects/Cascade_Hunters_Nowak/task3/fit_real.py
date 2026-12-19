"""Blind CNN predictions on seven real STM panels; exploratory, not validated inference."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import cascade_hunters as ch
from cascade_hunters.io import gate_to_nu
from cascade_hunters.forward import Grid
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task2'))
from predict import load_model, predict, NAMES

grid = Grid.like('wong2020-low')
# Only conventional STM dI/dV maps with a published linear gate calibration.
# Other modalities (QTM, planar tunnelling, optical and compressibility) need
# a separate forward model and are not treated as interchangeable STM inputs.
panels = [
    ("wong2020", "fig1c_low_res"), ("wong2020", "fig1c_high_res"),
    ("wong2020", "fig3a"), ("wong2020", "fig3b"),
    ("oh2021", "fig1c"), ("oh2021", "fig1d"),
    ("choi2021natphys", "fig4a"),
]

def prepare_spectrum(data):
    bias = np.asarray(data["bias"], dtype=float)
    gate = np.asarray(data["gate"], dtype=float)
    image = np.asarray(data["didv"], dtype=float)
    cal = data["panel_meta"].get("gate_to_filling", {})
    if not {"V_g_nu_minus4", "V_g_nu_plus4"} <= cal.keys():
        raise ValueError("A measured gate-to-filling calibration is required")
    if image.shape != (len(bias), len(gate)) or np.any(np.diff(bias) <= 0) or np.any(np.diff(gate) <= 0):
        raise ValueError("Expected an increasing bias-by-gate STM map")
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError("Spectrum contains no finite values")
    image = np.where(finite, image, np.median(image[finite]))
    nu = gate_to_nu(gate, data["panel_meta"])
    nominal_gate = 9.5 * nu
    interpolator = RegularGridInterpolator((bias, nominal_gate), image, bounds_error=False, fill_value=np.nan)
    bb, gg = np.meshgrid(grid.bias, grid.gate, indexing="ij")
    sampled = interpolator(np.column_stack([bb.ravel(), gg.ravel()])).reshape(bb.shape)
    observed = np.isfinite(sampled) & (np.abs(gg / 9.5) <= 4)
    if not observed.any():
        raise ValueError("No overlap with the training grid")
    low, high = np.percentile(sampled[observed], [1, 99])
    result = np.zeros(sampled.shape, dtype=np.float32)
    result[observed] = np.clip((sampled[observed] - low) / max(high - low, 1e-12), 0, 1)
    return result, observed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path(__file__).resolve().parents[1]/'submission/artifacts/resnet18_checkpoint.pt')
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'submission/results/real_cnn')
    a = p.parse_args()
    torch.set_num_threads(4)
    model, checkpoint = load_model(a.checkpoint, 'cpu')
    images, masks = zip(*(prepare_spectrum(ch.load_experiment(*panel)) for panel in panels))
    continuous = predict(np.stack(images), model, checkpoint, 'cpu')
    valid = np.array([[r[k] for k in NAMES] for r in ch.theory_index()])
    projected = valid[(((continuous[:,None]-valid[None])/checkpoint['target_std'].numpy())**2).sum(2).argmin(1)]
    rows = []
    for i, (dataset, panel) in enumerate(panels):
        # Angle metadata is accessed only after all predictions are fixed.
        data = ch.load_experiment(dataset, panel)
        angle = data['panel_meta'].get('twist_angle_deg', data['meta'].get('twist_angle_deg'))
        row = dict(dataset=dataset, panel=panel, observed_fraction=float(masks[i].mean()), theta_measured=angle)
        for j, name in enumerate(NAMES):
            row[name+'_continuous'] = float(continuous[i,j])
            row[name+'_projected'] = float(projected[i,j])
        rows.append(row)
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output/'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    metrics = {kind+'_theta_mae': float(np.mean([abs(r['theta_'+kind]-float(r['theta_measured'])) for r in rows if r['theta_measured'] is not None])) for kind in ['continuous','projected']}
    metrics['caution'] = 'Seven panels, not seven independent devices; published gate calibrations; no validated sim-to-real inference.'
    (a.output/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(metrics)

if __name__ == '__main__':
    main()
