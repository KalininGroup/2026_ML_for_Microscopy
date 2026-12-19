"""Digital-twin-driven lithography on the benchmark simulator (virtual only; no hardware commands).

dose map (normalised, threshold = 1)  ->  beam coordinates + dwell times + scan order
                                      ->  delivered dose (after quantisation / limits)
                                      ->  exposure + developed pattern under a (possibly shifted) process.

Conventions follow the repository's virtual-recipe v1 (docs/FORMAT.md): 10 pA, 0.01 us tick, 0.1 us settling,
300 uC/cm^2 reference threshold, centred nm coordinates, beam blanked while moving.
"""
import json
from dataclasses import dataclass, asdict
import numpy as np

N, PITCH, CAP = 80, 0.5, 4.0


@dataclass(frozen=True)
class Instrument:
    current_pA: float = 10.0
    tick_us: float = 0.01          # dwell-time quantum
    min_us: float = 0.01           # shortest dwell the blanker can deliver
    max_us: float = 100.0
    settle_us: float = 0.1         # settling time after each beam move
    order: str = 'serpentine'      # 'raster' | 'serpentine'
    threshold_uC_cm2: float = 300.0  # charge dose that corresponds to normalised dose 1


def unit_dwell_us(inst: Instrument, pitch=PITCH):
    """Dwell time that delivers normalised dose 1 to one pixel: D*A/I (A = pitch^2)."""
    return 0.01 * inst.threshold_uC_cm2 * pitch ** 2 / inst.current_pA


def make_recipe(dose, inst: Instrument = Instrument(), pitch=PITCH):
    dose = np.asarray(dose, float)
    assert dose.shape == (N, N) and np.isfinite(dose).all() and dose.min() >= 0 and dose.max() <= CAP + 1e-9
    if inst.order not in ('raster', 'serpentine') or inst.tick_us <= 0 or inst.current_pA <= 0:
        raise ValueError('invalid instrument')
    f = unit_dwell_us(inst, pitch)
    ideal = dose * f
    k_raw = np.floor(ideal / inst.tick_us + 0.5).astype(int)
    k_hi = min(int(np.floor(inst.max_us / inst.tick_us + 1e-10)), int(np.floor(CAP * f / inst.tick_us + 1e-10)))
    k_lo = max(1, int(np.ceil(inst.min_us / inst.tick_us - 1e-10)))
    clipped = int((k_raw > k_hi).sum())
    k = np.minimum(k_raw, k_hi)
    skipped = int(((k < k_lo) & (dose > 0)).sum())          # wanted dose, but below the shortest dwell
    k = np.where(k < k_lo, 0, k)
    delivered = k * inst.tick_us / f
    cmds, order_xy = [], []
    for y in range(N):
        xs = range(N - 1, -1, -1) if inst.order == 'serpentine' and y % 2 else range(N)
        for x in xs:
            if k[y, x] > 0:
                cmds.append(dict(index=len(cmds), x_nm=float((x - 39.5) * pitch), y_nm=float((y - 39.5) * pitch),
                                 row=y, col=x, dwell_us=float(k[y, x] * inst.tick_us), blank_during_move=True))
                order_xy.append((x, y))
    xy = np.array(order_xy, float) * pitch if order_xy else np.zeros((0, 2))
    travel = float(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) > 1 else 0.0
    dwell = float(sum(c['dwell_us'] for c in cmds))
    return dict(schema='TwinLitho.virtual-recipe.v1', virtual_only=True,
                coordinate_system='centered nm; positive y follows increasing matrix row', pitch_nm=pitch,
                instrument=asdict(inst), unit_dwell_us=f, commands=cmds, n_points=len(cmds),
                dwell_us=dwell, estimated_us=dwell + len(cmds) * inst.settle_us, beam_travel_nm=travel,
                delivered_dose=delivered, rmse=float(np.sqrt(np.mean((dose - delivered) ** 2))),
                skipped=skipped, clipped=clipped)


def execute(dose, twin, inst: Instrument = Instrument()):
    """Virtually expose: plan -> recipe -> delivered dose -> exposure -> developed pattern."""
    r = make_recipe(dose, inst)
    exposure = twin.forward(r['delivered_dose'])
    return r, exposure, exposure >= 1


def save_recipe(recipe, path_json, path_csv=None):
    out = {k: v for k, v in recipe.items() if k != 'delivered_dose'}
    out['delivered_dose'] = recipe['delivered_dose'].tolist()
    with open(path_json, 'w') as f:
        json.dump(out, f)
    if path_csv:
        with open(path_csv, 'w') as f:
            f.write('index,x_nm,y_nm,row,col,dwell_us,blank_during_move\n')
            for c in recipe['commands']:
                f.write(f"{c['index']},{c['x_nm']},{c['y_nm']},{c['row']},{c['col']},{c['dwell_us']},{c['blank_during_move']}\n")
