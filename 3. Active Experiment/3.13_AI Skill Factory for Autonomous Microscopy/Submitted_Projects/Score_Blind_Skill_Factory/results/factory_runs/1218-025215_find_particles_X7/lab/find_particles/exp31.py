"""Stage landing / image orientation vs truth: many moves from p0 at the working magnification, each registered against
the link frame; truth centre of every image from twin.mtruth (development only)."""
import sys, importlib.util, json, time, math
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_t2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175
magn = float(sys.argv[2]) if len(sys.argv) > 2 else 11000
T = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0

with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    i0 = float(o.intensity)
    p0 = mod._stage_xy_nm(m)
    i1, lit, _ = mod._spread_beam(m, i0)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(v.nominal - magn))
    i_w, lit_w, cnt = mod._spread_beam(m, i1)
    print("spread", i1, i_w, lit_w)
    mod._move_stage_nm(m, p0)
    link, px = mod._acq(m, 1024, T)
    last0 = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
    c0 = np.array(last0["centre_nm"])
    rl = mod._reg_image(link)
    fov = px * 1024
    print("px", px, "fov", fov, "p0", p0, "c0", c0)
    s = 0.25 * fov
    moves = [(s, 0), (0, s), (-s, 0), (0, -s), (1.8 * s, 0), (0, 1.8 * s), (-1.8 * s, 0), (0, -1.8 * s),
             (1.5 * s, 1.5 * s), (-1.5 * s, 1.5 * s), (-1.5 * s, -1.5 * s), (1.5 * s, -1.5 * s), (s, 0), (0, s)]
    rec = []
    for mv in moves:
        cmd = p0 + np.array(mv)
        mod._move_stage_nm(m, cmd)
        rb = mod._stage_xy_nm(m)
        im, _ = mod._acq(m, 1024, T)
        last = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
        c = np.array(last["centre_nm"])
        sh, pk, z = mod._xcorr(rl, mod._reg_image(im), max_shift=520)
        rec.append({"mv": list(mv), "readback": list(rb - p0), "truth_disp": list(c - c0), "shift_px": list(sh), "z": z})
        print(mv, "rb", (rb - p0).round(1), "truth", (c - c0).round(1), "shift", sh.round(2), "z %.0f" % z)
    json.dump({"rec": rec, "px": px, "p0": list(p0), "offset": truth["offset_nm"], "centre": truth["centre_nm"], "c0": list(c0)},
              open(LAB + "exp31_s%d.json" % seed, "w"), default=float)
    o.intensity = i0
