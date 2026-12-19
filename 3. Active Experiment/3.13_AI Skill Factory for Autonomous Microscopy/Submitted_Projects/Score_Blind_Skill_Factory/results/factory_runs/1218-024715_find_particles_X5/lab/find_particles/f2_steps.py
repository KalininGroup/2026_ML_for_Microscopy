import json, sys, math
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
for seed in (89, 370):
    J = json.load(open(LAB + "f2_%d.json" % seed))
    cmd_prev = np.array([0.0, 0.0])
    # start true centre: the very first move was done from the start; true centre of start = start frame (taken at end)
    c_prev = np.array(J["start"]["true_centre"])
    print("seed", seed)
    for i, t in enumerate(J["tiles"]):
        cmd = np.array(t["cmd"], float)
        c = np.array(t["true_centre"])
        step_c = cmd - cmd_prev
        step_t = c - c_prev
        err = step_t - step_c
        ang_c = math.degrees(math.atan2(step_c[1], step_c[0]))
        ang_t = math.degrees(math.atan2(step_t[1], step_t[0]))
        print(" step %d cmd step %s true step %s  |c|=%.0f |t|=%.0f ratio %.3f  angle diff %.1f deg  err %s" % (
            i, step_c, np.round(step_t, 1), np.hypot(*step_c), np.hypot(*step_t), np.hypot(*step_t) / np.hypot(*step_c),
            (ang_t - ang_c + 180) % 360 - 180, np.round(err, 1)))
        cmd_prev, c_prev = cmd, c
