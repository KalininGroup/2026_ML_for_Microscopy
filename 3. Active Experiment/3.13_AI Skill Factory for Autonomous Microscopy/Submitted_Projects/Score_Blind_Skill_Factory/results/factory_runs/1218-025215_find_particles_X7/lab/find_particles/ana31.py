import json, numpy as np
d = json.load(open('results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/exp31_s175.json'))
rec = d['rec']
prev_c = np.zeros(2); prev_t = np.zeros(2)
for r in rec:
    c = np.array(r['mv']); t = np.array(r['truth_disp'])
    dc = c - prev_c; dt = t - prev_t
    L = np.linalg.norm(dc)
    u = dc / L; v = np.array([-u[1], u[0]])
    print('dcmd %7.0f %7.0f len %6.0f  dtrue %7.1f %7.1f  along %.3f  lateral %6.1f nm  %.2f deg' % (
        dc[0], dc[1], L, dt[0], dt[1], dt @ u / L, dt @ v, np.degrees(np.arctan2(dt @ v, dt @ u))))
    prev_c = c; prev_t = t
# absolute (from p0) as well
print('absolute from start:')
for r in rec:
    c = np.array(r['mv']); t = np.array(r['truth_disp'])
    L = np.linalg.norm(c)
    u = c / L; v = np.array([-u[1], u[0]])
    print('cmd %7.0f %7.0f along %.3f lateral %6.1f nm  %.2f deg' % (c[0], c[1], t @ u / L, t @ v, np.degrees(np.arctan2(t @ v, t @ u))))
