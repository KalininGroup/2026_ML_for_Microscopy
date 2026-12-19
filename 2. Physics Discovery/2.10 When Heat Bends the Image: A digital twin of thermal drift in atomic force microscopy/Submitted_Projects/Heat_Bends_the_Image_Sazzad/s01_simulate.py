import glob
import json
import os
import sys
import numpy as np
from scipy.linalg import expm

# --- settings: model file, programmes and output folder (override on the command line) ---
MODEL = sys.argv[1] if len(sys.argv) > 1 else "model.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs/sim"
PROGRAMMES = sys.argv[3].split(",") if len(sys.argv) > 3 else sorted(glob.glob("programmes/*.json"))
NOISE_SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 7
os.makedirs(OUT, exist_ok=True)

# --- thermal network: dT/dt = A (T - Tamb) + b P, discretised exactly ---
m = json.load(open(MODEL))
nodes = m["nodes"]
n = len(nodes)
dt = m["dt_s"]
amb = m["ambient_C"]
cap = np.array(m["capacity_J_per_K"])
G = np.zeros((n, n))
gamb = np.zeros(n)
for a, b, g in m["links_W_per_K"]:
    i = nodes.index(a)
    if b == "ambient":
        gamb[i] += g
    else:
        j = nodes.index(b)
        G[i, j] += g
        G[j, i] += g
A = (G - np.diag(G.sum(1) + gamb)) / cap[:, None]
bvec = np.zeros(n)
bvec[nodes.index("heater")] = 1.0 / cap[nodes.index("heater")]
Ad = expm(A * dt)
Bd = np.linalg.solve(A, (Ad - np.eye(n)) @ bvec)

# --- linear drift coefficients (nm per K of each node) ---
coef = {}
for ax in ["x", "y", "z"]:
    coef[ax] = np.zeros(n)
    for name, c in m["drift_nm_per_K"][ax].items():
        coef[ax][nodes.index(name)] = c
sens = m["sensors"]
W = np.zeros((4, n))
for i in range(4):
    for name, w in sens["weights"][i].items():
        W[i, nodes.index(name)] = w
slip_node = nodes.index(m["slip_x"]["node"])
creep_node = nodes.index(m["creep_z"]["node"])
cant = nodes.index("cantilever")
scan_node = nodes.index("scanner")
ctrl = m["control_sensor"]
alpha = dt / (sens["lag_s"] + dt)

for path in PROGRAMMES:
    prog = json.load(open(path))
    # --- setpoint, one value per time step ---
    sp = [amb]
    for seg in prog["segments"]:
        cur = sp[-1]
        if "hold_minutes" in seg:
            steps = int(round(seg["hold_minutes"] * 60 / dt))
            sp += [cur] * steps
        else:
            if "minutes" in seg:
                steps = int(round(seg["minutes"] * 60 / dt))
            else:
                steps = int(round(abs(seg["to_C"] - cur) / seg["rate_K_per_min"] * 60 / dt))
            sp += list(np.linspace(cur, seg["to_C"], max(steps, 1) + 1)[1:])
    sp = np.array(sp)
    nt = len(sp)
    rng = np.random.default_rng(NOISE_SEED)
    # --- time loop: PI heater control on sensor S1, thermal step, drift ---
    T = np.zeros(n)                 # temperature rise above ambient
    lagged = np.zeros(4)
    integ = 0.0
    q = 0.0                          # play (slip) state of the clamp, nm
    creep = 0.0
    temps = np.zeros((nt, n))
    sensors = np.zeros((nt, 4))
    power = np.zeros(nt)
    drift = np.zeros((nt, 3))
    parts = np.zeros((nt, 4))        # x slip, z creep, z cantilever bend, scanner scale
    for k in range(nt):
        lagged = lagged + alpha * (W @ T - lagged)
        reading = amb + lagged + np.array(sens["offset_K"]) + rng.normal(0, sens["noise_K"], 4)
        reading = np.round(reading / sens["resolution_K"]) * sens["resolution_K"]
        err = sp[k] - reading[ctrl]
        p = m["pi_kp_W_per_K"] * err + integ
        if 0.0 < p < m["heater_max_W"]:
            integ += m["pi_ki_W_per_K_s"] * err * dt
        p = float(np.clip(p, 0.0, m["heater_max_W"]))
        T = Ad @ T + Bd * p
        force = m["slip_x"]["gain_nm_per_K"] * T[slip_node]
        q = float(np.clip(q, force - m["slip_x"]["play_nm"], force + m["slip_x"]["play_nm"]))
        creep += dt / m["creep_z"]["tau_s"] * (m["creep_z"]["gain_nm_per_K"] * T[creep_node] - creep)
        bend = m["cantilever_bend_nm_per_K"] * T[cant]
        temps[k] = T + amb
        sensors[k] = reading
        power[k] = p
        drift[k, 0] = coef["x"] @ T + q
        drift[k, 1] = coef["y"] @ T
        drift[k, 2] = coef["z"] @ T + creep + bend
        parts[k] = [q, creep, bend, 1.0 + m["scanner_scale_per_K"] * T[scan_node]]
    name = os.path.splitext(os.path.basename(path))[0]
    np.savez_compressed(os.path.join(OUT, name + ".npz"), t=np.arange(nt) * dt, setpoint=sp,
                        temps=temps, sensors=sensors, power=power, drift=drift, parts=parts,
                        nodes=np.array(nodes), sensor_names=np.array(sens["names"]))
    hold = np.argmax(sp >= sp.max() - 1e-9)
    print("%-14s %5.0f min | max x %5.0f y %5.0f z %6.0f nm | peak heater %.1f W" % (
        name, nt * dt / 60, np.abs(drift[:, 0]).max(), np.abs(drift[:, 1]).max(),
        np.abs(drift[:, 2]).max(), power.max()))
print("saved", OUT)
