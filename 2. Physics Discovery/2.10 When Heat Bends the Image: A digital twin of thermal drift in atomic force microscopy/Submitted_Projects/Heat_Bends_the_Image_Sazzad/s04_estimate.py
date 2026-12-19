import json
import numpy as np
from scipy.linalg import expm

# --- settings ---
SIM = "outputs/sim/"
TRAIN = "P1_nominal"          # calibration run (drift truth known, e.g. from repeated imaging)
TEST = "P2_heldout"           # never used to set anything
PERTURB = 0.20                # estimator's model: every parameter off by up to ~20 % (lognormal)
PERTURB_SEED = 5
OBS_EVERY_S = 512             # one drift observation per 256-line frame
OBS_NOISE_NM = 5.0
SENSOR_SIGMA_K = 0.2          # estimator's sensor error (noise + unknown offsets)
Q_T = 0.02                    # K per step, thermal process noise
Q_B = 0.3                     # nm per step, random-walk bias for unmodelled drift
LOWPASS_MIN = [5, 15, 40]     # sensor filters for the regression baseline
FRAME_S = 512

# --- estimator's (wrong) copy of the twin: same structure, perturbed parameters ---
m = json.load(open("model.json"))
rng = np.random.default_rng(PERTURB_SEED)
nodes = m["nodes"]
n = len(nodes)
cap = np.array(m["capacity_J_per_K"]) * np.exp(rng.normal(0, PERTURB, n))
G = np.zeros((n, n))
gamb = np.zeros(n)
for a, b, g in m["links_W_per_K"]:
    g = g * float(np.exp(rng.normal(0, PERTURB)))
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
Ad = expm(A * m["dt_s"])
Bd = np.linalg.solve(A, (Ad - np.eye(n)) @ bvec)
C = np.zeros((3, n))
for r, ax in enumerate(["x", "y", "z"]):
    for name, c in m["drift_nm_per_K"][ax].items():
        C[r, nodes.index(name)] = c * float(np.exp(rng.normal(0, PERTURB)))
Wn = np.zeros((4, n))
for i in range(4):
    for name, w in m["sensors"]["weights"][i].items():
        Wn[i, nodes.index(name)] = w
amb = m["ambient_C"]

# --- regression baseline: drift from filtered sensor readings, fitted on the calibration run ---
feats = {}
for run in [TRAIN, TEST]:
    d = np.load(SIM + run + ".npz")
    s = d["sensors"] - amb
    cols = [np.ones(len(s))] + [s[:, i] for i in range(4)]
    for tau in LOWPASS_MIN:
        a = 1.0 / (tau * 60)
        lp = np.zeros_like(s)
        for k in range(1, len(s)):
            lp[k] = lp[k - 1] + a * (s[k] - lp[k - 1])
        cols += [lp[:, i] for i in range(4)]
    feats[run] = np.stack(cols, 1)
dtr = np.load(SIM + TRAIN + ".npz")["drift"]
dtr = dtr + np.random.default_rng(3).normal(0, OBS_NOISE_NM, dtr.shape)   # labels are measured, not exact
X = feats[TRAIN]
wreg = np.linalg.solve(X.T @ X + 1e-3 * np.eye(X.shape[1]), X.T @ dtr)

# --- run the estimators on the held-out programme ---
d = np.load(SIM + TEST + ".npz")
truth = d["drift"]
power = d["power"]
sens = d["sensors"] - amb
nt = len(truth)
est = {"no correction": np.zeros_like(truth), "sensor regression": feats[TEST] @ wreg}
F = np.eye(n + 3)
F[:n, :n] = Ad
Bf = np.concatenate([Bd, np.zeros(3)])
Q = np.diag([Q_T**2] * n + [Q_B**2] * 3)
Hs = np.concatenate([Wn, np.zeros((4, 3))], 1)
Hd = np.concatenate([C, np.eye(3)], 1)
rng2 = np.random.default_rng(11)
obs = truth + rng2.normal(0, OBS_NOISE_NM, truth.shape)
for mode in ["uncalibrated twin + sensors (Kalman)"]:
    x = np.zeros(n + 3)
    P = np.diag([1.0] * n + [10.0**2] * 3)
    out = np.zeros_like(truth)
    states = np.zeros((nt, n + 3))
    covs = []
    for k in range(nt):
        x = F @ x + Bf * power[k]
        P = F @ P @ F.T + Q
        S = Hs @ P @ Hs.T + np.eye(4) * SENSOR_SIGMA_K**2
        K = P @ Hs.T @ np.linalg.inv(S)
        x = x + K @ (sens[k] - Hs @ x)
        P = (np.eye(n + 3) - K @ Hs) @ P
        out[k] = Hd @ x
        states[k] = x
    est[mode] = out

# --- regression plus one drift fix per frame: the fix resets the offset (catches clamp slip) ---
reg = est["sensor regression"]
fixed = reg.copy()
offset = np.zeros(3)
for k in range(nt):
    if k > 0 and k % OBS_EVERY_S == 0:
        offset = obs[k] - reg[k]
    fixed[k] = reg[k] + offset
est["sensor regression + 1 drift fix per frame"] = fixed

# --- accuracy of the drift estimate, whole run and in the last hold ---
sp = d["setpoint"]
top = sp.max()
hold = (sp >= top - 1e-9)
report = {"perturbation": PERTURB, "test": TEST, "train": TRAIN, "estimates": {}}
for name, e in est.items():
    err = e - truth
    report["estimates"][name] = dict(
        rmse_all_nm=[float(np.sqrt(np.mean(err[:, i]**2))) for i in range(3)],
        rmse_hold_nm=[float(np.sqrt(np.mean(err[hold, i]**2))) for i in range(3)])
    r = report["estimates"][name]
    print("%-40s RMSE all x %6.1f y %6.1f z %7.1f | hold x %6.1f y %6.1f z %7.1f nm" % (
        name, *r["rmse_all_nm"], *r["rmse_hold_nm"]))

# --- in-frame correction: shift the scan coordinates by the live estimate at each pixel time ---
# compares the drift that accumulates within each 512 s frame with what remains after correction
frames = range(FRAME_S, nt - FRAME_S, FRAME_S)
methods = ["no correction", "sensor regression", "sensor regression + 1 drift fix per frame"]
resid = {k: [] for k in methods + ["extrapolate last two fixes"]}
phase = []
for f0 in frames:
    true_rel = truth[f0:f0 + FRAME_S, :2] - truth[f0, :2]
    for k2 in methods:
        e_rel = est[k2][f0:f0 + FRAME_S, :2] - est[k2][f0, :2]
        resid[k2].append(np.abs(true_rel - e_rel).max(0))
    # extrapolation baseline: velocity from the two previous frame fixes (no thermal model)
    v = (obs[f0, :2] - obs[f0 - FRAME_S, :2]) / FRAME_S
    e_rel = np.arange(FRAME_S)[:, None] * v[None, :]
    resid["extrapolate last two fixes"].append(np.abs(true_rel - e_rel).max(0))
    phase.append("hold" if hold[f0] and hold[f0 + FRAME_S - 1] else "ramp/other")
phase = np.array(phase)
report["in_frame_max_xy_nm"] = {}
for ph in ["hold", "ramp/other"]:
    sel = phase == ph
    report["in_frame_max_xy_nm"][ph] = {"frames": int(sel.sum())}
    for k2 in resid:
        med = np.median(np.array(resid[k2])[sel], 0)
        report["in_frame_max_xy_nm"][ph][k2] = med.tolist()
        print("in-frame %-10s %-40s median max |x|,|y| %s nm" % (ph, k2, np.round(med, 1).tolist()))
np.savez_compressed("outputs/estimate_P2.npz", t=d["t"], truth=truth, **{k.replace(" ", "_"): v for k, v in est.items()})
json.dump(report, open("outputs/estimate.json", "w"), indent=1)
print("saved outputs/estimate.json")
