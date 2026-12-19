"""Agreement test: page JavaScript physics (run in node) vs the Python twin on the same embedded surface, noise 0 (PLAN2). Writes out/page_agreement.json."""
import sys, os, json, subprocess, time, tempfile, shutil
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, ".."))
import numpy as np
import afm_twin.core as core
from build_html import page_sample
afm = core._afm
html = os.path.join(H, "afm_twin.html"); s = page_sample(); TMP = tempfile.mkdtemp(prefix="afm_page_"); s.h.astype("<f4").tofile(os.path.join(TMP, "page_surface.f32"))
if shutil.which("node") is None: print("node not found: page agreement test skipped"); sys.exit(0)
base = dict(L=s.L, nx=64, ny=64, v=3000.0, k=0.3, E=1.0, R=10.0, F0=2.0, Fad=0.0, Ki=3000.0, kpRatio=30e-6, fz=3000.0, zeta=0.5, taud=50e-6, tauc=8e-6, noiseD=0.0, noiseZ=0.0, vx=0.0, vy=0.0, vz=0.0, seed=3)
var = [{}, dict(v=500.0), dict(v=8000.0, Ki=800.0), dict(R=60.0), dict(E=0.05, F0=0.5), dict(Fad=2.0, E=2.0), dict(vz=0.2, vx=0.5, k=1.0)]
cases = [dict(base, **v) for v in var]
spec = dict(n=s.h.shape[0], ds=s.ds, pad=s.pad, L=s.L, cases=cases); json.dump(spec, open(os.path.join(TMP, "agree_spec.json"), "w"))
t0 = time.time(); subprocess.run(["node", os.path.join(H, "agree_node.js"), html, os.path.join(TMP, "agree_spec.json"), os.path.join(TMP, "page_surface.f32"), os.path.join(TMP, "agree_out.json")], check=True)
js = json.load(open(os.path.join(TMP, "agree_out.json"))); rows = []
for p, j in zip(cases, js):
    r = afm.scan(s.h, s.ds, s.pad, L=p["L"], nx=p["nx"], ny=p["ny"], v=p["v"], k=p["k"], E=p["E"], R=p["R"], F0=p["F0"], Ki=p["Ki"], kp_ratio=p["kpRatio"], fz=p["fz"], zeta=p["zeta"], tau_d=p["taud"],
                 tau_c=p["tauc"], noise_d=0.0, noise_z=0.0, Fad=p["Fad"], drift=(p["vx"], p["vy"], p["vz"]), seed=3, dt=j["dt"])
    zt = np.array(j["zTr"]).reshape(p["ny"], p["nx"]); zr = np.array(j["zRt"]).reshape(p["ny"], p["nx"]); e = np.array(j["eTr"]).reshape(p["ny"], p["nx"])
    rms = lambda a: np.sqrt(np.mean((a-a.mean())**2)); img = np.concatenate([r["z_tr"].ravel(), r["z_rt"].ravel()])
    d = np.concatenate([(zt-r["z_tr"]).ravel(), (zr-r["z_rt"]).ravel()])
    rows.append(dict(case={k: p[k] for k in ("v", "Ki", "R", "E", "F0", "Fad", "k", "vx", "vz")}, image_rms_nm=float(rms(img)), max_abs_diff_nm=float(np.max(np.abs(d))), rms_diff_over_image_rms=float(np.sqrt(np.mean(d**2))/rms(img)),
                     peak_force_py=float(r["fmax"]), peak_force_js=float(j["fmax"]), peak_force_rel_diff=float(abs(j["fmax"]-r["fmax"])/r["fmax"]), js_ms=j["ms"]))
out = dict(rows=rows, worst_rms_ratio=max(x["rms_diff_over_image_rms"] for x in rows), worst_force_rel=max(x["peak_force_rel_diff"] for x in rows))
out["pass"] = bool(out["worst_rms_ratio"] <= 0.01 and out["worst_force_rel"] <= 0.01); out["wall_s"] = time.time()-t0
os.makedirs(os.path.join(H, "..", "results"), exist_ok=True); json.dump(out, open(os.path.join(H, "..", "results", "page_agreement.json"), "w"), indent=1); print(json.dumps(out, indent=1))
