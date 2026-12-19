"""Build notebooks/01_afm_twin_cause_and_effect.ipynb by running every cell in this process and storing the real outputs (text and figures).
SIMULATION ONLY. usage: python3 scripts/make_notebook.py   (about 40 s)"""
import sys, os, io, json, base64, contextlib, traceback
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "page"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell, new_output
CELLS = []
def md(t): CELLS.append(("md", t))
def code(t): CELLS.append(("code", t.strip("\n")))
md("""# AFM twin: five cause-and-effect examples (simulation only)

**Everything here is simulated. Nothing was tested on a real instrument, and the twin does not diagnose scans: two diagnosis tests failed (see `../diagnosis/README.md`).**
Each example changes one setting, states what the formula predicts first, then shows what the twin did.
Units: nm, nN, N/m, GPa. The sample is the one embedded in `page/afm_twin.html`: nanoparticles and a 5 nm terrace, 500 nm x 500 nm.""")
code("""
import numpy as np, matplotlib.pyplot as plt
from afm_twin import Sample, Tip, Material, Cantilever, Contact, Tapping, Instrument, Drift, scan, contact_stability_limit
import afm_twin; from build_html import page_sample
print("backend of the contact kernel:", afm_twin.backend)
smp = page_sample(); quiet = Instrument(noise=0.0, z_noise=0.0)
def show(ax, img, title, cmap="viridis", unit="nm"):
    h = ax.imshow(img, extent=[0, smp.L, smp.L, 0], cmap=cmap, aspect="equal"); ax.set_title(title, fontsize=9); plt.colorbar(h, ax=ax, fraction=0.046, label=unit)
""")
md("""## 1. Feedback gain (contact mode)
Prediction: the feedback loop rings above a stability limit that a Nyquist calculation gives (`contact_stability_limit`); well below it the tip lags at steps and the image blurs; just under it the image is sharpest. Peak force should jump when the loop rings.""")
code("""
tip, mat = Tip(10.0), Material(1.0); lim, f180 = contact_stability_limit(tip, mat, Contact(2.0, 1, 1))
print("calculated stability limit: %.0f 1/s, ringing frequency %.0f Hz" % (lim, f180))
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
for a, frac in zip(ax, (0.02, 0.25, 1.3)):
    r = scan(smp, tip, mat, Contact(2.0, 2000.0, frac*lim, nx=64, ny=64), quiet)
    show(a, r.height_trace, "gain = %.0f %% of limit\\nheight error %.2f nm, peak force %.1f nN" % (100*frac, r.height_error_rms(), r.peak_force))
    print("gain %3.0f %% of limit: height error %.2f nm, peak force %.2f nN (setpoint 2.0)" % (100*frac, r.height_error_rms(), r.peak_force))
plt.tight_layout()
""")
md("""## 2. Scan speed (contact mode): lag error = slope x speed / gain
Prediction: on a ramp of slope s the deflection error in steady tracking is exactly s v / Ki, for any sample stiffness. Doubling the speed doubles the error; the trace and retrace errors have opposite signs.""")
code("""
s_ramp = 0.05; ramp = Sample.ramp(s_ramp, L=500.0); rows = []
for v in (1000.0, 2000.0, 4000.0):
    r = scan(ramp, Tip(20.0), Material(0.2), Contact(2.0, v, 800.0, nx=64, ny=3), quiet); sl = slice(20, 44)
    e_tr, e_rt = r.error_trace[:, sl].mean(), r.error_retrace[:, sl].mean(); rows.append((v, s_ramp*v/800.0, e_tr, -e_rt))
print("speed nm/s | predicted s v / Ki (nm) | trace error | -retrace error")
for v, p, a, b in rows: print("%9.0f | %.4f | %.4f | %.4f" % (v, p, a, b))
fig, ax = plt.subplots(figsize=(4.2, 3)); ax.loglog([p for _, p, _, _ in rows], [a for _, _, a, _ in rows], "o", label="simulated"); ax.plot([0.04, 0.4], [0.04, 0.4], "k--", label="prediction"); ax.set_xlabel("predicted error (nm)"); ax.set_ylabel("simulated (nm)"); ax.legend(); plt.tight_layout()
""")
md("""## 3. Tip radius (contact mode): blunt tips widen bumps
Prediction: the image is the tip envelope of the surface (geometric dilation, Villarrubia 1997). A bump keeps its height but gets wider; the 10-90 % edge of an 8 nm step has width sqrt(2R*0.9H - (0.9H)^2) - sqrt(2R*0.1H - (0.1H)^2): 5.7 nm for R = 10 nm, 24.6 nm for R = 100 nm.""")
code("""
st = Sample.step(8.0, L=400.0, ds=1.0); fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); x = (np.arange(200)+0.5)*2.0
def width(z):
    z = (z-z[:50].mean())/(z[-50:].mean()-z[:50].mean()); i10 = np.where(z >= 0.1)[0][0]; i90 = np.where(z >= 0.9)[0][0]
    f = lambda lev, i: x[i-1]+(lev-z[i-1])/(z[i]-z[i-1])*(x[i]-x[i-1]); return f(0.9, i90)-f(0.1, i10)
for R in (10.0, 100.0):
    r = scan(st, Tip(R), Material(1.0), Contact(2.0, 500.0, 3000.0, nx=200, ny=2), quiet); z = 0.5*(r.height_trace[0]+r.height_retrace[0]); ax[0].plot(x, z-z[:50].mean(), label="R = %g nm" % R)
    pred = np.sqrt(2*R*0.9*8-(0.9*8)**2)-np.sqrt(2*R*0.1*8-(0.1*8)**2); print("R = %5.0f nm: simulated 10-90 %% width %.1f nm, predicted %.1f nm" % (R, width(z), pred))
ax[0].set_xlabel("x (nm)"); ax[0].set_ylabel("height (nm)"); ax[0].legend(); ax[0].set_title("8 nm step")
r1 = scan(smp, Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 3000.0, nx=64, ny=64), quiet); r2 = scan(smp, Tip(100.0), Material(1.0), Contact(2.0, 2000.0, 3000.0, nx=64, ny=64), quiet)
ax[1].plot((np.arange(64)+0.5)*smp.L/64, r1.height_trace[32]-r1.height_trace[32].mean(), label="R = 10 nm"); ax[1].plot((np.arange(64)+0.5)*smp.L/64, r2.height_trace[32]-r2.height_trace[32].mean(), label="R = 100 nm"); ax[1].plot((np.arange(64)+0.5)*smp.L/64, r1.truth[32]-r1.truth[32].mean(), "k--", label="true surface"); ax[1].legend(); ax[1].set_title("one line through the particle image"); ax[1].set_xlabel("x (nm)"); plt.tight_layout()
""")
md("""## 4. Drift (contact mode): a height ramp from slow creep
Prediction: a z drift of v_z makes a flat surface rise by v_z times the time between lines, in nm. The feedback keeps the force at the setpoint, so the drift appears only in the height channel.""")
code("""
fl = Sample.flat(500.0); r = scan(fl, Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 1500.0, nx=64, ny=8), quiet, Drift(vz=0.3))
t = np.arange(8)*(64/8)*2*500.0/2000.0; z = r.height_trace.mean(1); z = z-z[0]
print("line | predicted rise (nm) | simulated"); [print("%4d | %6.2f | %6.2f" % (j, 0.3*t[j], z[j])) for j in range(8)]
print("force stays at the setpoint: max |peak force - 2 nN| = %.2g nN" % np.abs(r.force_peak_trace-2.0).max())
r2 = scan(smp, Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 3000.0, nx=64, ny=64), quiet, Drift(vz=0.15, vx=0.3))
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.6)); show(ax[0], r1.height_trace, "no drift"); show(ax[1], r2.height_trace, "drift: 0.15 nm/s in z, 0.3 nm/s in x"); plt.tight_layout()
""")
md("""## 5. Tapping mode: setpoint changes force and phase
Prediction (energy balance: Cleveland et al., Appl. Phys. Lett. 72, 2613 (1998), which I know only as cited by Sahin, arXiv:0712.2833; the same balance follows from the power balance of a driven damped oscillator): with no energy loss the phase follows sin(phase) = A / A0, whatever the sample stiffness; lowering the setpoint raises the peak force; a stiffer sample raises it too.""")
code("""
from afm_twin import tapping as tp
c = tp.Cantilever(); tipT = tp.Tip(10.0); rows = []
def op(ratio, E):
    st = None; zc = 40.0
    while zc > 2:
        r, st_new = tp.steady(c, tipT, tp.Material(E), zc, state=st, measure_periods=20)
        if r["A"]/c.A0 < ratio: return r
        st = st_new; zc -= 0.25
for ratio in (0.9, 0.8, 0.65, 0.5):
    for E in (0.3, 3.0):
        r = op(ratio, E); rows.append((ratio, E, r["A"]/c.A0, np.degrees(r["phase"]), np.degrees(np.arcsin(r["A"]/c.A0)), r["F_peak"]))
print("A/A0 target | E* (GPa) | A/A0 | phase (deg) | asin(A/A0) predicted | peak force (nN)")
for q in rows: print("%11.2f | %8.1f | %.3f | %11.1f | %20.1f | %7.2f" % q)
r = scan(smp, Tip(10.0), Material(1.0), Tapping(0.8, 4000.0, 1500.0, nx=48, ny=12, cantilever=Cantilever(3.0, 70.0, 120.0, 20.0)), quiet)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a, img, ti, un in zip(ax, (r.height_trace, np.degrees(r.phase_trace), r.force_peak_trace), ("height", "phase", "peak force"), ("nm", "deg", "nN")): h = a.imshow(img, extent=[0, 500, 500, 0], aspect="auto"); a.set_title("tapping: "+ti, fontsize=9); plt.colorbar(h, ax=a, label=un)
plt.tight_layout()
""")
md("""## What these examples do not show
No diagnosis from the images: it was tested twice and failed (68.8 % and 76.1 % acceptable answers against 80 % and 85 % required). No real scan was used.""")
g = {"__name__": "nb"}; nb = new_notebook(); nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}; ec = 0
for kind, text in CELLS:
    if kind == "md": nb.cells.append(new_markdown_cell(text)); continue
    ec += 1; cell = new_code_cell(text); cell.execution_count = ec; buf = io.StringIO(); err = None
    with contextlib.redirect_stdout(buf):
        try: exec(compile(text, "<cell %d>" % ec, "exec"), g)
        except Exception: err = traceback.format_exc()
    if buf.getvalue(): cell.outputs.append(new_output("stream", name="stdout", text=buf.getvalue()))
    for n in plt.get_fignums():
        b = io.BytesIO(); plt.figure(n).savefig(b, format="png", dpi=80); cell.outputs.append(new_output("display_data", data={"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": "<Figure>"}, metadata={})); plt.close(n)
    if err: print(err); cell.outputs.append(new_output("error", ename="Error", evalue="see traceback", traceback=err.splitlines())); 
    nb.cells.append(cell)
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True); path = os.path.join(ROOT, "notebooks", "01_afm_twin_cause_and_effect.ipynb"); nbformat.write(nb, path); print("wrote", path, round(os.path.getsize(path)/1e6, 2), "MB")
