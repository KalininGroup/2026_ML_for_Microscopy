"""Builds afm_twin.html, one file that runs the twin in the browser, from page_template.html, twin.js and the fitted numbers; then checks twin.js against twin.py (needs node).
python make_page.py"""
import json, pathlib, subprocess, tempfile
import numpy as np
from data import GRATING_PIXEL as PX, LEVER_GRATING as L
from fit_curves import best, detuning, sample
from grating import G, NOISE, PHASE0, RATIO, SET, move, neighbour, score
from twin import Loop, Twin

HERE = pathlib.Path(__file__).parent; P = json.loads((HERE / "grating_params.json").read_text()); p = best("grating")["p"]; S = sample(p); R = json.loads((HERE / "grating.json").read_text()); Y = np.load(HERE / "grating_lines.npz")
par = dict(E=S.E, H=S.H, eta=S.eta, gap=S.gap, loss=S.loss, reach=S.reach, scale=p[3], k=L.k, f0=L.f0, Q=L.Q, detune=detuning(PHASE0, L), f_piezo=P["f_piezo"], noise=NOISE, unit=P["per_unit"]); lines = []; r3 = lambda v: np.round(np.asarray(v, float), 1).tolist()
order = np.argsort([q["error"] / R["settings"][i][1] for i, q in enumerate(R["methods"]["twin"])])
for n in order[[1, 5, 10, 15, 19]]:                                                                         # from one of the best to the worst held-out setting
    i = int(Y["test"][n]); _, (h, a, f) = score(i, (Y["height"][n], Y["amplitude"][n], Y["phase"][n]), P["lag_h"], P["lag_a"]); m = G["height"][i][0]; c = np.polyfit(np.arange(256), m, 1)
    base = np.polyval(c, np.arange(256)); lines.append(dict(A0=RATIO * G["drive"][i], sp=SET * G["setpoint"][i] / RATIO / G["drive"][i], gain=G["gain"][i], h=r3(m - base), th=r3(h[0] - base), a=r3(G["amplitude"][i][0]), ta=r3(a[0]), f=r3(G["phase"][i][0]), tf=r3(f[0])))
med = lambda k, m: np.median([q[m] for q in R["methods"][k]])
text = (f"Lines across a calibration grating, at settings never used to adjust the twin. Median error of the error signal over all 20 of them: {med('twin', 'error'):.2f} nm for the twin, {med('flat guess', 'error'):.2f} nm if one assumes a perfect loop, "
        f"{med('nearest measured line', 'error'):.2f} nm if one copies the most similar measured line, {med('mean of the nearest lines', 'error'):.2f} nm for the mean of the {R['lines averaged']} most similar ones. A loop on a hard wall, with no force law at all, "
        f"already gives {med('loop with a hard wall, no force law', 'error'):.2f} nm: what is confirmed here is the feedback, not the force. The phase is not predicted. The list goes from one of the best cases to the worst.")
js = (HERE / "twin.js").read_text(); page = (HERE / "page_template.html").read_text().replace("/*DATA*/null", json.dumps(dict(p=par, lines=lines, text=text))).replace("/*TWIN*/", js); (HERE / "afm_twin.html").write_text(page); print("afm_twin.html", len(page) // 1000, "kB")

# the same lines in both languages: a step up and down, with a soft part, no noise
h = np.zeros(512); h[120:260] = 20.; h = h + 2 * np.sin(np.arange(512) / 30); soft = np.zeros(512, int); soft[330:450] = 1; cases = [dict(A0=A0, sp=q, gain=g, rate=v) for A0, q, g, v in ((20, .6, 40, 2), (40, .5, 60, 2), (60, .35, 30, 4), (30, .7, 20, 1), (12, .6, 30, 1))]; py = []
for c in cases:
    t = Twin(L, S, Loop(gain=c["gain"] * P["per_unit"] / p[3], f_piezo=P["f_piezo"]), dt=2e-6); q = t.scan(h, c["A0"], c["sp"], c["rate"] / .8, dict(E=np.where(soft, S.E * .1, S.E)), detune=par["detune"], thermal=False); py.append({k: q[k][0].reshape(128, 4).mean(1).tolist() for k in ("height", "amplitude", "phase")})
test = js + f"""
const p={json.dumps(par)},h=Float64Array.from({json.dumps(h.tolist())}),s=Uint8Array.from({json.dumps(soft.tolist())}),C={json.dumps(cases)},py={json.dumps(py)};const T=tableFor(p.gap,p.reach);
const sd=v=>{{const m=v.reduce((a,b)=>a+b)/v.length;return Math.sqrt(v.reduce((a,b)=>a+(b-m)**2,0)/v.length).toFixed(2)}};
for(let i=0;i<C.length;i++){{const c=C[i],r=scanLine(T,p,h,s,strengths(p,10,1),strengths(p,10,.1),{{A0:c.A0,Asp:c.A0*c.sp,gi:c.gain*p.unit/p.scale,fp:p.f_piezo,fd:5000,noise:0,quiet:true,dwell:.4/c.rate/512,dt:4e-6,P:p,R:10}},4);
 const e=k=>{{const d=Array.from(r[k],(v,j)=>Math.abs(v-py[i][k][j])).sort((a,b)=>a-b);return d[115].toFixed(3)}};console.log(JSON.stringify(c),"90 % of the pixels agree within: height",e("height"),"nm, amplitude",e("amplitude"),"nm, phase",e("phase"),"deg; rms of the amplitude",sd(r.amplitude),"and in Python",sd(py[i].amplitude),"nm")}}"""
with tempfile.TemporaryDirectory() as d: f = pathlib.Path(d) / "t.js"; f.write_text(test); print(subprocess.run(["node", str(f)], capture_output=True, text=True).stdout)
