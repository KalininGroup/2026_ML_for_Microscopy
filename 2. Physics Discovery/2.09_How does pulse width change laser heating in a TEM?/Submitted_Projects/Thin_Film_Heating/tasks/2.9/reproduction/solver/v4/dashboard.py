"""Build a standalone offline slider page from precomputed linear solver curves."""
import json
from pathlib import Path

import numpy as np

from heat2 import Radial, T0

HERE = Path(__file__).resolve().parent
KS = np.geomspace(15.0, 60.0, 9)
WIDTHS = np.geomspace(0.0003, 0.010, 13)
X = np.linspace(0.0, 1.5, 301)
REFERENCE_POWER, REFERENCE_ABSORB = 0.0092, 0.06


def curve_for(k, width):
    m = Radial(ka=float(k), absorb=REFERENCE_ABSORB)
    c = m.solve(power=REFERENCE_POWER, width=float(width), t_end=1.5 * float(width), dt=float(width) / 300)
    return np.interp(X, c[:, 0] / width, c[:, 1] - T0).tolist()


def bracket(values, x, log=False):
    v = np.log(values) if log else np.asarray(values)
    target = np.log(x) if log else x
    j = int(np.clip(np.searchsorted(v, target) - 1, 0, len(v) - 2))
    f = float((target - v[j]) / (v[j + 1] - v[j]))
    return j, float(np.clip(f, 0.0, 1.0))


def interp_profile(data, k, width):
    ik, fk = bracket(KS, k, log=True)
    iw, fw = bracket(WIDTHS, width, log=True)
    g = np.asarray(data["curves"])
    return ((1 - fk) * (1 - fw) * g[ik][iw] +
            fk * (1 - fw) * g[ik + 1][iw] +
            (1 - fk) * fw * g[ik][iw + 1] +
            fk * fw * g[ik + 1][iw + 1])


def main():
    profiles = [[curve_for(k, w) for w in WIDTHS] for k in KS]
    data = {"conductivity_W_mK": KS.tolist(), "width_s": WIDTHS.tolist(),
            "x_widths": X.tolist(), "curves": profiles,
            "reference_power_W": REFERENCE_POWER, "reference_absorptance": REFERENCE_ABSORB}
    rng = np.random.default_rng(106)
    errors = []
    for k, width in zip(rng.uniform(15, 60, 100), np.exp(rng.uniform(np.log(WIDTHS[0]), np.log(WIDTHS[-1]), 100))):
        pred = interp_profile(data, k, width)
        exact = np.asarray(curve_for(k, width))
        errors.append(float(np.max(np.abs(pred - exact))))
    max_error = max(errors)
    if max_error > 5.0:
        raise AssertionError(f"dashboard interpolation error {max_error:.3f} K exceeds 5 K")
    data["interpolation_test"] = {"random_cases": 100, "max_curve_error_K": max_error,
                                  "median_curve_error_K": float(np.median(errors))}
    payload = json.dumps(data, separators=(",", ":"))
    html = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Laser heating simulation</title>
<style>
body{font:16px system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#17212b;background:#fafbfc}
h1{font-size:1.55rem} .controls{display:grid;grid-template-columns:repeat(2,minmax(240px,1fr));gap:1rem 2rem;margin:1.3rem 0}
label{display:grid;grid-template-columns:1fr auto;gap:.45rem;align-items:center}input{grid-column:1/3;width:100%}
canvas{width:100%;height:auto;background:white;border:1px solid #d5dbe1;border-radius:8px}
.notice{font-weight:700;color:#9b2c2c;margin:.8rem 0}.meta{color:#53616d;font-size:.92rem}
@media(max-width:600px){.controls{grid-template-columns:1fr}}
</style>
<h1>Laser pulse heating of the film</h1>
<p class="notice">simulation, not a measured temperature</p>
<div class="controls">
<label>Incident power <output id="pval"></output><input id="power" type="range" min="1" max="20" step="0.1" value="9.2"></label>
<label>Pulse length <output id="wval"></output><input id="width" type="range" min="0.3" max="10" step="0.1" value="10"></label>
<label>Absorptance <output id="aval"></output><input id="abs" type="range" min="1" max="15" step="0.1" value="6"></label>
<label>MoSe2 conductivity <output id="kval"></output><input id="cond" type="range" min="15" max="60" step="1" value="30"></label>
</div>
<canvas id="plot" width="960" height="470"></canvas>
<p class="meta" id="summary"></p>
<script>const DATA=__DATA__;
const $=id=>document.getElementById(id), ctx=$("plot").getContext("2d");
function bracket(a,x,log=false){let v=log?a.map(Math.log):a,t=log?Math.log(x):x,j;if(t<=v[0])j=0;else if(t>=v[v.length-1])j=v.length-2;else j=v.findIndex(z=>z>t)-1;let f=(t-v[j])/(v[j+1]-v[j]);return [j,Math.max(0,Math.min(1,f))]}
function profile(k,w){let [i,a]=bracket(DATA.conductivity_W_mK,k,true),[j,b]=bracket(DATA.width_s,w,true),g=DATA.curves;return g[i][j].map((_,q)=>(1-a)*(1-b)*g[i][j][q]+a*(1-b)*g[i+1][j][q]+(1-a)*b*g[i][j+1][q]+a*b*g[i+1][j+1][q])}
function draw(){let p=+$('power').value,w=+$('width').value/1000,a=+$('abs').value/100,k=+$('cond').value;
 $('pval').textContent=p.toFixed(1)+' mW';$('wval').textContent=(w*1000).toFixed(1)+' ms';$('aval').textContent=(a*100).toFixed(1)+'%';$('kval').textContent=k.toFixed(0)+' W/m/K';
 let rise=profile(k,w).map(z=>z*(p/9.2)*(a/0.06)),T=rise.map(z=>298+z), W=ctx.canvas.width,H=ctx.canvas.height,L=66,R=22,TOP=24,B=52;
 let ymax=Math.max(350,Math.ceil(Math.max(...T)/100)*100),xmax=1.5*w*1000;ctx.clearRect(0,0,W,H);ctx.strokeStyle='#d9e0e6';ctx.fillStyle='#45525d';ctx.font='14px system-ui';
 for(let i=0;i<=5;i++){let y=TOP+(H-TOP-B)*i/5,val=ymax*(1-i/5);ctx.beginPath();ctx.moveTo(L,y);ctx.lineTo(W-R,y);ctx.stroke();ctx.fillText(val.toFixed(0)+' K',8,y+5)}
 for(let i=0;i<=5;i++){let x=L+(W-L-R)*i/5;ctx.beginPath();ctx.moveTo(x,TOP);ctx.lineTo(x,H-B);ctx.stroke();ctx.fillText((xmax*i/5).toFixed(1),x-12,H-25)}
 ctx.fillText('time after pulse starts (ms)',W/2-82,H-5);ctx.save();ctx.translate(18,H/2+45);ctx.rotate(-Math.PI/2);ctx.fillText('hole mean temperature (K)',0,0);ctx.restore();
 ctx.strokeStyle='#166b91';ctx.lineWidth=3;ctx.beginPath();T.forEach((v,i)=>{let x=L+(W-L-R)*i/(T.length-1),y=TOP+(H-TOP-B)*(1-v/ymax);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke();
 let row=Math.round(DATA.x_widths.length-1);let end=298+profile(k,w)[200]*(p/9.2)*(a/0.06);$('summary').textContent='Simulated hole-mean at pulse end: '+end.toFixed(1)+' K. The displayed profile is bilinearly interpolated in log pulse length and log conductivity; power and absorptance use exact linear scaling.';
}['power','width','abs','cond'].forEach(id=>$(id).addEventListener('input',draw));draw();
</script></html>'''.replace("__DATA__", payload)
    (HERE / "dashboard.html").write_text(html)
    print(json.dumps(data["interpolation_test"], indent=2))


if __name__ == "__main__":
    main()
