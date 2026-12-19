"""Status page of the t13 training: reads F:/track_t13/loss.csv and the results JSON every minute and writes one self-contained page.

    python scratches/t13_status.py [--folder F:/track_t13] [--once]         # then open F:/track_t13/status.html; it reloads itself

Standard library only, no GPU, no contact with the training process: it only reads the two files. Stops 20 min after the end time.
"""
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

END = datetime.fromisoformat(sys.argv[sys.argv.index("--until") + 1] if "--until" in sys.argv else "2026-12-17T06:30")
ROOT = Path(__file__).resolve().parents[1]
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "t13"
JSON = ROOT / f"results/track_t/{TAG}_free_shape.json"
LOSS = "loss.csv" if TAG == "t13" else f"{TAG}_loss.csv"
DEMO = "demo scene, new tips, 128 lines after the alarm"
WIN = "lopsided tips, spikes and pillars"

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>t13 training</title><style>
:root{--page:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--s1:#257de0;--s2:#f47230;--s3:#00b894}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--s1:#338ced;--s2:#e76624;--s3:#00a888}}
body{margin:0;padding:24px;background:var(--page);color:var(--ink);font:15px/1.45 system-ui,sans-serif}main{max-width:1000px;margin:auto}
h1{font-size:22px;margin:0 0 2px}h2{font-size:16px;margin:0}p{margin:2px 0 10px;color:var(--ink2)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}.card{background:var(--card);border-radius:8px;padding:14px 16px;margin-bottom:14px}
.tiles .card{margin:0}.tiles b{display:block;font-size:24px;font-weight:600}.tiles span{color:var(--ink2);font-size:13px}
svg{width:100%;display:block;overflow:visible}svg text{fill:var(--ink2);font-size:12px}.key{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;margin-bottom:6px}
.key i{display:inline-block;width:18px;height:2px;vertical-align:middle;margin-right:6px}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--grid)}th{color:var(--ink2);font-weight:500}.wrap{overflow-x:auto}
#tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:6px;padding:6px 10px;font-size:13px;display:none;white-space:nowrap}
</style></head><body><main><h1>Free tip shape network (t13)</h1><p id="sub"></p><div class="tiles" id="tiles"></div><div id="charts"></div>
<div class="card"><h2>All evaluations</h2><p>Demo scene, 30 lopsided tips never trained, 128 lines after the alarm; and 240 windows of spike and pillar scenes.</p><div class="wrap"><table id="tab"></table></div></div>
</main><div id="tip"></div><script>const D=/*DATA*/;
const $=q=>document.querySelector(q),f=(v,u)=>v==null?"–":u=="%"?Math.round(v*100)+" %":v.toFixed(2)+" nm",k=v=>v>=1000?(v/1000)+"k":v;
$("#sub").textContent=D.sub;
$("#tiles").innerHTML=D.tiles.map(t=>`<div class="card"><span>${t[0]}</span><b>${t[1]}</b><span>${t[2]}</span></div>`).join("");
$("#tab").innerHTML="<tr>"+D.head.map(h=>`<th>${h}</th>`).join("")+"</tr>"+D.rows.map(r=>"<tr>"+r.map(c=>`<td>${c}</td>`).join("")+"</tr>").join("");
function nice(m){const p=10**Math.floor(Math.log10(m/4)),r=m/4/p;return p*(r<=1?1:r<=2?2:r<=5?5:10)}
D.charts.forEach(c=>{const W=960,H=260,L=48,R=16,T=10,B=34,box=document.createElement("div");box.className="card";
const xs=c.series.flatMap(s=>s.pts.map(p=>p[0])),ys=c.series.flatMap(s=>s.pts.map(p=>p[1]));if(!xs.length)return;
const xm=Math.max(...xs,5000),ym=c.unit=="%"?1:Math.max(...ys)*1.08,X=v=>L+v/xm*(W-L-R),Y=v=>H-B-v/ym*(H-T-B);let g="";
const sy=c.unit=="%"?.25:nice(ym),sx=nice(xm);for(let v=0;v<=ym+1e-9;v+=sy)g+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(${v?"--grid":"--axis"})"/><text x="${L-8}" y="${Y(v)+4}" text-anchor="end">${c.unit=="%"?Math.round(v*100)+" %":+v.toFixed(2)}</text>`;
for(let v=0;v<=xm;v+=sx)g+=`<text x="${X(v)}" y="${H-B+18}" text-anchor="middle">${k(v)}</text>`;
g+=`<text x="${W-R}" y="${H-1}" text-anchor="end">training step</text>`;
(c.marks||[]).forEach(m=>{if(m[0]<xm)g+=`<line x1="${X(m[0])}" x2="${X(m[0])}" y1="${T}" y2="${H-B}" stroke="var(--axis)" stroke-dasharray="3 4"/><text x="${X(m[0])+6}" y="${T+10}">${m[1]}</text>`});
c.series.forEach(s=>{g+=`<polyline fill="none" stroke="var(${s.color})" stroke-width="2" stroke-linejoin="round" ${s.flat?'stroke-dasharray="6 4"':""} points="${s.pts.map(p=>X(p[0])+","+Y(p[1])).join(" ")}"/>`;
if(!s.flat&&s.pts.length<60)s.pts.forEach(p=>g+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" fill="var(${s.color})" stroke="var(--card)" stroke-width="2"/>`)});
box.innerHTML=`<h2>${c.title}</h2><p>${c.text}</p>`+(c.series.length>1?`<div class="key">${c.series.map(s=>`<span><i style="background:var(${s.color})"></i>${s.name}</span>`).join("")}</div>`:"")+`<svg viewBox="0 0 ${W} ${H}">${g}<line class="cross" y1="${T}" y2="${H-B}" stroke="var(--axis)" style="display:none"/><rect x="${L}" y="0" width="${W-L-R}" height="${H}" fill="transparent"/></svg>`;
$("#charts").append(box);const svg=box.querySelector("svg"),cross=box.querySelector(".cross"),tip=$("#tip"),main=c.series[0].pts;
svg.onmousemove=e=>{const r=svg.getBoundingClientRect(),v=((e.clientX-r.left)/r.width*W-L)/(W-L-R)*xm,p=main.reduce((a,b)=>Math.abs(b[0]-v)<Math.abs(a[0]-v)?b:a);
cross.style.display="";cross.setAttribute("x1",X(p[0]));cross.setAttribute("x2",X(p[0]));tip.style.display="block";
tip.innerHTML=`step ${p[0].toLocaleString("en")}<br>`+c.series.map(s=>{const q=s.flat?s.pts[0]:s.pts.find(a=>a[0]==p[0]);return q?`${s.name}: ${f(q[1],c.unit)}`:""}).filter(Boolean).join("<br>");
tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+"px";tip.style.top=e.clientY+14+"px"};svg.onmouseleave=()=>{cross.style.display="none";tip.style.display="none"}});
</script></body></html>"""


def build(folder):
    hist = json.loads(JSON.read_text())["history"]
    loss = {}
    if (folder / LOSS).is_file():
        for line in (folder / LOSS).read_text().splitlines():
            q = line.split(",")
            if len(q) == 3:
                loss[int(q[0])] = (float(q[1]), q[2])                # after a resume the newer value of a step counts
    steps = sorted(loss)
    now, last = datetime.now(), hist[-1]
    seen = datetime.fromisoformat(loss[steps[-1]][1] if steps else last["time"])
    step = max(steps[-1] if steps else 0, last["step"])
    idle = (now - seen).total_seconds() / 60
    state = "finished" if now > END and idle > 2 else "running" if idle < 6 else "NO NEWS"
    speed = None
    if len(steps) > 3:
        a, b = steps[max(-30, -len(steps))], steps[-1]
        dt = (datetime.fromisoformat(loss[b][1]) - datetime.fromisoformat(loss[a][1])).total_seconds()
        speed = dt / (b - a) if b > a else None
    d = last[DEMO]
    real = [h for h in hist if h["step"]]                            # step 0 is an untrained network and would flatten the chart
    x1 = max(step, 5000)

    def flat(key, name, color, get):
        return {"name": name, "color": color, "flat": True, "pts": [[0, get(d, key)], [x1, get(d, key)]]}
    err = lambda r, q: r["error_nm"][q]                              # noqa: E731
    side = lambda r, q: r["lopsided"][q]["side_right"]               # noqa: E731
    charts = [
        {"title": "Training error (the loss curve)", "unit": "nm",
         "text": "Height error of the drawn tip on fresh training windows, mean of 200 steps (the night run: of 4 batches only, hence the noise). No epochs: new images are simulated all the time.",
         "series": [{"name": "training error", "color": "--s1", "pts": [[s, loss[s][0]] for s in steps[::max(len(steps) // 400, 1)]]}]},
        {"title": "Error on lopsided tips never trained", "unit": "nm", "text": "Demo scene, 128 lines after the alarm. Lower is better; below the dashed green line no round tip can follow.",
         "series": [{"name": "this network", "color": "--s1", "pts": [[h["step"], err(h[DEMO], "network")] for h in real]},
                    flat("blind", "blind reconstruction", "--s2", err), flat("best_round", "best possible round tip", "--s3", err)]},
        {"title": "Lopsided side called correctly", "unit": "%", "text": "Same scans. 50 % is a coin toss.",
         "series": [{"name": "this network", "color": "--s1", "pts": [[h["step"], side(h[DEMO], "network")] for h in real]},
                    flat("blind", "blind reconstruction", "--s2", side), flat("t3", "network in the demo so far", "--s3", side)]}]
    pc = lambda v: "–" if v is None else f"{v:.0%}"                  # noqa: E731
    head = ["step", "time", "demo: error nm", "side right", "side and half the size", "windows: error nm", "side right", "side and half the size", "tip unchanged: error nm"]
    rows = []
    for h in reversed(real):
        a, b = h[DEMO], h[WIN]
        rows.append([f"{h['step']:,}", h["time"][11:16]] + [v for r in (a, b) for v in (
            f"{err(r, 'network'):.2f}", pc(side(r, "network")), pc(r["lopsided"]["network"]["side_right_and_half_the_size"]))]
            + [f"{err(h['tip unchanged, spikes and pillars'], 'network'):.2f}"])
    left = max((END - now).total_seconds(), 0)
    total = f"about {round((step + left / speed) / 1000)}k by 06:30" if speed and state == "running" else "stops at 06:30"
    tiles = [["State", state, f"last sign of life {seen:%H:%M}"], ["Training step", f"{step:,}", total],
             ["Training error now", f"{loss[steps[-1]][0]:.2f} nm" if steps else "–", "mean of 200 steps"],
             ["Lopsided side right", pc(side(d, "network")) if real else "–", f"blind reconstruction {pc(side(d, 'blind'))}, demo network so far {pc(side(d, 't3'))}"]]
    data = dict(sub=f"Updated {now:%H:%M:%S}, reloads every minute. Evaluations every 5,000 steps.", tiles=tiles, charts=charts, head=head, rows=rows)
    part = folder / f"{TAG}_status.part"
    part.write_text(PAGE.replace("/*DATA*/", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")
    part.replace(folder / ("status.html" if TAG == "t13" else f"{TAG}_status.html"))


if __name__ == "__main__":
    folder = Path(sys.argv[sys.argv.index("--folder") + 1]) if "--folder" in sys.argv else Path("F:/track_t13")
    while True:
        try:
            build(folder)
        except (OSError, ValueError) as e:                           # a file is just being written; the next minute reads it again
            print(datetime.now(), e, flush=True)
            if "--once" in sys.argv:
                raise
        if "--once" in sys.argv or datetime.now() > END + timedelta(minutes=20):
            break
        time.sleep(60)
