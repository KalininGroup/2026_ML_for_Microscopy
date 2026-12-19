"""Build the offline Study 19S channel explorer with Python's standard library.

Run python3 -IBS generate.py --study /path/to/study. Each of regular1,
regular3 and novel1 must contain outcomes.csv and simple.csv from the archived
19S release. The page reads no files at runtime and performs no simulations.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPLETE = "b1af58f45b69f1344af8f35356b2373f87c2f0c967e970c154059e82b4b8d394"
FILES = {
    "regular1/outcomes.csv": "e581866e321d2c2f899c9ea9fe78924aedec1ebaa80d268b86ce9c4a695f41d2",
    "regular1/simple.csv": "c1eee3960cf1306caf7e63e76aa43dc65508008884f4f2b6a67af757a49b9c63",
    "regular3/outcomes.csv": "457a8bae99911710509bcdeff0750290acf53c59bf541da17343e4d7e87c27f1",
    "regular3/simple.csv": "0dce97df088448d89ea565b787f2e84118de8d0fd7ff58522b4e2b321e6b2ab2",
    "novel1/outcomes.csv": "799095f20eaa4c2cd8785364761fc506b5497b055e7a800bca2920e1832be754",
    "novel1/simple.csv": "4c88b57648b994df44839ecdb9825cf3dbddc2f6b455492da93df2b66d3cd8c8",
}
PANEL_N = {"regular1": 512, "regular3": 512, "novel1": 256}
CORNERS = ("SW", "SE", "NW", "NE")
SETS = ["+".join(s) for k in range(1, 5) for s in combinations(CORNERS, k)]


def read(study, filename):
    raw = (study / filename).read_bytes()
    if sha256(raw).hexdigest() != FILES[filename]:
        raise ValueError(f"Fingerprint mismatch for {filename}")
    reader = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))
    return {row["name"]: row for row in reader}


def verify(ok, key):
    if not ok:
        raise ValueError(f"Archive inconsistency for {key}")


def equal(a, b):
    return isclose(a, b, abs_tol=1e-10, rel_tol=1e-12)


def panel(study, name, n):
    outcomes = read(study, name + "/outcomes.csv")
    simple = read(study, name + "/simple.csv")
    expected = {"command", "all18", "pooled", *SETS, *("simple_" + k for k in SETS)}
    verify(set(outcomes) == expected and set(simple) == set(SETS), name)
    data = {}
    full = float(outcomes["pooled"]["mean_wait"])
    for key, r in outcomes.items():
        if key == "all18":
            continue
        item = {k: int(r[k]) for k in ("n", "failures", "max_values", "same", "p95", "worst", "over5")}
        item.update({k: float(r[k]) for k in ("mean_wait", "mean_values", "valid_per_h", "lost_s", "hi")})
        item["gate"] = r["gate"] == "True"
        verify(item["n"] == n and item["failures"] == 0, key)
        verify(equal(item["mean_wait"] - full, item["lost_s"]), key)
        verify(item["gate"] == (item["hi"] < 2 and item["p95"] <= 5), key)
        verify(item["p95"] <= item["worst"] and item["mean_values"] <= item["max_values"], key)
        if key in SETS:
            verify(item["max_values"] <= len(key.split("+")) * 9, key)
        data[key] = item
    for key, s in simple.items():
        before = data["simple_" + key]["mean_wait"]
        after = data[key]["mean_wait"]
        verify(equal(float(s["simple_s"]), before) and equal(float(s["new_s"]), after), key)
        verify(equal(float(s["saved"]), before - after), key)
        verify(int(s["earlier"]) + int(s["tied"]) == n, key)
        data[key]["simple"] = {k: float(s[k]) for k in ("saved", "lo", "hi")}
        data[key]["simple"]["earlier"] = int(s["earlier"])
        data[key]["simple"]["tied"] = int(s["tied"])
    return data


def render(study):
    panels = {key: panel(study, key, n) for key, n in PANEL_N.items()}
    verify(all(panels["regular1"][k]["gate"] for k in ("NE", "SE+NE")), "primary")
    verify(not any(panels["regular3"][k]["gate"] for k in SETS), "3 mK")
    verify(panels["novel1"]["SE+NE"]["gate"] and not panels["novel1"]["NE"]["gate"], "irregular")
    return (HTML.replace("@@RESULTS@@", json.dumps(panels, separators=(",", ":"), allow_nan=False))
            .replace("@@COMPLETE@@", COMPLETE))


HTML = r'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; connect-src 'none'; form-action 'none'">
<title>How many readings are enough? · AFM Study 19S</title>
<style>
:root{--paper:#f7f6ef;--white:#fffefa;--ink:#112e32;--dim:#486368;--teal:#006c62;--ox:#a33f17;--pale:#d8e8df;--rule:#c8d6ce;--dark:#102c31;--mint:#adf0d8;--light:#c1dbd6;--sans:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
*{box-sizing:border-box}
body,button{color:var(--ink);font:16px/1.45 var(--sans);font-variant-numeric:tabular-nums}
body{margin:0;background:var(--paper)}
main{margin:auto;max-width:1310px;padding:0 40px 23px}
header,nav,.brand,.bar,.tabs,.flex,.presets,.schedule,.top,.condition,.metric,.row{display:flex;align-items:center;gap:10px}
header,.bar,.flex,.schedule,.top,.row{justify-content:space-between}
header{padding:15px 0;border-bottom:1px solid var(--rule)}
nav{gap:18px}
a,.link{font-weight:610;text-underline-offset:.2em;color:var(--teal)}
nav a{font-size:14px;text-decoration:none}
a:hover,.link:hover{color:var(--ox);text-decoration:underline}
.brand,.eyebrow{font:650 12px/1.45 ui-monospace,"Courier New",monospace;letter-spacing:.085em;text-transform:uppercase;color:var(--teal)}
h1,h2,h3,p,figure{margin:0}
h1,h2{font:400 clamp(36px,4.2vw,58px)/1.09 Georgia,serif;letter-spacing:-.038em}
h1{margin:20px 0 9px}
h1 em{color:var(--teal)}
h2{font-size:clamp(28px,2.85vw,36px);margin:6px 0 12px}
h3{font-size:17px}
.deck{max-width:990px;font-size:17px;color:var(--dim)}
.bar{margin:18px 0 15px;gap:11px 18px;flex-wrap:wrap}
.bar .tabs{flex-wrap:wrap;gap:8px}
.condition{font-size:14px;color:var(--dim)}
button{background:var(--white);font-size:14px;font-weight:605;cursor:pointer;min-height:39px;padding:8px 13px;border:1px solid #aabdb5;border-radius:6px}
button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:white}
button:hover:not(:disabled){box-shadow:0 0 0 2px rgba(0,108,98,.24)}
button:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid #d7772c;outline-offset:3px}
button:disabled{cursor:default}
.sr{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden;white-space:nowrap}
.lab{display:grid;grid-template-columns:44fr 56fr;border:1px solid #b9c9c1;border-radius:14px;overflow:hidden;background:var(--white)}
.lab>section{padding:21px 24px;min-width:0;display:flex;flex-direction:column}
.dark{background:var(--dark);color:#edfbf6}
.dark .eyebrow{color:var(--light)}
.dark button{color:#e0f4ee;background:transparent;border-color:#5b7f81}
.dark button[aria-pressed=true]{background:var(--mint);color:var(--ink);border-color:var(--mint)}
.dark button:hover:not(:disabled){box-shadow:0 0 0 2px #90d7cc88}
.dark button:focus-visible{outline-color:#ffa169}
.presets{gap:6px}
.presets button{font-size:13px;padding:6px 10px;min-height:34px}
.top{gap:6px 14px;flex-wrap:wrap}
.board{height:clamp(182px,24vh,220px);position:relative;margin:12px auto;width:min(100%,490px)}
.board svg{position:absolute;inset:0;height:100%;width:100%}
.board .plate{fill:#193d41;stroke:#739592;stroke-width:1.4}
.board .trace{stroke:#739592;stroke-width:1;fill:none}
.board .center{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);text-align:center;pointer-events:none;font-size:13px;line-height:1.23;color:var(--light);white-space:nowrap}
#nCorners{display:block;font-size:29px;font-weight:620;letter-spacing:-.035em;color:#eefbf4}
.board button{display:flex;align-items:center;justify-content:center;position:absolute;transform:translate(-50%,-50%);width:82px;font-size:16px;letter-spacing:.015em;min-height:43px;gap:8px;background:#102c31;border:1.5px solid #87a6a3;color:#bcd4cf;border-radius:22px}
.corner:before{content:"";display:block;border:1.8px solid #b8cfcb;border-radius:50%;width:10px;height:10px}
.corner[aria-pressed=true]:before{background:var(--teal);border-color:var(--teal);box-shadow:inset 0 0 0 2px var(--mint)}
.corner[aria-pressed=true]{box-shadow:0 0 0 5px #94efd715}
#NW,#SW{left:15%}#NE,#SE{left:85%}#NW,#NE{top:16%}#SW,#SE{top:84%}
.helper,.foot,.small{font-size:14px;line-height:1.43;color:var(--dim)}
.dark .helper,.dark .small{color:var(--light)}
.helper{text-align:center;margin:-2px 0 14px;font-size:13px}
.schedule{margin-top:auto;padding-top:13px;border-top:1px solid #45686a;font-size:14px;gap:6px}
.schedule output{font-weight:660;color:var(--mint);white-space:nowrap}
.slots{display:grid;grid-template-columns:1.2fr repeat(8,1fr);gap:5px;margin:9px 0 10px;text-align:center;font-weight:550;font-size:13px}
.slots span{padding:4px 0;border-top:2px solid var(--mint);color:var(--mint);background:#204647}
.slots .cold{border-color:#f0c69c;background:#344747;color:#ffdeba}
.dark .small{font-size:13px}
.timing .top{gap:6px 12px}
#active{font-size:20px;letter-spacing:-.02em;font-weight:660}
#status{font-weight:670;font-size:14px}
.good{color:var(--teal)}
.bad{color:var(--ox)}
#label{font-size:12.5px;letter-spacing:.03em;color:var(--dim)}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:18px 0 20px}
.metric{display:block;min-width:0}
.metric:last-child{padding-left:23px;border-left:1px solid var(--rule)}
.metric p{font-size:14px;color:var(--dim);margin-block:5px 0}
.metric b{font-size:clamp(34px,3.7vw,48px);line-height:1.05;font-weight:640;letter-spacing:-.048em}
.metric b small{font-size:.56em;letter-spacing:-.01em;font-weight:550}
#values{color:var(--teal)}
.criteria{border-top:1px solid var(--rule);padding-top:13px}
.row{font-size:14px;align-items:baseline}
.row strong{font-weight:640}
.row output{font-weight:680;white-space:nowrap;font-size:15px}
.meter{height:11px;background:#e5ebe6;margin:8px 0 14px;position:relative}
.meter i,.meter b{position:absolute;left:0;top:0;height:100%;background:currentColor}
.meter i:after{content:"";position:absolute;right:-4.5px;top:1px;width:9px;height:9px;border-radius:50%;background:currentColor}
.meter b{height:calc(100% + 8px);top:-4px;width:2px;background:var(--ink)}
#mTail{margin-bottom:5px}
.ticks{position:relative;height:16px;color:var(--dim);font-size:12px;line-height:1.3}
.ticks span{position:absolute;top:0;white-space:nowrap}
.ticks span:first-child{left:0}
.ticks span:nth-child(2){left:33.3333%;transform:translateX(-50%)}
.ticks span:nth-child(3){left:66.6667%;transform:translateX(-50%)}
.ticks span:last-child{right:0}
#tails{margin:11px 0 15px;font-size:14px;color:var(--dim)}
.foot{border-top:1px solid var(--rule);padding-top:13px;margin-top:auto}
.foot strong,.small strong,.note strong{color:var(--ink)}
.note{margin:14px 0 21px;color:var(--dim);font-size:15px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:32px;border-top:1px solid var(--rule);padding:23px 0 24px}
.grid section{min-width:0}
.grid .small{margin-top:11px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-bottom:1px solid var(--rule);padding:8px 5px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left;padding-left:0;white-space:normal}
th{font-weight:550}
td:last-child,th:last-child{padding-right:0}
thead th{font-size:13px;font-weight:610;color:var(--dim);white-space:normal}
tbody tr.active{background:#e0eee6;color:var(--teal)}
tbody tr.active th,tbody tr.active td{font-weight:650}
button.link{font:inherit;font-weight:600;background:none;min-height:0;text-decoration:underline;padding:0;border:none}
th button.link{white-space:nowrap}
#deltas th{padding-block:6px}
#deltas th button{min-height:25px}
#deltas td:nth-child(3){font-weight:610}
summary{font-size:14px;font-weight:620;color:var(--teal);cursor:pointer}
details{margin:12px 0 10px;font-size:14px;color:var(--dim)}
details p{margin:9px 0;max-width:980px}
.methods{border-top:1px solid var(--rule);padding-top:17px}
.methods .small{margin:0 0 16px;max-width:1050px}
footer{border-top:1px solid var(--rule);margin-top:18px;padding-top:14px;font-size:13px;color:var(--dim)}
code{overflow-wrap:anywhere}
@media(max-width:1080px){
main{padding-inline:24px}
.lab>section{padding:20px}
.lab{grid-template-columns:46fr 54fr}
.metrics{gap:13px}
.metric:last-child{padding-left:15px}
.metric p{font-size:13px}
.grid{gap:23px}
table{font-size:13px}
thead th{font-size:12px}
}
@media(max-width:920px){
main{max-width:820px}
.lab,.grid{grid-template-columns:1fr}
.lab>section{padding:20px 25px}
.deck{font-size:16px}
.bar .tabs{gap:6px}
.lab .board{height:184px}
.grid{gap:24px}
table{font-size:14px}
}
@media(max-width:560px){
main{padding:0 14px 22px}
header{padding:11px 0}
.brand{font-size:10px;gap:6px}
.brand svg{width:26px;height:23px}
nav{gap:8px}
nav a{font-size:12px}
nav a:not(:first-child){display:none}
h1{font-size:clamp(21px,6.45vw,34px);margin:15px 0 8px}
.deck{font-size:14px;line-height:1.4}
.bar{gap:6px;margin:11px 0 10px}
.tabs button{font-size:12px;padding:6px 8px;min-height:36px}
.condition{font-size:12px}
.lab>section{padding:14px}
.top{gap:6px}
.eyebrow{font-size:10.5px}
.presets{gap:5px}
.presets button{font-size:12px;padding:5px 7px;min-height:32px}
.lab .board{height:146px;margin:8px auto}
.board button{min-height:38px;width:69px;font-size:14px;gap:5px}
.board .center{font-size:11px}
#nCorners{font-size:23px}
.helper{font-size:12px;margin-bottom:9px}
.schedule{padding-top:9px;font-size:12.5px}
.slots{font-size:12px;gap:4px;margin:6px 0}
.slots span{padding-block:2px}
.dark .small{font-size:12px}
#active{font-size:17px}
#label{font-size:11px}
#status{font-size:12.5px}
.metrics{margin:13px 0}
.metric b{font-size:clamp(25px,7.6vw,34px)}
.metric p,.row{font-size:12.5px}
.row output{font-size:13px}
.criteria{padding-top:10px}
#tails,.note,.foot,.grid .small,.methods .small{font-size:13px}
#tails{margin:9px 0}
.foot{padding-top:9px}
.note{margin:11px 0 15px}
.grid{padding:16px 0}
h2{font-size:26px;margin-bottom:9px}
th,td{font-size:12.5px;padding-inline:2.5px}
thead th{font-size:11.7px}
}
@media(max-width:365px){
main{padding-inline:10px}
.brand{font-size:9px}
.brand svg{width:20px}
.tabs button{padding-inline:5px;font-size:11px}
.lab>section{padding-inline:11px}
.helper{font-size:11.4px}
.metric b{font-size:25px}
.metric p{font-size:12px}
.presets button{padding-inline:5px}
th,td{font-size:11.9px}
thead th{font-size:11px}
}
</style></head>
<body><main>
<header>
 <div class="brand"><svg width="34" height="28" viewBox="0 0 34 28" aria-hidden="true"><path d="M1 23h32M3 22 14 5l8 12M17 23 29 6" fill="none" stroke="#173f3c" stroke-width="1.8"/><circle fill="#008675" cx="29" cy="6" r="3.8"/></svg>AFM &nbsp; / &nbsp; Thermal drift &nbsp; 2.10</div>
 <nav><a href="../index.html">← Overview</a><a href="#choices">Channel costs</a><a href="#method">Study 19S</a></nav>
</header>
<h1>How many readings <em>are enough?</em></h1>
<p class="deck">As the simulated AFM cools, compare a few scheduled reports with readings from all four corners every second.</p>
<noscript>This offline page needs JavaScript to display the archived results.</noscript>
<div class="bar">
 <div class="tabs" role="group" aria-label="Heating histories and bounded sensor errors">
  <button id="regular1" aria-pressed="true">Regular · 1 mK</button>
  <button id="regular3" aria-pressed="false">Regular · 3 mK</button>
  <button id="novel1" aria-pressed="false">Irregular · 1 mK</button>
 </div>
 <div id="condition" class="condition"></div>
</div>
<div class="lab">
 <section class="dark" aria-label="Corner selection and reporting schedule">
  <div class="top">
   <div class="eyebrow">Reporting corners</div>
   <div class="presets" role="group" aria-label="Two prespecified proposals and all four">
    <button id="single" aria-pressed="false" title="Prespecified single channel">NE only</button>
    <button id="pair" aria-pressed="true" title="Prespecified eastern pair">SE + NE</button>
    <button id="all" aria-pressed="false">All four</button>
   </div>
  </div>
  <div class="board" role="group" aria-label="Holder schematic seen from above, north at top">
   <svg viewBox="0 0 500 220" preserveAspectRatio="none" aria-hidden="true">
    <path class="plate" d="M75 35H425V185H75Z"/>
    <path class="trace" d="M75 81H104L126 57H182M75 139H104L126 163H182M425 81H396L374 57H318M425 139H396L374 163H318" opacity=".6"/>
    <path class="trace" d="M75 35L158 110 75 185M425 35L342 110 425 185" stroke-dasharray="3 4"/>
    <path class="trace" d="M83 110h76M341 110h76M250 35v18M250 167v18"/>
    <g stroke="#8bb9b3" fill="none" stroke-width="1.4">
     <path d="M174 80V65h18M308 65h18v15M174 140v15h18M308 155h18v-15"/>
    </g>
    <path fill="#bddbd4" d="M250 3l5 9h-10Z"/>
    <g stroke="#456569" stroke-width="1.2">
     <path d="M249 15v10M234 19v6M264 19v6M219 19v6M279 19v6"/>
    </g>
   </svg>
   <div class="center"><span id="nCorners"></span>reporting</div>
   <button id="NW" class="corner" aria-label="Northwest thermometer" aria-pressed="false">NW</button>
   <button id="NE" class="corner" aria-label="Northeast thermometer" aria-pressed="true">NE</button>
   <button id="SW" class="corner" aria-label="Southwest thermometer" aria-pressed="false">SW</button>
   <button id="SE" class="corner" aria-label="Southeast thermometer" aria-pressed="true">SE</button>
  </div>
   <p class="helper">Toggle a corner to change which readings are sent.</p>
  <div class="schedule"><strong>Reporting times (s)</strong><output id="budget"></output></div>
  <div class="slots" aria-label="Cold baseline, then scheduled seconds after heating">
   <span class="cold">Cold</span><span>0</span><span>5</span><span>15</span><span>35</span><span>65</span><span>110</span><span>180</span><span>280</span>
  </div>
  <p class="small">Each selected channel sends its cold baseline, then up to eight values. Reports stop at restart. All four filters keep updating at 1 Hz.</p>
 </section>
 <section class="timing" aria-label="Timing compared with the full pooled rule">
  <div class="top">
   <div><h3 id="active"></h3><div id="label"></div></div>
   <strong id="status"></strong>
  </div>
  <div class="metrics">
   <div class="metric"><b id="values"></b><p>mean reported values<br>vs <strong id="fullCount"></strong> pooled</p></div>
   <div class="metric"><b id="late"></b><p>mean extra wait<br>vs <strong id="fullWait"></strong> pooled</p></div>
  </div>
  <div class="criteria">
   <div class="row"><span>Mean delay, upper estimate · target <strong>&lt; 2 s</strong></span><output id="mean"></output></div>
   <div class="meter" id="mMean" aria-hidden="true"><i></i><b></b></div>
   <div class="row"><span>95th percentile · target <strong>≤ 5 s</strong></span><output id="tail"></output></div>
   <div class="meter" id="mTail" aria-hidden="true"><i></i><b></b></div>
   <div class="ticks" aria-hidden="true" id="scale"></div>
  </div>
  <p id="tails"></p>
  <p class="foot" id="scheduleCost"></p>
 </section>
</div>
<div role="status" aria-live="polite" class="sr" id="announce"></div>
<p class="note" id="panelNote"></p>
<div class="grid" id="choices">
 <section>
  <div class="eyebrow">One change at a time</div>
  <h2>What does each corner add?</h2>
  <table><caption class="sr">Change in mean values and wait when switching exactly one channel, with the resulting 95th percentile delay against the full benchmark</caption>
   <thead><tr><th scope="col">Change</th><th scope="col">Δ values</th><th scope="col">Δ mean wait</th><th scope="col">New p95</th><th scope="col">Timing</th></tr></thead>
   <tbody id="deltas"></tbody>
  </table>
  <p class="small" id="deltaGuide"></p>
 </section>
 <section>
  <div class="eyebrow">Same simulated histories</div>
  <h2>Which part saves time?</h2>
  <table><caption class="sr">Mean values reported including the cold baseline, mean restart wait and valid first repeats per simulated hour</caption>
   <thead><tr><th scope="col">Rule</th><th scope="col">Values</th><th scope="col">Mean wait</th><th scope="col" title="Valid first repeats per simulated hour">Valid/h</th></tr></thead>
   <tbody id="costs"></tbody>
  </table>
  <p class="small" id="simple"></p>
 </section>
</div>
<section class="methods" id="method" aria-label="Scope of Study 19S">
 <div class="eyebrow">Study 19S &nbsp; / &nbsp; Interpretation</div>
 <h2>What was actually reduced?</h2>
 <p class="small"><strong>Only the values sent to the analyst.</strong> All four locations belong to the same simulated apparatus. The controller still has the heating command. Every sensor filter updates once per second. These figures establish no reduction in physical sensing, hardware, energy, dose or financial cost.</p>
 <details><summary>What did the full pooled controller know?</summary>
  <p>The 19S benchmark receives all four cold values and the full four-channel record through the decision. It can evaluate every scheduled subset, the earlier four-channel controller, the command-only calculation and the simple controls. It takes the earliest valid restart available from those rules. It never sees the true mechanical state.</p>
  <p>The scheduled controller uses signed physical constraints to bound repeat motion. The simpler control carries a probe-based bound forward. Both may stop before the last scheduled report. Their actual mean numbers of values can therefore differ. Heating, waiting and repeating the scan count toward valid first repeats per simulated hour.</p>
 </details>
 <details><summary>How were the timing limits checked?</summary>
  <p>Delay is the paired difference in wait relative to the pooled controller. Both limits must hold. The 97.5th percentile of bootstrap mean delay must be strictly below 2 s, and the empirical nearest-rank 95th percentile must be at most 5 s. The stored bootstrap uses 10,000 paired resamples of whole holders. Vertical marks show the limits. Scale labels are in seconds.</p>
  <p>For a given sensor set, the bars use the same scale across the three panels. None of the displayed scheduled rules had a recorded motion failure or a deferral. The timing criteria assess simulated delay. Passing them cannot guarantee performance on a new instrument.</p>
 </details>
 <details><summary>Which comparisons were prespecified?</summary>
  <p>NE alone and the eastern pair (SE + NE) were specified before evaluation. The other 13 nonempty choices are descriptive. The regular panels reuse the same 512 histories at two bounds on readout disturbance. The irregular panel uses 256 fresh histories. The counts represent 768 unique simulated holders.</p>
  <p>Each channel is charged once for its baseline and once per scheduled report reached before the decision. The time labels show the schedule in order. The layout is schematic and the spacing between labels does not represent elapsed time.</p>
 </details>
</section>
<footer>Offline simulation · Study 19S only · No outside data or remote requests
 <details><summary>Archived tables</summary><p>The page embeds results from outcomes.csv and simple.csv for regular1, regular3 and novel1. All contrasts use the 19S pooled reference. Values shown are rounded after calculation. Completion manifest SHA-256 <code>@@COMPLETE@@</code>.</p></details>
</footer>
</main>
<script>
"use strict";
const panels=@@RESULTS@@;
const $=id=>document.getElementById(id);
const text=(id,t)=>$(id).textContent=t;
const corners=["SW","SE","NW","NE"];
const choices={single:8,pair:10,all:15};
const labels={regular1:"512 regular histories · 1 mK error bound",regular3:"Same 512 histories · 3 mK error bound",novel1:"256 fresh histories · 1 mK error bound"};
const key=mask=>corners.filter((c,i)=>mask&(1<<i)).join("+");
const pretty=mask=>key(mask).replaceAll("+"," + ");
const fmt=(x,k=3)=>x.toLocaleString("en-US",{minimumFractionDigits:k,maximumFractionDigits:k});
const signed=(n,k=3)=>(n<0?"−":n>0?"+":"")+fmt(Math.abs(n),k);
const timing=ok=>ok?"good":"bad";
const verdict=ok=>ok?"Pass":"Miss";
let mask=10, condition="regular1";
function choose(next){
  if(next<1||next>15)return;
  mask=next; render();
}
for(const [id,value] of Object.entries(choices))$(id).onclick=()=>choose(value);
corners.forEach((name,i)=>$(name).onclick=()=>choose(mask^(1<<i)));
for(const name of Object.keys(panels)){
  $(name).onclick=()=>{condition=name;render()};
}
function gauge(id,value,limit,pass,scale){
  const bar=$(id);
  bar.className="meter "+timing(pass);
  bar.querySelector("i").style.width=value*100/scale+"%";
  bar.querySelector("b").style.left=limit*100/scale+"%";
}
function alternatives(data,selected){
  const tbody=$("deltas");
  let buttons=[];
  for(let i=0;i<corners.length;i++){
    const alt=mask^(1<<i);
    const name=corners[i];
    const action=mask&(1<<i)?"Drop":"Add";
    const tr=document.createElement("tr");
    if(!alt){
      tr.innerHTML="<th scope='row'>"+name+"</th><td colspan='4'>Keep one reporting channel.</td>";
    }else{
      const next=data[key(alt)];
      const dv=next.mean_values-selected.mean_values;
      const dt=next.mean_wait-selected.mean_wait;
      const good=timing(next.gate);
      tr.innerHTML="<th scope='row'><button class='link'>"+action+" "+name+"</button></th>"+
       "<td>"+signed(dv,2)+"</td><td class='"+(dt>0?"bad":dt<0?"good":"")+"'>"+signed(dt)+" s</td>"+
       "<td>"+next.p95+" s</td><td class='"+good+"'>"+verdict(next.gate)+"</td>";
      const button=tr.querySelector("button");
      button.setAttribute("aria-label",action+" "+name+" and report "+pretty(alt));
      button.onclick=()=>{
        choose(alt);
        $(name).focus({preventScroll:true});
        if($("active").getBoundingClientRect().bottom<0)$("active").scrollIntoView({block:"start"});
      };
    }
    buttons.push(tr);
  }
  tbody.replaceChildren(...buttons);
  text("deltaGuide","Changes are relative to "+pretty(mask)+". A negative wait means an earlier restart. The new p95 compares the changed set with the pooled rule.");
}
function costs(data,selected){
  const options=[["Pooled · 1 Hz","pooled"]];
  if(mask!==15)options.push(["All four scheduled",key(15)]);
  options.push([pretty(mask)+" scheduled",key(mask)],["Simple · same set","simple_"+key(mask)],["Heating command","command"]);
  $("costs").replaceChildren(...options.map(([name,k])=>{
    const r=data[k];
    const tr=document.createElement("tr");
    tr.className=k===key(mask)?"active":"";
    tr.innerHTML="<th scope='row'>"+name+"</th><td>"+fmt(r.mean_values,2)+"</td><td>"+fmt(r.mean_wait)+" s</td><td>"+fmt(r.valid_per_h)+"</td>";
    return tr;
  }));
  const c=selected.simple;
  $("simple").innerHTML="With the same corners and reporting schedule, the signed physical bound saved <strong>"+fmt(c.saved,2)+" s</strong> on average versus the simple bound (95% interval "+fmt(c.lo,2)+"–"+fmt(c.hi,2)+" s). It released earlier on "+c.earlier+" of "+selected.n+" histories.";
}
function context(data){
  const e=data["SE+NE"], n=data.NE, all=data[key(15)];
  if(condition==="regular1"){
    $("panelNote").innerHTML="<strong>NE and SE + NE both passed at 1 mK on regular histories.</strong> Adding SE to NE cost "+fmt(e.mean_values-n.mean_values,2)+" more reported values per repeat and shortened the mean wait by "+fmt(n.mean_wait-e.mean_wait)+" s. Of these two proposals, only the pair passed on irregular histories. Both missed at 3 mK.";
  }else if(condition==="regular3"){
    $("panelNote").innerHTML="<strong>Neither proposed set met the timing limits.</strong> Even all four scheduled channels missed at 3 mK, with an upper mean delay of "+fmt(all.hi)+" s and a 95th percentile of "+all.p95+" s. No scheduled rule had an observed motion failure.";
  }else{
    $("panelNote").innerHTML="<strong>The eastern pair still met the limits. NE alone missed.</strong> The lowest mean delay among pairs shifted to SW + NE ("+fmt(data["SW+NE"].lost_s)+" s). That alternative was exploratory.";
  }
}
function render(){
  const data=panels[condition], selected=data[key(mask)], full=data.pooled;
  const n=key(mask).split("+").length;
  const fixed=mask===8||mask===10;
  for(const button of Object.keys(panels))$(button).setAttribute("aria-pressed",String(button===condition));
  for(const [id,value] of Object.entries(choices))$(id).setAttribute("aria-pressed",String(value===mask));
  corners.forEach((id,i)=>{
    const active=Boolean(mask&(1<<i));
    $(id).setAttribute("aria-pressed",String(active));
    $(id).disabled=active&&n===1;
  });
  text("condition","19S · "+labels[condition]);
  text("nCorners",n+" of 4");
  text("budget","Up to "+(9*n)+" values");
  text("active",pretty(mask));
  text("label",fixed?"Prespecified proposal":"Exploratory comparison");
  text("status",selected.gate?"Meets both timing limits":"Misses timing target");
  $("status").className=timing(selected.gate);
  text("values",fmt(selected.mean_values,2));
  text("fullCount",fmt(full.mean_values,2));
  $("late").innerHTML=signed(selected.lost_s)+"<small> s</small>";
  $("late").className=timing(selected.gate);
  text("fullWait",fmt(full.mean_wait)+" s");
  const upperOK=selected.hi<2, tailOK=selected.p95<=5;
  text("mean",fmt(selected.hi)+" s");
  text("tail",selected.p95+" s");
  $("mean").className=timing(upperOK);
  $("tail").className=timing(tailOK);
  // Keep a common zero-based axis across all three panels for the chosen set.
  const maximum=Math.max(5,...Object.values(panels).map(p=>Math.max(p[key(mask)].hi,p[key(mask)].p95)));
  const step=Math.ceil((maximum+0.1)/3);
  gauge("mMean",selected.hi,2,upperOK,3*step);
  gauge("mTail",selected.p95,5,tailOK,3*step);
  $("scale").innerHTML=[0,1,2,3].map(j=>"<span>"+step*j+" s</span>").join("");
  text("tails",selected.same+" of "+selected.n+" waits matched. "+(selected.over5||"None")+" exceeded 5 s extra. Worst delay was "+selected.worst+" s.");
  const reduction=100*(1-selected.mean_values/full.mean_values);
  const all=data[key(15)];
  const diff=selected.mean_wait-all.mean_wait;
  const gap=mask===15?"":
    " Switching to "+pretty(mask)+(diff>0?" increased":" decreased")+" that wait by "+fmt(Math.abs(diff))+" s.";
  $("scheduleCost").innerHTML="<strong>"+fmt(reduction,2)+"% fewer values than full 1 Hz reporting.</strong> "+
    "All four on this schedule averaged "+fmt(all.mean_values,2)+" values and added "+fmt(all.lost_s)+" s over the pooled wait."+gap;
  alternatives(data,selected);
  costs(data,selected);
  context(data);
  text("announce",pretty(mask)+", "+labels[condition]+". "+fmt(selected.mean_values,2)+" reported values, mean extra wait "+fmt(selected.lost_s)+" seconds. "+$("status").textContent+".");
}
render();
</script>
</body></html>
'''


def main():
    parser = ArgumentParser(description="Rebuild the archived Study 19S channel explorer.")
    parser.add_argument("--study", type=Path, help="Parent of regular1, regular3 and novel1")
    parser.add_argument("--out", type=Path, default=HERE / "index.html")
    args = parser.parse_args()
    study = args.study
    if study is None:
        options = (HERE / "study", HERE / "protocol" / "study", HERE / "evidence",
                   HERE.parent.parent / "channels19" / "study")
        study = next((p for p in options if (p / "regular1/outcomes.csv").is_file()), None)
        if study is None:
            parser.error("Use --study to locate the six Study 19S tables")
    payload = render(study).encode("utf-8")
    args.out.write_bytes(payload)
    print("Verified six 19S tables and all 45 scheduled comparisons.")
    print(sha256(payload).hexdigest(), args.out)


if __name__ == "__main__":
    main()
