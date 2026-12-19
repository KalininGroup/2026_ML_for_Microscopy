"""Build the offline Study 20F replay from the frozen counters.

Run python3 -IBS generate.py --study /path/to/study. Inputs are data.npz,
summary.json and outcomes.csv only. The NPZ reader opens just the archived
first-warning seconds and the contact/loss column labels. It never loads the
temperature traces, solver inputs or bootstrap weights.

The HTML stores cumulative counts by condition and location, not individual
measurements or predictions. The primary interval is copied from summary.json.
No model runs, new draws, fitting or resampling take place here.
"""
from argparse import ArgumentParser
import ast
from collections import Counter
import csv
import hashlib
from itertools import accumulate
import json
from math import isclose, prod
from pathlib import Path
import struct
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
COMPLETE = "96b5daf500397acdc2f34e340a662fd5907cbf3982391ce1300ff29e52ecf25f"
SOURCE = {
    "summary.json": "0643c288e2afbe2d90b3fe74276b822b2e53f79214cd76b26a9a7d4cf17cfe11",
    "outcomes.csv": "b6997f25f8c4196e94d90f18f765234d1bc0edcf1d571ff76aba8804bd27072b",
    "data.npz": "9aea688b40ec4506294871011b0ad2f49073a8eb24c5347f5defda40024e51f5",
}
SITES = {0: "SW", 8: "SE", 27: "NW", 35: "NE"}
LOSSES = (10, 25, 50)
RULES = ("point", "common", "signed")
BOUNDS = (1, 3)
N = 256


def require(test, description):
    if not test:
        raise ValueError("Study 20F archive mismatch: " + description)


def unpack(archive, member, shape, dtype):
    """Read these three little-endian numeric arrays without numpy or pickle."""
    data = archive.read(member + ".npy")
    require(data[:8] == b"\x93NUMPY\x01\x00", member)
    offset = 10 + int.from_bytes(data[8:10], "little")
    meta = ast.literal_eval(data[10:offset].decode("ascii"))
    require(meta == {"shape": shape, "descr": dtype, "fortran_order": False}, member)
    return struct.unpack_from(f"<{prod(shape)}" + {"<i8": "q", "<f8": "d"}[dtype],
                              data, offset)


def read(study):
    for name, digest in SOURCE.items():
        require(hashlib.sha256((study / name).read_bytes()).hexdigest() == digest, name)
    info = json.loads((study / "summary.json").read_text(encoding="utf-8"))
    with (study / "outcomes.csv").open(encoding="utf-8", newline="") as file:
        table = {(int(r["error_mK"]), round(100*float(r["loss"])), r["method"]): r
                 for r in csv.DictReader(file)}
    require(len(table) == 24 and info["n"] == N and info["all_healthy_flags"] == 0,
            "outcome counts")
    with ZipFile(study / "data.npz") as archive:
        warnings = unpack(archive, "outputs", (2, N, 13, 3), "<i8")
        contact = unpack(archive, "contact", (13,), "<i8")
        loss = unpack(archive, "loss", (13,), "<f8")
    columns = [(-1, 0)] + [(c, pct) for c in SITES for pct in LOSSES]
    require(tuple(c for c, pct in columns) == contact, "contact order")
    require(tuple(pct/100 for c, pct in columns) == loss, "loss order")
    require(min(warnings) >= 1 and max(warnings) == 21, "warning sentinel")
    require(all(k <= j <= i for i, j, k in zip(warnings[::3], warnings[1::3], warnings[2::3])),
            "nested warning times")

    def first(bound, holder, col, rule):
        return warnings[((BOUNDS.index(bound) * N + holder) * 13 + col)*3 + RULES.index(rule)]

    def cumulative(bound, col, rule):
        # The 21 sentinel is never counted as an alert through second 20.
        counts = Counter(first(bound, holder, col, rule) for holder in range(N))
        return list(accumulate(counts[t] for t in range(1, 21)))

    panels = {}
    for b in BOUNDS:
        panels[b] = {}
        for rule in RULES:
            healthy = table[b, 0, rule]
            require(sum(cumulative(b, 0, rule)) == int(healthy["by20"]) == 0
                    and int(healthy["episodes"]) == N, "healthy panel")
        for pct in LOSSES:
            data = {site: {r: cumulative(b, columns.index((node, pct)), r) for r in RULES}
                    for node, site in SITES.items()}
            aggregate = {}
            for rule in RULES:
                totals = [sum(data[site][rule][j] for site in data) for j in range(20)]
                row = table[b, pct, rule]
                require(int(row["episodes"]) == 4*N and int(row["n"]) == N, "group count")
                require(all(int(row["by"+str(t)]) == totals[t-1] for t in (1, 5, 20)),
                        f"{b} mK / {pct}% / {rule}")
                require(int(row["miss"]) == 4*N - totals[-1], "miss count")
                # Sum of unflagged prefixes gives the mean with misses charged 20 s.
                average = (4*N + sum(4*N - x for x in totals[:-1])) / (4*N)
                require(isclose(average, float(row["seconds_censored_20"])), "censored delay")
                aggregate[rule] = totals
            data["all"] = aggregate
            panels[b][pct] = data
    primary = info["primary"]
    q = panels[3][25]["all"]
    require([panels[3][25][s]["signed"][4] for s in SITES.values()] == [243, 214, 212, 151],
            "audited corner mapping")
    require([q[r][4] for r in RULES] == [540, 690, 820], "primary comparison")
    require(primary["loss"] == .25 and primary["error_mK"] == 3 and primary["vs"] == "common"
            and primary["gain"] == (q["signed"][4] - q["common"][4]) / (4*N)
            and primary["lo"] > .10 and info["pass_gate"], "primary result")
    return {
        "counts": panels, "n": N, "primary": primary,
        "healthyUpper": info["upper95_if_zero"],
        "mean": {r: float(table[3, 25, r]["seconds_censored_20"]) for r in RULES},
    }


def main():
    parser = ArgumentParser(description="Rebuild the 20F offline AFM contact replay")
    parser.add_argument("--study", type=Path, help="Archived Study 20F folder")
    parser.add_argument("--out", type=Path, default=HERE / "index.html")
    args = parser.parse_args()
    study = args.study
    if study is None:
        choices = (HERE / "study", HERE / "protocol" / "study", HERE / "evidence",
                   HERE.parent.parent / "rampcheck20" / "study")
        study = next((p for p in choices if (p / "data.npz").exists()), None)
        if study is None:
            parser.error("Use --study to locate the three original result files")
    data = json.dumps(read(study), separators=(",", ":"), allow_nan=False)
    document = HTML.replace("@@COUNTS@@", data).replace("@@COMPLETE@@", COMPLETE)
    args.out.write_bytes(document.encode("utf-8"))
    print("Verified contact and loss order, 24 outcome rows and the signed comparison.")
    print(hashlib.sha256(document.encode("utf-8")).hexdigest(), args.out)


HTML = r'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>The first 20 seconds · AFM contact replay</title>
<style>
:root{--paper:#f7f6ef;--white:#fffefa;--ink:#112e32;--dim:#486368;--teal:#006c62;--ox:#a33f17;--blue:#3b577c;--pale:#d8e8df;--rule:#c8d6ce;--dark:#102c31;--mint:#adf0d8;--light:#c1dbd6;--orange:#ffb480;--sans:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
*{box-sizing:border-box}
body,button,input{color:var(--ink);font:16px/1.46 var(--sans);font-variant-numeric:tabular-nums}
body{margin:0;background:var(--paper)}
main{max-width:1320px;margin:auto;padding:0 40px 22px}
header,nav,.brand,.controls,.tabs,.top,.time,.row,.marker{display:flex;align-items:center;gap:10px}
header,.controls,.top,.row{justify-content:space-between}
header{padding:14px 0;border-bottom:1px solid var(--rule)}
nav{gap:18px}
a,.link{font-weight:610;text-underline-offset:.2em;color:var(--teal)}
nav a{font-size:14px;text-decoration:none}
a:hover,.link:hover{color:var(--ox);text-decoration:underline}
.brand,.eyebrow{font:650 12px/1.4 ui-monospace,"Courier New",monospace;letter-spacing:.085em;text-transform:uppercase;color:var(--teal)}
h1,h2,h3,p,figure{margin:0}
h1,h2{font:400 clamp(36px,4.1vw,56px)/1.08 Georgia,serif;letter-spacing:-.036em}
h1{margin:20px 0 10px}
h1 em{color:var(--teal)}
h2{font-size:clamp(28px,2.8vw,36px);margin:7px 0 13px}
h3{font-size:18px;line-height:1.3}
.deck{font-size:17px;line-height:1.46;color:var(--dim);max-width:1050px}
button{cursor:pointer;min-height:39px;font-size:14px;font-weight:605;border:1px solid #aabdb5;background:var(--white);border-radius:6px;padding:7px 13px}
button[aria-pressed=true],.lead{background:var(--teal);border-color:var(--teal);color:white}
button:hover{box-shadow:0 0 0 2px rgba(0,108,98,.24)}
button:focus-visible,input:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid #c76b27;outline-offset:3px}
.controls{gap:12px 18px;flex-wrap:wrap;margin:17px 0 16px}
.tabs{gap:7px;flex-wrap:wrap}
.tabs strong{font-size:14px;padding-right:4px;white-space:nowrap}
#reset{color:var(--teal)}
.sr{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden;white-space:nowrap}
.lab{display:grid;grid-template-columns:46fr 54fr;background:var(--white);border-radius:14px;overflow:hidden;border:1px solid #baccc4}
.lab>section{min-width:0;padding:21px 24px;display:flex;flex-direction:column}
.dark{background:var(--dark);color:#effbf8}
.dark .eyebrow{color:var(--light)}
.dark button{color:var(--light);background:transparent;border-color:#557575;font-size:13px}
.dark button:hover{box-shadow:0 0 0 2px #8edfd944}
.dark button:focus-visible{outline-color:var(--orange)}
.dark button[aria-pressed=true]{color:var(--ink);background:var(--mint);border-color:var(--mint)}
#all{min-height:33px;padding:5px 11px}
#all[aria-pressed=false]{color:white}
.scene{position:relative;width:min(100%,560px);margin:auto;aspect-ratio:540/324}
.scene svg{display:block;width:100%;height:100%}
.corner{position:absolute;width:20%;padding:5px 3px;display:flex;flex-direction:column;align-items:center;justify-content:center;line-height:1.15;gap:4px;min-height:57px}
.dark button.corner[aria-pressed=false]{background:var(--dark)}
.corner .name{font:650 12px/1.1 ui-monospace,monospace;letter-spacing:.07em}
.corner strong{font-size:clamp(19px,2.1vw,26px);font-weight:630;letter-spacing:-.035em;color:#eafff9}
.corner[aria-pressed=true] strong{color:var(--dark)}
.corner sup{font:500 12px var(--sans);vertical-align:baseline;opacity:.85;letter-spacing:0}
#NW,#SW{left:0}#NE,#SE{right:0}#NW,#NE{top:6%}#SW,#SE{bottom:6%}
.therm{color:#92e7d0}
.therm.selected{color:var(--orange)}
.therm .pulse{display:none}
.therm.selected .pulse{display:block}
.mapnote{font-size:14px;line-height:1.42;color:var(--light);border-top:1px solid #4a6266;padding-top:13px}
.mapnote strong{color:#effbf8}
.chart .top{flex-wrap:wrap;gap:5px}
.chart .top h3{font-size:19px}
#group{font-size:14px;color:var(--dim)}
.counts{display:grid;grid-template-columns:repeat(3,1fr);margin:15px 0 2px;gap:12px}
.count{min-width:0}
.count b{font-size:clamp(32px,3.4vw,45px);line-height:1.05;letter-spacing:-.05em;font-weight:620}
.marker{font-size:14px;font-weight:600;line-height:1.22;gap:7px;margin-bottom:4px}
.marker:before{width:20px;display:block;content:"";height:0;border-top:3px solid}
.signed{color:var(--teal)}
.common{color:var(--blue)}
.point{color:var(--ox)}
.common .marker:before{border-top-style:dashed}
.point .marker:before{border-top-style:dotted}
#plot{display:block;width:100%;height:clamp(170px,23vh,215px);cursor:crosshair;touch-action:pan-y;overflow:visible;user-select:none;margin:6px 0 0}
.axis{font-size:12.5px;text-align:center;color:var(--dim);margin:0 0 6px}
#clock{font-weight:700;color:var(--teal)}
.time{margin-top:auto;gap:8px}
.time button{padding:7px 10px;white-space:nowrap;font-size:13px;min-height:35px}
#play{min-width:85px;display:flex;gap:7px;align-items:center;justify-content:center}
#time{min-width:0;flex:1;accent-color:var(--teal);height:36px;cursor:pointer}
#thisTick{font-size:14px;line-height:1.36;margin-top:9px;color:var(--dim)}
#thisTick strong{color:var(--ink)}
.findings,.explain{display:grid;grid-template-columns:1fr 1fr;gap:32px}
.findings{padding:21px 0}
.findings p,.explain p,details p{font-size:15px;color:var(--dim);line-height:1.48}
.findings strong,.explain strong{color:var(--ink)}
.explain strong.signed{color:var(--teal)}
.explain strong.common{color:var(--blue)}
.explain strong.point{color:var(--ox)}
.findings h3{font-size:19px;margin:0 0 6px}
.findings h3.good{color:var(--teal)}
.findings h3.caution{color:var(--ox)}
.explain{grid-template-columns:1.07fr 1fr;gap:38px;border-top:1px solid var(--rule);padding:25px 0 20px}
.explain p{margin:9px 0}
.summary{align-self:start;padding:18px 21px;background:#e7eee6;border-radius:12px;border:1px solid var(--rule)}
.summary h2{font-size:31px}
.summary .row{border-top:1px solid #b6cac1;padding:10px 0;font-size:15px}
.summary .row b{white-space:nowrap;color:var(--teal)}
button.link{background:none;border:none;min-height:0;font-size:inherit;font-weight:600;padding:0;text-decoration:underline;text-align:left}
details{margin-top:14px}
details p{max-width:1020px;margin-top:10px;font-size:14px}
summary{cursor:pointer;color:var(--teal);font-size:14px;font-weight:610}
footer{font-size:13px;color:var(--dim);border-top:1px solid var(--rule);padding-top:16px}
code{font-size:12px;overflow-wrap:anywhere}
@media(min-width:931px) and (max-height:800px){
header{padding-block:10px}
h1{margin-block:13px 6px;font-size:46px}
.controls{margin-block:11px}
.lab>section{padding-block:15px}
.scene{max-width:450px}
.findings{padding-block:15px}
}
@media(max-width:1100px){
main{padding-inline:24px}
.lab>section{padding:18px}
.marker,#group,.mapnote,#thisTick{font-size:13px}
.corner{width:21%}
#play{min-width:73px}
}
@media(max-width:930px){
main{max-width:790px}
.lab,.explain{grid-template-columns:1fr}
.scene{width:min(100%,500px);margin:4px auto}
.deck{font-size:16px}
.tabs strong{font-size:13px}
.lab>section{padding:18px 22px}
.corner strong{font-size:22px}
#plot{height:205px}
.controls{gap:10px}
.controls button{padding-inline:10px}
}
@media(max-width:720px){
main{padding-inline:15px}
header{padding:11px 0}
.brand{font-size:10px;gap:6px}
.brand svg{width:27px;height:22px}
nav a{font-size:12px}
nav a:not(:first-child){display:none}
h1{font-size:clamp(21px,6.35vw,38px);margin:14px 0 8px}
.deck{font-size:14px;line-height:1.4}
.controls{margin-block:11px;gap:5px 10px;display:grid;grid-template-columns:1.14fr 1fr}
.tabs{gap:5px}
.tabs strong{min-width:100%;font-size:12px;line-height:1.2;padding-right:0}
.controls button{padding:5px 10px;min-height:33px;font-size:12px}
#reset{grid-column:1/-1;justify-self:start;border:0;padding:0;min-height:24px;background:none;text-decoration:underline;text-underline-offset:.2em}
.lab>section{padding:14px}
.eyebrow{font-size:10.5px}
.scene{width:min(100%,410px);margin:5px auto}
.corner{min-height:42px;width:21%;gap:1px}
.corner strong{font-size:18px}
.corner sup{font-size:10px}
.corner .name{font-size:11px}
.dark button{padding:4px 3px}
.mapnote{padding-top:9px;font-size:12px}
.chart .top h3{font-size:16px}
.chart .top{order:-3}
#group{font-size:12px}
.counts{grid-template-columns:.92fr 1.17fr 1fr;margin-top:11px;gap:5px;order:-2}
.count b{font-size:28px}
.marker{font-size:12px;gap:5px}
.marker:before{width:15px}
#plot{height:155px}
.axis{font-size:11.5px;margin-bottom:4px}
.time{gap:5px;order:-1;margin:6px 0 2px}
.time button{font-size:12px;padding:5px 8px}
#play{min-width:69px}
#thisTick{font-size:13px}
.findings,.explain{grid-template-columns:1fr;gap:17px;padding:16px 0}
.findings h3{font-size:17px}
.findings p,.explain p,.summary .row{font-size:14px}
h2,.summary h2{font-size:26px;margin-bottom:10px}
.summary{padding:15px}
}
@media(max-width:365px){
main{padding-inline:10px}
.brand{font-size:9px}
.controls button{padding-inline:7px}
.lab>section{padding:12px}
.corner strong{font-size:17px}
#plot{height:140px}
.marker{font-size:11px;gap:3px}
.marker:before{width:10px}
}
</style></head>
<body><main>
<header>
 <div class="brand"><svg width="34" height="28" viewBox="0 0 34 28" aria-hidden="true"><path d="M1 23h32M3 22 14 5l8 12M17 23 29 6" fill="none" stroke="#173f3c" stroke-width="1.8"/><circle fill="#008675" cx="29" cy="6" r="3.8"/></svg>AFM &nbsp; / &nbsp; Thermal drift &nbsp; 2.10</div>
 <nav><a href="../index.html">← Overview</a><a href="#evidence">Evidence</a><a href="#method">How it works</a></nav>
</header>
<h1>How early can we <em>flag a change?</em></h1>
<p class="deck">One heater contact weakens on a simulated AFM holder. The heater command rises at 0.5 K/s from a cold start. Can four thermometers warn the operator within 20 seconds?</p>
<noscript>This local replay needs JavaScript to display the archived warning counts.</noscript>
<div class="controls">
 <div class="tabs" role="group" aria-label="Simulated loss at one heater contact">
  <strong>Contact loss</strong>
  <button id="loss10" aria-pressed="false">10%</button>
  <button id="loss25" aria-pressed="true">25%</button>
  <button id="loss50" aria-pressed="false">50%</button>
 </div>
 <div class="tabs" role="group" aria-label="Absolute error bound after removing the cold baseline">
  <strong title="Absolute error bound on temperature rise from the cold baseline">Rise error bound</strong>
  <button id="bound1" aria-pressed="false">1 mK</button>
  <button id="bound3" aria-pressed="true">3 mK</button>
 </div>
 <button id="reset">Reset to the five-second test</button>
</div>
<div class="lab">
 <section class="dark" aria-label="Illustration of the holder and its four corner sensors">
  <div class="top">
   <div class="eyebrow">Signed alerts · <span id="mapClock">by 5 s</span></div>
   <button id="all" aria-pressed="true">All corners</button>
  </div>
  <div class="scene" role="group" aria-label="Holder schematic from above. Filter by the corner weakened in the simulation.">
   <svg viewBox="0 0 540 324" aria-hidden="true">
    <defs>
     <linearGradient id="base" x2=".85" y2="1">
      <stop stop-color="#59797b"/><stop offset=".4" stop-color="#35575c"/><stop offset="1" stop-color="#19383f"/>
     </linearGradient>
     <linearGradient id="plate" x2=".3" y2="1">
      <stop stop-color="#24565b"/><stop offset=".5" stop-color="#20494d"/><stop offset="1" stop-color="#153c42"/>
     </linearGradient>
     <linearGradient id="metal">
      <stop stop-color="#566d74"/><stop offset=".12" stop-color="#a0b2b2"/><stop offset=".25" stop-color="#e2e6dc"/>
      <stop offset=".63" stop-color="#95a6a4"/><stop offset=".87" stop-color="#596e71"/><stop offset="1" stop-color="#c4d3cc"/>
     </linearGradient>
     <linearGradient id="chip" x2="1" y2=".8">
      <stop stop-color="#3b6871"/><stop offset=".6" stop-color="#243e50"/><stop offset="1" stop-color="#395461"/>
     </linearGradient>
     <linearGradient id="bronze" x2=".8" y2=".55">
      <stop stop-color="#d68e49"/><stop offset=".35" stop-color="#fbd998"/><stop offset=".75" stop-color="#eab677"/><stop offset="1" stop-color="#995b35"/>
     </linearGradient>
     <pattern id="wafer" width="11" height="11" patternUnits="userSpaceOnUse">
      <path d="M11 0H0V11" stroke="#8dadaf" fill="none" opacity=".29"/>
     </pattern>
     <g id="bolt"><circle r="6.5" fill="#0c2c34" stroke="#91a5a4"/><circle r="4.1" fill="url(#metal)"/><path d="M-2.3 2.3 2.3-2.3" stroke="#29464a" stroke-width="1.6"/></g>
     <g id="pad"><rect x="-24" y="-24" width="48" height="48" rx="11" fill="#121f24" stroke="#72918f"/>
      <path stroke="url(#bronze)" stroke-width="3" d="M-17 -17H17V17H-17Z" fill="none"/>
     </g>
    </defs>
    <!-- Instrument details are schematic. Sensor centers are the four specified corners. -->
    <path d="M129 52H411L438 79V253L411 280H129L102 253V79Z" fill="#081e24" opacity=".7" transform="translate(2 8)"/>
    <path d="M129 44H411L438 71V245L411 272H129L102 245V71Z" fill="url(#base)" stroke="#82a3a3" stroke-width="2"/>
    <path d="M134 55H406L427 76V240L406 261H134L113 240V76Z" fill="url(#plate)" stroke="#09262b" stroke-width="2"/>
    <path d="M168 72H372M168 244H372M132 111V205M408 111V205" fill="none" stroke="#94afae" opacity=".5"/>
    <g fill="none" stroke="#bb8959" stroke-width="2.2">
     <path d="M139 79H177L196 98H344L363 79H401"/>
     <path d="M139 237H177L196 218H344L363 237H401"/>
     <path d="M140 79V108L163 131V185L140 208V237"/>
     <path d="M400 79V108L377 131V185L400 208V237"/>
    </g>
    <g stroke="#7f9c9d" fill="#173b42">
     <circle cx="270" cy="160" r="92"/><circle cx="270" cy="160" r="87" fill="#183137"/>
     <circle cx="270" cy="160" r="75" fill="url(#base)"/>
     <circle cx="270" cy="160" r="64" fill="#1b343d" stroke="#a8bbb6"/>
    </g>
    <path d="M222 119H318V209H222Z" fill="#071c25" transform="translate(4 4)"/>
    <path d="M222 119H318V209H222Z" fill="url(#chip)" stroke="#97b0b0" stroke-width="1.7"/>
    <path d="M224 121H316V207H224Z" fill="url(#wafer)"/>
    <use href="#bolt" x="189" y="156"/><use href="#bolt" x="351" y="156"/>
    <use href="#bolt" x="179" y="86"/><use href="#bolt" x="361" y="86"/>
    <use href="#bolt" x="179" y="230"/><use href="#bolt" x="361" y="230"/>
    <path d="M239 16H301V83L289 112L280 163L269 180L262 171L252 117L239 94Z" fill="#071d22" opacity=".6" transform="translate(7 6)"/>
    <path d="M232 20H308V73L295 99H245L232 73Z" fill="url(#metal)" stroke="#061c24" stroke-width="2"/>
    <path d="M231 18H309V30H231ZM231 62H309V70H231Z" fill="#506366" stroke="#9fb0ad"/>
    <path d="M244 99H296L287 118H253Z" fill="#b7824d" stroke="#794622"/>
    <path d="M255 112H285L280 160L270 176L260 160Z" fill="url(#bronze)" stroke="#714325"/>
    <path d="M260 117H280L275 157L270 166L266 157Z" fill="none" stroke="#ffebbf" stroke-width="1.3"/>
    <circle cx="270" cy="174" r="3.4" fill="#fff5d9"/>
    <g stroke="#b2cbc8" stroke-width="1.4" fill="none" opacity=".75">
     <path d="M105 47H119L140 79M435 47H421L400 79M105 277H112L140 237M435 277H428L400 237"/>
     <path d="M270 176L287 193L338 193L364 174H451" stroke-dasharray="3 3"/>
    </g>
    <text x="456" y="179" font-size="16" fill="#d8e8df">Tip</text>
    <g><use href="#pad" x="140" y="79"/><use href="#pad" x="400" y="79"/><use href="#pad" x="140" y="237"/><use href="#pad" x="400" y="237"/></g>
    <g transform="translate(140 79)" id="sensorNW" class="therm">
       <circle r="22" fill="#0c252a" opacity=".4"/>
       <circle r="17" fill="#102c31" stroke="currentColor" stroke-width="2.5"/>
       <circle r="10" fill="none" stroke="currentColor" stroke-width="1.2"/>
       <circle r="5.5" fill="currentColor"/>
       <circle class="pulse" r="24" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="4 4"/>
      </g>
    <g transform="translate(400 79)" id="sensorNE" class="therm">
       <circle r="22" fill="#0c252a" opacity=".4"/>
       <circle r="17" fill="#102c31" stroke="currentColor" stroke-width="2.5"/>
       <circle r="10" fill="none" stroke="currentColor" stroke-width="1.2"/>
       <circle r="5.5" fill="currentColor"/>
       <circle class="pulse" r="24" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="4 4"/>
      </g>
    <g transform="translate(140 237)" id="sensorSW" class="therm">
       <circle r="22" fill="#0c252a" opacity=".4"/>
       <circle r="17" fill="#102c31" stroke="currentColor" stroke-width="2.5"/>
       <circle r="10" fill="none" stroke="currentColor" stroke-width="1.2"/>
       <circle r="5.5" fill="currentColor"/>
       <circle class="pulse" r="24" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="4 4"/>
      </g>
    <g transform="translate(400 237)" id="sensorSE" class="therm">
       <circle r="22" fill="#0c252a" opacity=".4"/>
       <circle r="17" fill="#102c31" stroke="currentColor" stroke-width="2.5"/>
       <circle r="10" fill="none" stroke="currentColor" stroke-width="1.2"/>
       <circle r="5.5" fill="currentColor"/>
       <circle class="pulse" r="24" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="4 4"/>
      </g>
    <text x="270" y="309" text-anchor="middle" letter-spacing="1.4" font-size="13" fill="#b7d3d0">RINGS · CORNER THERMOMETERS</text>
   </svg>
   <button class="corner" id="NW" aria-pressed="false" aria-label="Northwest contact"><span class="name">NW</span><span><strong></strong><sup>/256</sup></span></button>
   <button class="corner" id="NE" aria-pressed="false" aria-label="Northeast contact"><span class="name">NE</span><span><strong></strong><sup>/256</sup></span></button>
   <button class="corner" id="SW" aria-pressed="false" aria-label="Southwest contact"><span class="name">SW</span><span><strong></strong><sup>/256</sup></span></button>
   <button class="corner" id="SE" aria-pressed="false" aria-label="Southeast contact"><span class="name">SE</span><span><strong></strong><sup>/256</sup></span></button>
  </div>
  <p class="mapnote"><strong>Select a corner on the schematic.</strong> Its count shows warnings in 256 simulations with only that contact weakened. The detector never sees which corner changed or by how much.</p>
 </section>
 <section class="chart" aria-label="Cumulative first warnings by time">
  <div class="top"><h3>Alerts by <span id="clock">5 s</span></h3><span id="group"></span></div>
  <div class="counts">
   <div class="count signed"><div class="marker">Signed</div><b id="signed"></b></div>
   <div class="count common"><div class="marker">Common rate</div><b id="common"></b></div>
   <div class="count point"><div class="marker">Pointwise</div><b id="point"></b></div>
  </div>
  <svg id="plot" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Cumulative number of alerts across 20 seconds" aria-describedby="chartInfo"></svg>
  <p class="axis" id="chartInfo">Seconds from cold start · Faint lines show the later replay.</p>
  <div class="time">
   <button class="lead" id="play" title="Replay from second one"><svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><path id="playIcon" d="M2 1L13 7L2 13Z"/></svg><span>Replay</span></button>
   <input type="range" min="1" max="20" value="5" step="1" id="time" aria-label="Seconds from cold start">
   <button id="five" aria-pressed="true">5 s</button>
   <button id="twenty" aria-pressed="false">20 s</button>
  </div>
  <p id="thisTick"></p>
  <div class="sr" id="spoken" aria-live="polite" role="status"></div>
 </section>
</div>
<section class="findings" id="evidence" aria-label="Study 20F primary comparison and healthy controls">
 <div>
  <h3 class="good">Registered test · <span id="gain">+12.7</span> percentage points</h3>
  <p id="comparison"></p>
 </div>
 <div>
  <h3 class="caution">Silence does not clear the instrument</h3>
  <p>Each rule flagged <strong>0 of 256 healthy holders</strong> through 20 s at each error bound. Yet at 3 mK the signed rule missed <strong>657 of 1,024</strong> cases with 10% contact loss. <button id="weak" class="link">See the missed changes</button>.</p>
 </div>
</section>
<section class="explain" id="method">
 <div>
  <div class="eyebrow">From a temperature rise to a warning</div>
  <h2>What can the readings rule out?</h2>
  <p>Weakening a contact changes both heat input and heat loss. An operator can pause for inspection when the readings contradict the calibrated response.</p>
  <p><strong class="point">Pointwise.</strong> Test each temperature rise against its allowed range. A single out-of-range reading can trigger an alert.</p>
  <p><strong class="common">Common rate.</strong> The same thermal rate must explain every reading so far. Warn if the allowed ranges have no rate in common.</p>
  <p><strong class="signed">Signed contrasts.</strong> Compare weighted differences across sensors and time. Shared variation can cancel, exposing a pattern that no allowed combination can produce. This rule keeps every common-rate alert.</p>
 </div>
 <aside class="summary">
  <div class="eyebrow">Same measurements · Same 20 s record</div>
  <h2>Earlier warnings from the same readings</h2>
  <p>At 25% loss and a 3 mK bound, these were the mean warning times across all four locations. Each miss counts as 20 s.</p>
  <div class="row"><span>Signed contrasts</span><b id="signedTime"></b></div>
  <div class="row"><span>Common rate</span><b id="commonTime"></b></div>
  <div class="row"><span>Pointwise</span><b id="pointTime"></b></div>
  <p>Every rule received the same four simultaneous readings once per second. Earlier warnings do not establish time saved on hardware, safer restarts or recovered scans.</p>
  <p><button class="link" id="strong">Try a 50% loss.</button> The common-rate rule already found every changed case by second five at either error bound.</p>
 </aside>
</section>
<footer>Offline simulation · Study 20F · Counts from archived first-warning times
 <details><summary>Scope, uncertainty and source records</summary>
  <p>The 256 holders are the independent units. Each contributes four alternative contact changes at each loss, giving 1,024 changed cases per setting. A location filter selects 256 of those cases. Both error bounds reuse the same holders. The registered five-second comparison pools the four locations at 25% loss and 3 mK.</p>
  <p id="paired"></p>
  <p>The error allowance bounds temperature rise after subtracting the cold baseline. The input gains and common thermal rate stay fixed through each record, within 5% of nominal. The graph, lags, cold start and ramp must match the assumed model. The contrast library covers candidate sites and losses without revealing the actual one.</p>
  <p>Incorrect lags, an unexpected starting temperature, other model changes or excessive readout error can also trigger a warning. An alert does not identify the faulty contact. A quiet result only means this check found no contradiction.</p>
  <p>The holder drawing shows sensor positions schematically. Its colors identify a selected simulation group. Counts come from the first-warning seconds in outputs, indexed by contact and loss in data.npz. The page uses no simulated temperature traces. The generator checks the counters against outcomes.csv and uses the stored interval in summary.json. Completion manifest SHA-256 <code>@@COMPLETE@@</code>.</p>
 </details>
</footer>
</main>
<script>
"use strict";
// Stored cumulative first-alert counts, indexed by second minus one.
// The four labeled contacts are repeated alternatives on the same holders.
const data=@@COUNTS@@;
const $=name=>document.getElementById(name);
const txt=(name,text)=>$(name).textContent=text;
const num=n=>n.toLocaleString("en-US");
const rules=["signed","common","point"];
const sites=["SW","SE","NW","NE"];
const colors={signed:"#006c62",common:"#3b577c",point:"#a33f17"};
const plot=$("plot");
let bound=3,loss=25,site="all",second=5,timer=0,paused=false;
let left=0,step=1;
function primary(){
 const p=data.primary, test=data.counts[3][25].all;
 txt("gain","+"+(p.gain*100).toFixed(1));
 $("comparison").innerHTML="By <strong>5 s</strong> with 25% loss and a 3 mK bound, signed contrasts flagged <strong>"+test.signed[4]+" of 1,024</strong> changed cases versus <strong>"+test.common[4]+"</strong> for common rate. The paired 95% interval was "+(100*p.lo).toFixed(3)+"–"+(100*p.hi).toFixed(3)+" percentage points, resampling 256 holders.";
 for(const key of rules)txt(key+"Time",data.mean[key].toFixed(2)+" s");
 txt("paired","The archived 95% interval resampled whole holders, preserving all four alternatives. Its lower endpoint exceeded the required 10 percentage points. Signed contrasts flagged more changed cases on "+p.better+" holders and tied on "+p.tied+". They retain common-rate warnings by construction. With no healthy alerts in 256 holders, the one-sided 95% upper limit is "+(data.healthyUpper*100).toFixed(4)+"% for a given rule and error allowance under the simulated distribution.");
}
function graph(){
 const w=plot.clientWidth,h=plot.clientHeight;
 if(w<100||h<70)return;
 const values=data.counts[bound][loss][site],n=site==="all"?4*data.n:data.n;
 const compact=w<410;
 left=n>300?43:33;
 const end=w-13,bottom=h-25,top=12;
 step=(end-left)/19;
 const x=t=>left+(t-1)*step;
 const y=count=>bottom-(bottom-top)*count/n;
 const cursor=x(second);
 const px=compact?11:12.5;
 let html="";
 function add(tag,attrs,inside=""){
  html+="<"+tag+" "+Object.entries(attrs).map(([k,v])=>k+'="'+v+'"').join(" ")+">"+inside+"</"+tag+">";
 }
 function label(xp,yp,text,anchor,active=false){
  add("text",{x:xp,y:yp,"text-anchor":anchor,"font-size":px,fill:active?"#006c62":"#486368","font-weight":active?720:450},text);
 }
 for(const f of [0,.25,.5,.75,1]){
  const yy=y(f*n);
  add("line",{x1:left,x2:end,y1:yy,y2:yy,stroke:f===0?"#a2b7b1":"#dbe2da","stroke-width":1});
  label(left-8,yy+4,num(f*n),"end");
 }
 for(const t of [1,5,10,15,20]){
  add("line",{x1:x(t),x2:x(t),y1:top,y2:bottom,stroke:"#e5ebe3","stroke-width":1});
  if(Math.abs(x(t)-cursor)>21)label(x(t),h-6,t,"middle");
 }
 add("rect",{x:cursor-5,y:top-6,width:10,height:bottom-top+10,fill:"#d2e6da",opacity:.75});
 add("line",{x1:cursor,x2:cursor,y1:top-6,y2:bottom+4,stroke:"#49746c","stroke-width":1.3});
 label(cursor,h-6,second,"middle",true);
 // Steps jump only at observed whole seconds. No interpolated readings.
 for(const key of rules){
  const trace=values[key];
  const path=(start,finish)=>{
   let d="M"+x(start)+" "+y(trace[start-1]);
   for(let j=start+1;j<=finish;j++)d+=" H"+x(j)+" V"+y(trace[j-1]);
   return d;
  };
  const style={stroke:colors[key],"stroke-width":key==="signed"?3:2.4,
     "stroke-linejoin":"round","stroke-linecap":"round",fill:"none",
     "stroke-dasharray":key==="signed"?"none":key==="common"?"7 5":"1 5"};
  if(second<20)add("path",{d:path(second,20),...style,opacity:.28});
  if(second>1)add("path",{d:path(1,second),...style});
 }
 for(const [i,key] of rules.entries()){
  const count=values[key][second-1];
  const same=rules.slice(i+1).filter(k=>values[k][second-1]===count).length;
  add("circle",{cx:cursor,cy:y(count),r:3.9+same*2.2,fill:colors[key],stroke:"#fffefa","stroke-width":1.1});
 }
 plot.setAttribute("viewBox","0 0 "+w+" "+h);
 plot.innerHTML=html;
 plot.setAttribute("aria-label","Alerts among "+num(n)+" cases with "+loss+" percent contact loss by second "+second+". Signed "+values.signed[second-1]+", common rate "+values.common[second-1]+", pointwise "+values.point[second-1]+".");
}
function paint(){
 const groups=data.counts[bound][loss],v=groups[site];
 const total=site==="all"?4*data.n:data.n;
 const i=second-1;
 const added=v.signed[i]-(i?v.signed[i-1]:0);
 const leftOver=total-v.signed[i];
 txt("clock",second+" s");txt("mapClock","by "+second+" s");
 txt("group",(site==="all"?"All corners":site+" loss")+" · "+num(total)+" cases");
 $("time").value=second;
 $("time").setAttribute("aria-valuetext",second+" seconds from cold start");
 for(const b of [1,3])$("bound"+b).setAttribute("aria-pressed",String(b===bound));
 for(const f of [10,25,50])$("loss"+f).setAttribute("aria-pressed",String(f===loss));
 for(const c of sites){
  const count=groups[c].signed[i];
  $(c).querySelector("strong").textContent=count;
  $(c).setAttribute("aria-label",c+" contact loss. Signed warnings by second "+second+", "+count+" out of 256. Filter by this corner.");
  $(c).setAttribute("aria-pressed",String(c===site));
  $("sensor"+c).classList.toggle("selected",c===site);
 }
 $("all").setAttribute("aria-pressed",String(site==="all"));
 $("five").setAttribute("aria-pressed",String(second===5));
 $("twenty").setAttribute("aria-pressed",String(second===20));
 for(const key of rules)txt(key,num(v[key][i]));
 const extra=v.signed[i]-v.common[i];
 const vs=extra?num(extra)+" more than common rate overall.":"Tied with common rate overall.";
 $("thisTick").innerHTML="<strong>"+num(added)+" new signed alert"+(added===1?"":"s")+" at "+second+" s.</strong> "+
    vs+" "+num(leftOver)+(second===20?" missed by 20 s.":" still unflagged.");
 graph();
 if(!timer)txt("spoken",plot.getAttribute("aria-label"));
}
function stop(canResume=false){
 if(timer)clearInterval(timer);
 timer=0;paused=canResume&&second<20;
 $("playIcon").setAttribute("d","M2 1L13 7L2 13Z");
 $("play").querySelector("span").textContent=paused?"Resume":"Replay";
 $("play").title=paused?"Resume replay":"Replay from second one";
}
function go(t){
 stop();second=Math.min(20,Math.max(1,Math.round(t)));paint();
}
function example(f,t){
 bound=3;loss=f;site="all";go(t);
}
function toLab(){
 if(document.querySelector(".controls").getBoundingClientRect().top<0)
  document.querySelector(".controls").scrollIntoView({block:"start"});
}
for(const f of [10,25,50])$("loss"+f).onclick=()=>{loss=f;go(second)};
for(const b of [1,3])$("bound"+b).onclick=()=>{bound=b;go(second)};
for(const c of sites)$(c).onclick=()=>{site=c===site?"all":c;go(second)};
$("all").onclick=()=>{site="all";go(second)};
$("reset").onclick=()=>example(25,5);
$("weak").onclick=()=>{example(10,20);toLab()};
$("strong").onclick=()=>{example(50,5);toLab()};
$("five").onclick=()=>go(5);
$("twenty").onclick=()=>go(20);
$("time").oninput=e=>go(Number(e.target.value));
$("play").onclick=()=>{
 if(timer){stop(true);return}
 if(!paused)second=1;
 paused=false;
 $("playIcon").setAttribute("d","M2 1H6V13H2ZM8 1H12V13H8Z");
 $("play").querySelector("span").textContent="Pause";
 $("play").title="Pause replay";
 timer=setInterval(()=>{second++;if(second===20)stop();paint()},1000);
 paint();
};
function pointer(e){
 const i=1+Math.round((e.clientX-plot.getBoundingClientRect().left-left)/step);
 if(timer||i!==second)go(i);
}
plot.addEventListener("pointerdown",e=>{
 if(e.isPrimary&&e.button===0){plot.setPointerCapture(e.pointerId);pointer(e)}
});
plot.addEventListener("pointermove",e=>{if(plot.hasPointerCapture(e.pointerId))pointer(e)});
document.addEventListener("keydown",e=>{
 if(e.target===$("time")||e.ctrlKey||e.altKey||e.metaKey)return;
 if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();go(second+(e.key==="ArrowLeft"?-1:1))}
});
document.addEventListener("visibilitychange",()=>{if(document.hidden&&timer)stop(true)});
new ResizeObserver(graph).observe(plot);
primary();paint();
</script>
</body></html>
'''


if __name__ == "__main__":
    main()
