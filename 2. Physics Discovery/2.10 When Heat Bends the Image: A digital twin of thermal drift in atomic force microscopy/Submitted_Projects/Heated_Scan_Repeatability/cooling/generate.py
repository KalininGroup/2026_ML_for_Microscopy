"""Rebuild the offline 16C inspector with the Python standard library.

Run python3 -IBS generate.py --study /path/to/study. The seven frozen CSVs
listed below are the only inputs. No simulated draws, predictor calls, or
network requests. The default output is index.html beside this file.

The source archive's complete.sha256 fingerprint is the value of COMPLETE.
The study folder may contain just the selected CSV files for this rebuild.
"""
from argparse import ArgumentParser
import csv
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from hashlib import sha256
from io import StringIO
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPLETE = "46c6dd515b96ab3119fbc53d6671cd2cd7c647f8c7162565c66537ab998bc257"
DIGESTS = {
    "test-audit.csv": "6f4b133357ebaa6d1adb3e77b5fee57c97a3bf34cf9d260679678bed47f63316",
    "test-waits.csv": "edc971cf08e08486f3ae52a178763a81b4b65e5704a5ec21591e0530b05e6002",
    "test-outcomes.csv": "5ef2890cdfb59bcf105f869c7ef73412c643eea7d938d8a7caf8f4314cf8b062",
    "shift-audit.csv": "4e4e819b16a0f00f1e4d3971e9911f24ed38b42c9178ab784348beb4228649cd",
    "shift-waits.csv": "10222a67a3e1cdf336f3d4a0560d6f90aba66b93ae685aee66bd256c7c4c6512",
    "shift-outcomes.csv": "a81f8c40eb2544620a0a6df340899fe281adb0d1651d2db07be05641b19d9214",
    "comparison.csv": "5b9268f361a235aca722adda3441355114599f3bd9ea1aa7cd6b84f79536b834",
}
ORDER = ["four", "HF", "fixed_rate", "observer", "cap_decay_history", "cap_hybrid", "oracle"]
NOISE = ["noise_HF", "noise_fixed_rate", "noise_observer"]


def read(study, name):
    raw = (study / name).read_bytes()
    if sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(f"CSV does not match the frozen study: {name}")
    return list(csv.DictReader(StringIO(raw.decode("utf-8"), newline="")))


def check(condition, context):
    if not condition:
        raise ValueError(context)


def load(study, part, start, n):
    audit = read(study, part + "-audit.csv")
    waits = read(study, part + "-waits.csv")
    outcomes = {r["method"]: r for r in read(study, part + "-outcomes.csv")}
    check(len(audit) == len(waits) == n, "Incorrect panel length")
    digits = Decimal("0.0000001")
    rows = []
    for idx, (a, w) in enumerate(zip(audit, waits), start):
        check(int(a["i"]) == int(w["i"]) == idx, "Out of order or missing row")
        check(a["monotone"] == "1" and a["conflicts"] == "0", "Inconsistent audit")
        release, actual = int(w["observer"]), int(w["oracle"])
        check(w["observer"] == w["mechanics_floor"] == a["box"], "Mechanical limit changed")
        check(w["oracle"] == a["oracle"] and actual < release, "Inconsistent hindsight time")
        check(w["raw_decay_history"] == w["cap_decay_history"], "Decay times differ")
        # Display inequalities conservatively. Decimal rounding goes outward.
        low = Decimal(a["preceding_witness"]).quantize(digits, rounding=ROUND_FLOOR)
        high = Decimal(a["box_upper"]).quantize(digits, rounding=ROUND_CEILING)
        check(Decimal("0.99") < high < 1 < low < Decimal("1.01"), "Boundary plot range")
        if part == "test":
            rows.append([idx, int(a["duration_s"]), actual, release, int(w["four"]),
                         int(w["fixed_rate"]), int(w["cap_decay_history"]),
                         format(low, "f"), format(high, "f")])
    totals = {}
    for key in ORDER + (NOISE if part == "shift" else []):
        o = outcomes[key]
        times = [int(w[key]) for w in waits]
        early = sum(t < int(w["oracle"]) for t, w in zip(times, waits))
        charged = sum(int(a["duration_s"]) + t + 256 for a, t in zip(audit, times))
        rate = (n - early) * 3600 / charged
        check(int(o["n"]) == n and int(o["deferred"]) == 0 and int(o["fail"]) == early,
              f"Outcome counts disagree for {key}")
        check(isclose(float(o["mean_wait_s"]), sum(times) / n, abs_tol=1e-10) and
              isclose(float(o["valid_per_hr"]), rate, abs_tol=1e-10),
              f"Charged totals disagree for {key}")
        totals[key] = {"wait": float(o["mean_wait_s"]), "fail": early,
                       "rate": float(o["valid_per_hr"])}
    return rows, totals


def build(study):
    rows, exact = load(study, "test", 2560, 4096)
    _, shifted = load(study, "shift", 6656, 512)
    check(rows[0][3] == 330, "Unexpected first case")
    check(all(row[6] < row[3] < row[4] and row[3] <= row[5] for row in rows),
          "Comparison changed")
    check(all(-5 <= t - r[2] <= 35 for r in rows for t in r[3:7]),
          "Relative waits fall outside the figure scale")
    check(all(shifted[name] == shifted["noise_observer"] for name in NOISE),
          "Protected aggregate costs differ")
    contrasts = {}
    for r in read(study, "comparison.csv"):
        k = r["fastest"]
        if r["candidate"] != "observer" or k not in ("four", "fixed_rate"):
            continue
        delta = exact[k]["wait"] - exact["observer"]["wait"]
        check(isclose(delta, float(r["seconds"]), abs_tol=1e-10), "Different contrast")
        contrasts[k] = [round(float(r[x]), 3) for x in ("seconds", "lo95", "hi95")]
    check(set(contrasts) == {"four", "fixed_rate"}, "Missing contrast")
    data = {"test": exact, "shift": shifted, "comparison": contrasts}
    packed = ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
    return (HTML.replace("@@ROWS@@", packed)
            .replace("@@SUMMARY@@", json.dumps(data, separators=(",", ":")))
            .replace("@@COMPLETE@@", COMPLETE))


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Why wait one more second? · AFM restart inspector</title>
<style>
:root{--paper:#f7f6ef;--white:#fffefa;--ink:#112e32;--dim:#486368;--teal:#006c62;--ox:#a33f17;--pale:#d8e8df;--rule:#c8d6ce;--dark:#102c31;--sans:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;--light:#b9d8d6;--mint:#91edcd;--apricot:#ffab77}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 var(--sans);font-variant-numeric:tabular-nums}
main{max-width:1340px;margin:auto;padding:0 42px 26px}
header,nav,.switches,.status,.labels,.pick,.presets,.seq,.topline,.proofLine,.tick,.brand{display:flex;align-items:center;gap:10px}
header,.switches,.labels,.topline,.proofLine,.tick{justify-content:space-between}
header{border-bottom:1px solid var(--rule);padding:16px 0;flex-wrap:wrap}
.brand,.eyebrow{font:650 12px/1.45 ui-monospace,"Courier New",monospace;letter-spacing:.085em;text-transform:uppercase;color:var(--teal)}
nav{gap:18px;flex-wrap:wrap}
a{font-weight:610;text-underline-offset:.2em;color:var(--teal)}
nav a{font-size:14px;text-decoration:none}
a:hover{color:var(--ox);text-decoration:underline}
h1,h2,h3,p,figure{margin:0}
h1,h2{font:400 clamp(37px,4.35vw,60px)/1.08 Georgia,serif;letter-spacing:-.038em}
h1{margin:21px 0 10px}
h1 em{color:var(--teal)}
h2{font-size:clamp(29px,3vw,38px);margin:6px 0 15px}
h3{font-size:17px;line-height:1.3}
.deck{max-width:1070px;color:var(--dim);font-size:17px;line-height:1.46}
.switches{gap:16px;margin:21px 0 16px}
.pick{flex:1;min-width:0;gap:14px}
.seq{gap:6px;white-space:nowrap}
button,input,select{font:inherit;font-variant-numeric:tabular-nums;color:inherit}
button,input[type=number]{background:var(--white);border:1px solid #aabdb5;border-radius:6px;font-weight:610;font-size:14px;min-height:39px;padding:7px 12px}
button{cursor:pointer;white-space:nowrap}
button[aria-pressed=true]{background:var(--teal);border-color:var(--teal);color:white}
button:hover:not(:disabled){box-shadow:0 0 0 2px rgba(0,121,105,.22)}
button:focus-visible,input:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #c76b27;outline-offset:3px}
button:disabled{opacity:.4;cursor:default}
.seq button{width:37px;display:grid;place-items:center;padding:4px}
.seq label{font-size:15px;font-weight:620;margin-right:2px}
#number{width:68px;font-size:16px;text-align:center;padding:4px 6px;appearance:textfield}
#number::-webkit-inner-spin-button,#number::-webkit-outer-spin-button{-webkit-appearance:none;margin:0}
#range{min-width:40px;min-height:35px;flex:1;margin:0;accent-color:var(--teal);cursor:pointer}
.presets{gap:7px}
.sr{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden;white-space:nowrap}
.lab{display:grid;grid-template-columns:1fr 1fr;align-items:stretch;border-radius:14px;border:1px solid #b9c9c1;overflow:hidden;background:var(--white)}
.lab>section{min-width:0;padding:22px 25px;display:flex;flex-direction:column}
.topline{flex-wrap:wrap;gap:6px 10px;line-height:1.35}
.small,.foot{font-size:13px;color:var(--dim);line-height:1.48}
.status{gap:13px;align-items:baseline;flex-wrap:wrap;margin:10px 0 5px}
.status b{font-size:clamp(32px,3.4vw,47px);line-height:1.08;font-weight:630;letter-spacing:-.05em;color:var(--teal)}
.status span{font-size:15px;font-weight:640}
.what{font-size:14px;color:var(--dim);line-height:1.45}
.proofs{margin:13px 0 15px}
.proofLine{gap:5px;font-size:16px;font-weight:640;margin-bottom:5px}
.proofLine b{font-size:18px;font-weight:660;letter-spacing:-.015em;white-space:nowrap}
.proofLine span{display:flex;align-items:center;gap:9px}
.proofLine svg{display:block;flex:none}
.reject{color:var(--ox)}
.accept{color:var(--teal)}
.scale,.axis{position:relative;margin-inline:4px}
.scale{height:33px;background:linear-gradient(to right,#edf5ee 50%,#fcf0e8 50%)}
.scale:before,.scale:after{content:"";position:absolute;top:0;height:100%;width:1px;background:#cbd9d0;left:25%}
.scale:after{left:75%}
.scale .zero{position:absolute;left:50%;border-left:1.8px solid #213b3b;height:100%;top:0}
.scale .span{position:absolute;height:3px;top:calc(50% - 1.5px);background:currentColor}
.scale .dot{width:12px;height:12px;border-radius:50%;top:50%;position:absolute;transform:translate(-50%,-50%);background:currentColor;border:1.3px solid var(--white);z-index:1}
.reject .span{right:5px}.accept .span{left:5px}
.span:after{content:"";display:block;position:absolute;top:-4px;border:5.5px solid transparent}
.reject .span:after{right:-9px;border-left:9px solid}
.accept .span:after{left:-9px;border-right:9px solid}
.axis{height:32px;color:var(--dim);font-size:12px}
.axis>span{position:absolute;top:6px;line-height:1.3;transform:translateX(-50%);white-space:nowrap}
.axis>span:first-child{left:0;transform:none}.axis>span:nth-child(2){left:25%}.axis>span:nth-child(3){left:50%;font-weight:720;color:var(--ink)}.axis>span:nth-child(4){left:75%}.axis>span:last-child{right:0;transform:none}
.foot{margin-top:auto;padding-top:13px;border-top:1px solid var(--rule)}
.foot strong{color:var(--ink)}
.dark{background:var(--dark);color:#effbf8}
.dark .status b{color:var(--mint)}
.dark .what,.dark .foot,.dark .small,.dark .eyebrow{color:var(--light)}
.dark .foot{border-color:#476367}
.dark .foot strong{color:white}
.waitplot{margin:17px 0 13px}
.waitrow,.waithead{display:grid;gap:9px;grid-template-columns:minmax(125px,1.2fr) 1.44fr 56px 54px;align-items:center;font-size:14.5px}
.waithead{color:var(--light);font-size:12px;margin-bottom:4px}
.waithead>:nth-child(2){text-align:center}
.waitrow{height:34px}
.waitrow>span:first-child{font-weight:540}
.waitrow>span:nth-child(n+3),.waithead>span:nth-child(n+3){text-align:right}
.waitrow strong{font-weight:660}
.waitrow .delta{color:var(--light)}
.rail{display:block;position:relative;height:100%;background:linear-gradient(90deg,transparent calc(12.5% - .6px),#b8d3d2 calc(12.5% - .6px) calc(12.5% + .6px),transparent calc(12.5% + .6px))}
.rail:before{content:"";height:1px;position:absolute;left:0;right:0;top:50%;background:#446267}
.rail i{height:4px;position:absolute;top:calc(50% - 2px);background:currentColor;opacity:.85}
.rail b{position:absolute;height:10px;width:10px;top:50%;transform:translate(-50%,-50%);background:currentColor;border-radius:50%}
.rail b.square{border-radius:1px}
.rail b.hollow{background:var(--dark);border:2px solid currentColor}
.waitrow.good,.waitrow.good .delta{color:var(--mint)}
.waitrow.early,.waitrow.early .delta{color:var(--apricot)}
.dark .foot em{font-style:normal;font-weight:650;color:var(--apricot)}
.notes{display:grid;grid-template-columns:1fr 1fr;gap:32px;margin:15px 0 24px}
.note{font-size:14px;color:var(--dim)}
.note strong,.block strong{color:var(--ink)}
.block{padding:25px 0 30px;border-top:1px solid var(--rule)}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:26px}
.grid p,.results p{font-size:15px;margin-top:7px;color:var(--dim)}
.grid h3{color:var(--teal)}
details{margin-top:17px;font-size:14px;color:var(--dim)}
summary{cursor:pointer;font-weight:640;color:var(--teal)}
details p{margin-top:9px;max-width:970px}
.results{display:grid;grid-template-columns:1.28fr 1fr;gap:32px;align-items:start}
table{width:100%;font-size:14px;border-collapse:collapse}
td,th{text-align:right;padding:8px 5px;border-bottom:1px solid var(--rule);white-space:nowrap}
td:first-child,th:first-child{text-align:left;padding-left:2px;white-space:normal}
thead th{font-weight:610;font-size:13px;color:var(--dim)}
tbody th{font-weight:535}
.focus td,.focus th{color:var(--teal);font-weight:680;background:#e2eee5}
aside{padding:19px 22px;background:#e8eee7;border:1px solid var(--rule);border-radius:12px}
aside h2{font-size:30px}
footer{padding-top:16px;border-top:1px solid var(--rule);color:var(--dim);font-size:13px}
code{overflow-wrap:anywhere;font-size:12px}
@media(max-width:1090px){
main{padding-inline:24px}
.lab>section{padding:20px}
.waitrow,.waithead{grid-template-columns:132px 1fr 52px 47px;font-size:13px;gap:7px}
.waithead{font-size:12px}
.proofLine{font-size:15px}.proofLine b{font-size:17px}
}
@media(min-width:941px) and (max-width:1100px){
.topline{min-height:44px;align-content:center}
}
@media(max-width:940px){
main{max-width:810px}
.lab,.results{grid-template-columns:1fr}
.notes{grid-template-columns:1fr;gap:10px}
.grid{grid-template-columns:1fr;gap:15px}
.grid p{margin-top:4px}
.switches{flex-wrap:wrap;gap:9px}
.pick{flex-basis:100%}
.waitrow,.waithead{grid-template-columns:154px 1fr 60px 60px;font-size:15px}
.waithead{font-size:12px}
.results{gap:20px}
}
@media(max-width:560px){
main{padding-inline:14px;padding-bottom:20px}
header{padding:10px 0;gap:6px}
.brand{font-size:10px;gap:6px}
.brand svg{width:27px;height:24px}
nav{gap:12px}nav a{font-size:12px}
nav a:not(:first-child){display:none}
h1{font-size:clamp(26px,7.45vw,38px);margin:15px 0 7px}
.deck{font-size:14px;line-height:1.4}
.switches{margin:12px 0;gap:6px}
.pick{gap:9px}
.presets{gap:5px;flex-wrap:wrap}
.presets button{font-size:12px;padding:6px 8px;min-height:34px}
.seq{gap:4px}
.seq label{font-size:14px}
.seq button{width:32px}
.lab>section{padding:15px 13px}
.status b{font-size:32px}
.status{margin:7px 0 5px;gap:6px 11px}
.status span{font-size:13px}
.what,.note{font-size:13px}
.topline .eyebrow{font-size:10.5px}
.topline{gap:3px 8px}
.small,.foot{font-size:12px}
.proofLine,.proofLine b{font-size:14px}
.proofLine span{gap:6px}
.proofLine svg{width:18px;height:18px}
.axis{font-size:11px}
.axis>span:nth-child(even){display:none}
.waitrow,.waithead{grid-template-columns:118px 1fr 46px 40px;gap:6px;font-size:13px}
.waithead{font-size:11px}
.grid p,.results p{font-size:14px}
td,th{font-size:12.5px;white-space:normal;padding:8px 3px}
thead th{font-size:12px}
aside{padding:15px}
.block{padding:19px 0 23px}
}
@media(max-width:365px){
.proofLine,.proofLine b{font-size:12.5px}
.proofLine svg{display:none}
.presets button{font-size:11.8px;padding-inline:5px}
.waitrow,.waithead{grid-template-columns:104px 1fr 42px 38px;gap:4px;font-size:12px}
.waithead{font-size:10.5px}
.seq label{font-size:13px}
.brand{font-size:9px}
#number{width:54px}
}
</style>
</head>
<body><main>
<header>
 <div class="brand"><svg width="34" height="28" viewBox="0 0 34 28" aria-hidden="true"><path d="M1 23h32M3 22 14 5l8 12M17 23 29 6" fill="none" stroke="#173f3c" stroke-width="1.8"/><circle fill="#008675" cx="29" cy="6" r="3.8"/></svg>AFM &nbsp; / &nbsp; Thermal drift &nbsp; 2.10</div>
 <nav><a href="../index.html">← Overview</a><a href="#method">How it works</a><a href="#results">Matched costs</a><a href="#noise">Sensor noise</a></nav>
</header>
<h1>Why wait <em>one more second?</em></h1>
<p class="deck">Four thermometers track a simulated AFM as it cools. When can it restart? The tip must stay within <strong>1 nm</strong> of the cold scan at all 16,384 matched exposures, even if the restart happens later.</p>
<noscript>This offline inspector uses JavaScript to display 4,096 saved simulation results.</noscript>
<div class="switches">
 <div class="pick">
  <div class="seq">
   <label for="number">Case</label>
   <button id="prev" aria-label="Previous case"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M11 2L5 8l6 6" stroke="currentColor" fill="none" stroke-width="2"/></svg></button>
   <input id="number" type="number" min="1" max="4096" step="1" value="1" inputmode="numeric" aria-label="Case number from 1 to 4096">
   <button id="next" aria-label="Next case"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M5 2l6 6-6 6" stroke="currentColor" fill="none" stroke-width="2"/></svg></button>
   <span class="small">of 4,096</span>
  </div>
  <input id="range" type="range" min="1" max="4096" value="1" step="1" aria-label="Browse the 4096 held-out simulations">
 </div>
 <div class="presets" aria-label="Examples">
  <button id="first" aria-pressed="true">First case</button>
  <button id="early" aria-pressed="false">History miss</button>
  <button id="tight" aria-pressed="false">Tightest bound</button>
 </div>
</div>
<div class="lab">
 <section aria-labelledby="worst">
  <div class="topline"><div class="eyebrow" id="worst">All allowed mechanical responses</div><span id="profile" class="small"></span></div>
  <div class="status"><b id="decision"></b><span>First certified restart</span></div>
  <p class="what">Even exact temperature readings allow several mechanical responses. Compare two consecutive seconds.</p>
  <figure class="proofs" aria-label="Lower and upper bounds on the worst XYZ error">
   <div class="reject">
    <div class="proofLine">
     <span><svg viewBox="0 0 24 24" width="23" height="23" aria-hidden="true"><path d="M1 1h22v22H1ZM8 1v22M16 1v22M1 8h22M1 16h22" fill="none" stroke="currentColor"/><path d="M1 1h7v7H1z" fill="currentColor"/></svg><span id="one"></span></span>
     <b id="witness"></b>
    </div>
    <div class="scale" aria-hidden="true"><div class="zero"></div><i id="toRight" class="span"></i><i id="witnessMark" class="dot"></i></div>
   </div>
   <div class="axis" aria-hidden="true"><span>0.990</span><span>0.995</span><span>1 nm limit</span><span>1.005</span><span>1.010</span></div>
   <div class="accept">
    <div class="scale" aria-hidden="true"><div class="zero"></div><i id="toLeft" class="span"></i><i id="upperMark" class="dot"></i></div>
    <div class="proofLine" style="margin-top:6px;margin-bottom:0">
     <span><svg viewBox="0 0 24 24" width="23" height="23" aria-hidden="true"><path d="M1 1h22v22H1Z" fill="currentColor"/><path d="M8 1v22M16 1v22M1 8h22M1 16h22" stroke="#fffefa" fill="none"/></svg><span id="every"></span></span>
     <b id="upper"></b>
    </div>
   </div>
  </figure>
  <p class="foot"><strong>One pixel can rule out a guarantee.</strong> One allowed response puts the first exposure over 1 nm. A second later, the upper bound covers every exposure. The arrows bound the worst-case error.</p>
 </section>
 <section class="dark" aria-labelledby="realized">
  <div class="topline"><div class="eyebrow" id="realized">Actual simulated assembly</div><span class="small">Hidden from the controller</span></div>
  <div class="status"><b id="actual"></b><span>Earliest restart in hindsight</span></div>
  <p class="what" id="difference"></p>
  <div class="waitplot">
   <div class="waithead"><span>Rule</span><span id="relative">From hindsight</span><span>Wait</span><span>Extra</span></div>
   <div id="timings"></div>
  </div>
  <p class="foot" id="empirical"></p>
 </section>
</div>
<div class="sr" role="status" aria-live="polite" id="spoken"></div>
<div class="notes">
 <p class="note"><strong>Why two different times?</strong> The observer allows each of 18 mechanical coefficients to vary by ±5%. Only the evaluator knows the actual values. Waits start when the heating program ends.</p>
 <p class="note" id="quick"></p>
</div>
<section class="block" id="method">
 <div class="eyebrow">Temperature → displacement → restart</div>
 <h2>How does a thermometer tell us a distance?</h2>
 <div class="grid">
  <div><h3>1. Correct the sensor lag</h3><p>Read the four corner thermometers once per second. Subtract the cold baseline to cancel constant offsets. Compare consecutive readings to remove the known lag.</p></div>
  <div><h3>2. Bound the remaining heat</h3><p>The completed heating command and readings so far constrain four slow modes in a 40-mode model. Older readings narrow the common cooling rate. The other 36 modes retain a conservative allowance.</p></div>
  <div><h3>3. Convert heat into motion</h3><p>Apply the calibrated expansion coefficients with their uncertainty. Restart only if the worst possible 3D tip displacement stays within 1 nm throughout the repeat and for every later whole-second start.</p></div>
 </div>
 <details><summary>From one sensor update to the full raster</summary>
  <p>For one corner, let <i>y</i> be its reading above the cold baseline and <i>α</i> the known fraction of the sensor response left after one second. The reconstructed rise at this tick is <strong>(y<sub>now</sub> − α y<sub>previous</sub>) / (1 − α)</strong>. A single isolated sample cannot supply that difference. The calculation uses all four channels and the available history. No thermometer values are reconstructed by this page.</p>
  <p>At the first exposure, 96.0041 s after restart, the model combines signed contributions before bounding the XYZ norm. The faster modes decay at least as quickly as the slower ones. Summation by parts bounds later exposures by the largest bound on the ordered partial sums, plus the fast-mode allowance.</p>
  <p>The test assumes the same device and coordinate origin, a known initial equilibrium, calibrated modes and sensor lags, nonnegative stage heating, and a constant common rate multiplier between 0.95 and 1.05. Unknown changes to the thermal network or load can invalidate the result.</p>
  <p>The graphic displays two archived inequalities. The orange dot rounds the preceding witness down and the green dot rounds the release bound up to seven decimal places. Neither number is the realized displacement. The grid symbols indicate scope only.</p>
 </details>
</section>
<section class="block" id="results">
 <div class="results">
  <div>
   <div class="eyebrow">Exact readout after baseline correction</div>
   <h2>The cost of waiting</h2>
   <table>
    <caption class="sr">All 4,096 held-out simulations, including failed repeat costs</caption>
    <thead><tr><th scope="col">Restart rule</th><th scope="col">Mean wait</th><th scope="col">Early / 4,096</th><th scope="col">Valid pairs/h</th></tr></thead>
    <tbody id="table"></tbody>
   </table>
   <p id="gains"></p>
   <p>Every attempt pays for its heating program, the added wait and a 256 s repeat slot. An early start costs time and earns no valid pair. No controller deferred on this panel.</p>
   <details><summary>Which rules are fair comparisons?</summary>
    <p>The earlier four-probe rule and the observer use the same sensor histories. The fixed-rate version keeps the conservative cooling-rate endpoint. The full observer tightens the rate range using past readings. The empirical rule projects northeast temperature decay with command history. Its earlier trigger is allowed to take precedence over the observer.</p>
    <p>The observer matched the earliest wait allowed by the mechanical uncertainty range in all 4,096 cases. Knowing the actual coefficients would have saved an additional 8.391 s on average. A controller cannot obtain those coefficients from these thermometers.</p>
    <p id="ranges"></p>
    <p>The empirical hybrid averaged <span id="hybrid"></span>. Its small time advantage over the decay rule came with more failed repeats and lower throughput.</p>
   </details>
  </div>
  <aside id="noise">
   <div class="eyebrow">Separate diagnostic · 512 simulations</div>
   <h2>With sensor error, the gain disappeared</h2>
   <p id="irregular"></p>
   <p id="noiseFacts"></p>
   <p>Only rules that account for the bounded disturbance were evaluated with that added error. The recorded tie is an aggregate result and gives no general noise threshold for an instrument.</p>
  </aside>
 </div>
</section>
<footer>
 Offline simulation replay · Study 16C · No experimental wait or hardware throughput is established.
 <details><summary>Data and reproducibility</summary><p>The case numbers follow the 4,096 held-out rows in file order, starting at archive ID 2560. The early example is the first row where decay history restarts before the hindsight limit. The tight example has the highest certified upper bound. This page displays saved results only. It never fits a model or fills in intervening values.</p>
 <p>Source tables include the test and shift audit, wait and outcome CSVs plus comparison.csv. Completion manifest SHA-256 <code>@@COMPLETE@@</code>.</p></details>
</footer>
</main>
<script>
"use strict";
// [archive id, heating duration, hindsight, observer, old four probes,
//  observer at fixed rate, empirical decay, witness lower, release upper]
const cases=[
@@ROWS@@
];
const stats=@@SUMMARY@@;
const $=id=>document.getElementById(id);
const put=(id,txt)=>$(id).textContent=txt;
const sec=t=>t+" s";
const fixed=t=>t.toFixed(3);
const seconds=n=>n+" second"+(n===1?"":"s");
const names={four:"Earlier four probes",fixed_rate:"Fixed-rate observer",observer:"Observer",cap_decay_history:"Decay history",oracle:"Hindsight"};
const times=[["Decay history",6],["Observer",3],["Fixed rate",5],["Earlier four probes",4]];
const examples={
 first:0,
 early:cases.findIndex(r=>r[6]<r[2]),
 tight:cases.reduce((best,r,i)=>Number(r[8])>Number(cases[best][8])?i:best,0)
};
const pos=nm=>((Number(nm)-.99)/.02*100)+"%";
let active=0;

function render(i,typing=false){
 if(!Number.isInteger(i)||i<0||i>=cases.length)return;
 active=i;
 const row=cases[i];
 const [id,duration,actual,release,,,decay,lo,hi]=row;
 const before=release-1;
 if(!typing)$("number").value=i+1;
 $("range").value=i+1;
 $("range").setAttribute("aria-valuetext","Case "+(i+1)+" of 4,096");
 $("prev").disabled=!i;
 $("next").disabled=i===cases.length-1;
 for(const [button,n] of Object.entries(examples))$(button).setAttribute("aria-pressed",String(n===i));
 put("profile","ID "+id+" · "+duration+" s program");
 put("decision",sec(release));
 put("one",sec(before)+" · First pixel");
 put("every",sec(release)+" · Full raster");
 put("witness","≥ "+lo+" nm");
 put("upper","≤ "+hi+" nm");
 $("toRight").style.left=$("witnessMark").style.left=pos(lo);
 $("toLeft").style.right=(100-parseFloat(pos(hi)))+"%";
 $("upperMark").style.left=pos(hi);
 put("actual",sec(actual));
 put("relative","vs "+sec(actual));
 put("difference","For this assembly, "+sec(before)+" was already sufficient. Covering all permitted responses added "+seconds(release-actual)+" to the actual minimum.");
 // The axis spans −5 to +35 s from hindsight on every case.
 $("timings").replaceChildren();
 for(const [label,col] of times){
   const delta=row[col]-actual;
   const desc=(delta<0?"−":delta>0?"+":"")+Math.abs(delta)+" s";
   const end=(delta+5)*2.5;
   const className=delta<0?"early":col===3?"good":"";
   const node=document.createElement("div");
   node.className="waitrow "+className;
   node.innerHTML="<span>"+label+"</span><span class='rail' aria-hidden='true'>"+
       "<i style='left:"+Math.min(12.5,end)+"%;width:"+Math.abs(end-12.5)+"%'></i>"+
       "<b class='"+(col===3?"square":col===6?"hollow":"")+"' style='left:"+end+"%'></b></span>"+
       "<span><strong>"+sec(row[col])+"</strong></span><span class='delta'>"+desc+"</span>";
   $("timings").append(node);
 }
 let outcome;
 if(decay<actual){
   outcome="<em>Decay history started "+seconds(actual-decay)+" too early.</em> This assembly had yet to meet the 1 nm criterion.";
 }else if(decay===actual){
   outcome="<strong>Decay history matched the actual minimum.</strong> It could not guarantee every allowed response.";
 }else{
   outcome="<strong>Decay history passed here.</strong> It saved "+seconds(release-decay)+" versus the observer without covering every allowed response.";
 }
 $("empirical").innerHTML=outcome+" This empirical rule started early in "+stats.test.cap_decay_history.fail+" of 4,096 cases.";
 put("spoken","Case "+(i+1)+". At "+seconds(before)+" the worst possible displacement was at least "+lo+" nanometers. At "+seconds(release)+" it was at most "+hi+". The actual minimum wait was "+seconds(actual)+".");
}

function advance(by){render(active+by)}
$("prev").addEventListener("click",()=>advance(-1));
$("next").addEventListener("click",()=>advance(1));
$("number").addEventListener("input",e=>render(e.target.valueAsNumber-1,true));
$("number").addEventListener("change",()=>render(active));
$("number").addEventListener("keydown",e=>{
 if(e.key==="Enter"){e.preventDefault();render(active);e.target.select()}
});
$("range").addEventListener("input",e=>render(e.target.valueAsNumber-1));
for(const [button,i] of Object.entries(examples))$(button).addEventListener("click",()=>render(i));
document.addEventListener("keydown",e=>{
 if(e.target.tagName==="INPUT"||e.ctrlKey||e.altKey||e.metaKey)return;
 if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();advance(e.key==="ArrowRight"?1:-1)}
});

function evidence(){
 const s=stats.test, shifted=stats.shift, paired=stats.comparison;
 $("quick").innerHTML="<strong>Across 4,096 held-out simulations,</strong> the observer saved "+paired.four[0].toFixed(2)+" s per repeat versus the earlier four-probe rule. In a <a href='#noise'>separate 512-case test</a> with bounded sensor error, the protected rules tied.";
 for(const key of ["four","fixed_rate","observer","cap_decay_history","oracle"]){
  const r=s[key];
  const tr=document.createElement("tr");
  if(key==="observer")tr.className="focus";
  tr.innerHTML="<th scope='row'>"+names[key]+"</th><td>"+fixed(r.wait)+" s</td><td>"+r.fail+"</td><td>"+fixed(r.rate)+"</td>";
  $("table").append(tr);
 }
 $("gains").innerHTML="The observer saved <strong>"+fixed(paired.four[0])+" s</strong> on average versus the earlier four-probe rule, with a shorter wait in every case. Of that saving, <strong>"+fixed(paired.fixed_rate[0])+" s</strong> came from narrowing the cooling-rate range.";
 put("ranges","The paired 95% bootstrap intervals for the mean savings were "+fixed(paired.four[1])+"–"+fixed(paired.four[2])+" s against the earlier rule and "+fixed(paired.fixed_rate[1])+"–"+fixed(paired.fixed_rate[2])+" s against the fixed-rate observer. These intervals describe the simulated population.");
 put("hybrid",fixed(s.cap_hybrid.wait)+" s and had "+s.cap_hybrid.fail+" early starts");
 put("irregular","On 512 irregular heating histories with exact readings, the observer averaged "+fixed(shifted.observer.wait)+" s versus "+fixed(shifted.HF.wait)+" s for the earlier rule combining four probes and the command. Neither started too early. The empirical decay rule started early "+shifted.cap_decay_history.fail+" times.");
 $("noiseFacts").innerHTML="With a <strong>bounded 1 mK disturbance</strong> on those same histories, the protected observer and the protected earlier rule both averaged <strong>"+fixed(shifted.noise_observer.wait)+" s</strong>. Both had zero early starts.";
}
evidence();
render(0);
</script>
</body>
</html>
'''


def main():
    parser = ArgumentParser(description="Rebuild the 16C cooling inspector using frozen CSVs")
    parser.add_argument("--study", type=Path, help="Folder containing the seven saved CSVs")
    parser.add_argument("--out", type=Path, default=HERE / "index.html")
    args = parser.parse_args()
    directory = args.study
    if directory is None:
        candidates = (HERE / "study", HERE / "protocol" / "study",
                      HERE / "evidence", HERE.parent.parent / "cool16" / "study")
        directory = next((p for p in candidates if (p / "test-audit.csv").is_file()), None)
        if directory is None:
            parser.error("Use --study to specify the directory with the seven archived CSVs")
    content = build(directory)
    args.out.write_bytes(content.encode("utf-8"))
    print("Verified 4,096 exact-readout cases and 512 stress cases.")
    print(sha256(content.encode("utf-8")).hexdigest(), args.out)


if __name__ == "__main__":
    main()
