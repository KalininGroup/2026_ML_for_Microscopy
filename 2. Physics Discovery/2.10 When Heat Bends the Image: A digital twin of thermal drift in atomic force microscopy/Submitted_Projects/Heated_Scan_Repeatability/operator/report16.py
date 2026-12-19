"""Local, script-free summaries of the decision and the original scan report."""
from __future__ import annotations

import csv
from html import escape
import json


def _num(x, digits=6):
    return "—" if x is None else f"{x:.{digits}g}"


def _labels(d):
    return ({"nominal": "Nominal", "box5": "Specified ±5% box"}.get(d["model"], "Unselected"),
            "Synthetic CSV" if d["synthetic_example"] else
            "Recorded probes" if d["measured_sites"] else "No probe data")


def display(d, saved):
    model, source = _labels(d)
    print(f"{d['status']}  |  {model}  |  {source}")
    print(d["recommendation"])
    for why in d["reasons"]:
        print(" •", why)
    print(f"Target  {_num(d['tolerance_nm'])} nm XYZ   •   "
          f"Total measurement allowance  {_num(d['total_error_mK'])} mK")
    if d["sensors"]:
        print(f"Latest tick {d['last_observation_s']} s   •   "
              f"{d['extra_wait_observed_s']} s beyond program end")
        print("Probe    Rise mK    Upper mK    Limit mK    Direct nm    Carried nm    Check")
        for row in d["sensors"]:
            label = "within" if row["meets_tolerance"] else "above"
            print(f"{row['sensor']:>5}   {1000*row['rise_K']:>8.4g}    "
                  f"{1000*row['upper_K']:>8.4g}    {1000*row['limit_K']:>8.4g}    "
                  f"{row['direct_nm']:>9.5g}    {row['bound_nm']:>10.5g}    {label}")
        print(f"Smallest current bound {_num(d['minimum_bound_nm'], 8)} nm"
              f" from {d['witness']} at {d['witness_tick_s']} s.")
        if d["first_observed_s"] is not None:
            print(f"First qualifying observed tick {d['first_observed_s']} s.")
    print(d["target"], d["scope"])
    if saved:
        print("Open index.html in the requested report folder.")


_STYLE = """
:root{color-scheme:light;font:16px/1.55 system-ui,sans-serif;color:#123342;background:#f7f8f5}
body{max-width:1050px;margin:auto;padding:clamp(1rem,4vw,3rem)}
header,section,footer{padding:1.15rem 0;border-bottom:1px solid #cad8d6}
h1,h2{line-height:1.15}h1{font-size:clamp(1.75rem,4vw,2.7rem);letter-spacing:-.035em;margin:.35em 0}
h2{font-size:1.25rem}p{max-width:82ch;margin:.65rem 0}a{color:#005e60;font-weight:650}
small,footer{color:#365969}.eyebrow{color:#17665e;font-size:.8rem;letter-spacing:.08em;font-weight:700}
.banner{border-left:.32rem solid #a45e12;background:#fff6e6;padding:.8rem 1rem}
.stats{display:grid;gap:1rem;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));margin-top:1.4rem}
.stats div{background:white;padding:1rem;border-radius:.45rem}.stats b{display:block;font-size:1.5rem}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:.6rem;text-align:right;border-bottom:1px solid #dae2e0}th{font-size:.8rem}
td:first-child,th:first-child{text-align:left}.readings{overflow-x:auto}
a.action{display:inline-block;background:#075f59;color:white;padding:.6rem 1rem;text-decoration:none;border-radius:.35rem}
a:focus-visible{outline:3px solid #ba5c14;outline-offset:4px}
"""


def html(d):
    model, source = _labels(d)
    title = {"EXAMPLE_ONLY": "Synthetic example only", "WITHHOLD": "Withhold the reset",
             "MODEL_SUPPORTS_RESET": "Repeat supported under the declared model"}[d["status"]]
    reasons = "".join("<li>"+escape(text)+"</li>" for text in d["reasons"])
    notes = f"<ul>{reasons}</ul>" if reasons else ""
    checks = []
    for row in d["sensors"]:
        cells = [f"<strong>{escape(row['sensor'])}</strong>", _num(row["lag_s"]),
                 _num(1000*row["rise_K"]), _num(1000*row["upper_K"]),
                 _num(1000*row["limit_K"]), _num(row["direct_nm"]), _num(row["bound_nm"]),
                 "Within" if row["meets_tolerance"] else "Above"]
        checks.append("<tr>"+"".join(f"<td>{x}</td>" for x in cells)+"</tr>")
    sensors = ""
    if checks:
        qualifying = ("No supplied tick met the bound." if d["first_observed_s"] is None else
                      f"First qualifying observation at {d['first_observed_s']} s.")
        sensors = f"""
<section><h2>Probe checks at {d['last_observation_s']} s</h2>
<p>{d['extra_wait_observed_s']} s beyond the final stage-program tick. {qualifying}
The smallest bound uses {escape(d['witness'])} at {d['witness_tick_s']} s.</p>
<div class="readings"><table><thead><tr><th>Probe</th><th>Lag, s</th><th>Rise, mK</th>
<th>Upper, mK</th><th>Limit, mK</th><th>Direct, nm</th><th>Carried, nm</th><th>Check</th>
</tr></thead><tbody>{''.join(checks)}</tbody></table></div>
<p><small>Upper adds the total error to the cold-referenced reading. Limit is the largest
upper reading sufficient on that probe. Carried retains a tighter prior bound only during
uninterrupted ambient waiting. Checks use unrounded values.</small></p>
<a href="sensor-checks.csv">Inspect every probe and tick</a></section>"""
    scan = ""
    if d["nominal_scan_report"]:
        scan = """
<section><h2>Nominal forward scan</h2><p>The original simulator predicts the path and
height map of one hypothetical cold scan. Its virtual thermometer outputs never enter
the separate measured reset screen. Selecting the ±5% box changes the bound only.</p>
<a class="action" href="scan/review.html">Open the timed scan and height maps</a></section>"""
    scope = ("These CSV readings were constructed for demonstrating the input format. "
             "They do not describe an apparatus." if d["synthetic_example"] else
             "Calibration is an operator declaration. This tool cannot establish it from the traces.")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AFM repeat check · {escape(title)}</title><style>{_STYLE}</style></head><body>
<header><div class="eyebrow">AFM REPEAT CHECK &nbsp; / &nbsp; {escape(model)} &nbsp; / &nbsp; {escape(source)}</div>
<h1>{escape(title)}</h1><p class="banner">{escape(d['recommendation'])}</p>{notes}
<div class="stats"><div>XYZ bound<b>{_num(d['minimum_bound_nm'])} nm</b></div>
<div>Target<b>{_num(d['tolerance_nm'])} nm</b></div>
<div>Total upper error<b>{_num(d['total_error_mK'])} mK</b></div></div></header>
{sensors}{scan}
<section><h2>Scope and stop conditions</h2>
<p>The target is maximum carryover in XYZ for matched exposures relative to a cold
repeat. First exposure occurs {_num(d['first_exposure_after_restart_s'],12)} s after
restart. A bound on motion alone cannot certify height-map accuracy.</p>
<p>{escape(scope)}</p><p>Withhold if the stage was reheated, another source supplied
heat, any lag filter was reset, the exposure came earlier, or the error and apparatus
limits lack independent support. Never use this report as an instrument command.</p></section>
<footer><a href="decision.json">Decision and input checksums</a> &nbsp; · &nbsp;
<a href="COMPLETE.sha256">Report manifest</a></footer></body></html>
"""


def write_report(folder, info, history):
    with (folder/"decision.json").open("x", encoding="utf-8") as stream:
        json.dump(info, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")
    if history:
        with (folder/"sensor-checks.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    with (folder/"index.html").open("x", encoding="utf-8") as stream:
        stream.write(html(info))
