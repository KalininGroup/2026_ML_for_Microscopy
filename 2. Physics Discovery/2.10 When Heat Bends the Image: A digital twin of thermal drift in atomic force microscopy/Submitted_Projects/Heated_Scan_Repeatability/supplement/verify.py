"""Audit the optional AFM supplement with printed numbers and deterministic arithmetic.

Usage: python3 -IBS verify.py. Requires pdftotext. No simulator, individual
records, bootstrap draws, fits, solver imports or remote resources are used.
"""
from itertools import pairwise
from math import ceil, comb, floor, fsum, hypot, isclose, sqrt
from pathlib import Path
from statistics import NormalDist, fmean
from subprocess import check_output
from unicodedata import normalize
import json

ROOT = Path(__file__).resolve().parent
D = 4 / 961
E = json.loads((ROOT / "evidence.json").read_text())
STUDIES = json.loads((ROOT / "comparisons.json").read_text())
EXTRA = json.loads((ROOT / "clocks-restarts.json").read_text())
NOISY = json.loads((ROOT / "noisy-restarters.json").read_text())
REPORT = json.loads((ROOT / "reporting.json").read_text())
if not __debug__:
    raise RuntimeError("Enable Python assertions.")


def pages():
    raw = check_output(["pdftotext", "-layout", str(ROOT / "supplement.pdf"), "-"])
    text = normalize("NFKC", raw.decode("utf-8")).replace("−", "-")
    output = [" ".join(p.split()) for p in text.split("\f") if p.strip()]
    assert len(output) == 8
    for j, page in enumerate(output, 1):
        tag = f"SUPPLEMENTARY MATERIAL OPTIONAL REPOSITORY SUPPLEMENT S{j}"
        assert page.startswith(tag) and page.endswith(f"S{j}")
    return output


def twin(page):
    for record in E["thermal"]:
        nums = [record[k] for k in ("peak_xyz_nm", "lateral_height_rms_nm",
                "vertical_height_rms_nm", "twice_lateral_vertical_product_nm2", "height_rms_nm")]
        _, lateral, vertical, cross, total = nums
        assert isclose(lateral**2 + vertical**2 + cross, total**2, abs_tol=1e-12)
        printed = str(record["hold_duration_s"]) + " " + " ".join(f"{x:.3f}" for x in nums)
        assert printed in page, printed
    a, b = E["thermal"]
    assert f"{b['height_rms_nm']-a['height_rms_nm']:.3f}" in page
    assert f"{E['images']['shared_prefix_pixels']:,}" in page
    assert f"{E['images']['raster_change_rms_nm']:.3f}" in page
    assert f"{3 * 961 + 128**2:,}" in page
    for q in (1, 2, 4):
        assert f"{272-8-96-4-4*q-128*.1375:.1f}" in page


# Chronological tuples use zero-based local rows and absolute column indices.
FOLD = {
    16: (0,5,4,6,8,10,11,14,15,13,12,9,7,2,3,1),
    15: (0,5,4,6,8,9,12,14,13,11,10,7,2,3,1),
    31: (3,2,4,6,8,10,12,14,16,21,20,22,24,26,28,30,29,27,25,23,18,19,17,15,13,11,9,7,5,0,1)
}
FINAL = (0,2,4,6,11,13,12,14,16,18,20,22,24,26,28,30,29,27,25,23,21,19,17,15,10,8,9,7,5,3,1)


def order(m):
    return tuple(range(0, m, 2)) + tuple(reversed(range(1, m, 2)))


def certify(m):
    """Enumerate the directed orders, discarding disconnected remaining rows."""
    def score(indices):
        return abs(4*sum(j*x for j, x in enumerate(indices)) - m*(m-1)**2)

    def visit(sequence, pending):
        if not pending:
            yield score(sequence)
            return
        if any(b-a > 2 for a, b in pairwise(pending)):
            return
        for i, row in enumerate(pending):
            if not sequence or abs(sequence[-1]-row) <= 2:
                yield from visit((*sequence, row), pending[:i]+pending[i+1:])

    costs = list(visit((), tuple(range(m))))
    assert min(costs) == score(order(m))
    return len(costs), min(costs)


def path(m, name):
    rows = FOLD[m] if name in ("Compact", "Folded") else (
        order(m) if name == "Out and back" else tuple(range(m)))
    xy = []
    for i, y in enumerate(rows):
        columns = FOLD[31] if name == "Folded" else tuple(range(31))
        if i % 2 and name != "Forward":
            columns = columns[::-1]
        if name == "Compact" and m % 2 and i == m-1:
            columns = FINAL
        xy.extend((x, 2*y + 16-m) for x in columns)
    assert len(set(xy)) == len(xy) == m*31
    return xy


def projected(xy, mode=None, gap=0.0):
    n = len(xy)
    def delay(i):
        if mode == "cap":
            count = int(gap * 100)
            first = (n-count+1)//2
            return .010 * min(count, max(0, i-first+1))
        if mode == "split":
            return gap if i >= 248 else 0
        return gap*i/(n-1) if mode == "even" else 0
    t = [i*D + delay(i) for i in range(n)]
    mean = fmean(t)
    residual = [v-mean for v in t]
    q0 = fsum(v*v for v in residual)
    for axis in zip(*xy):
        a = fmean(axis)
        slope = fsum(v*(x-a) for v, x in zip(residual, axis)) / fsum((x-a)**2 for x in axis)
        residual = [v-slope*(x-a) for v, x in zip(residual, axis)]
    q = fsum(v*v for v in residual)
    return q, q/q0


def geometry(page):
    for m, spec in [(16, (2262, 128)), (15, (1534, 112))]:
        assert certify(m) == spec
        assert f"{spec[0]:,}" in page and str(spec[1]) in page
    for name in ("Forward", "Serpentine", "Out and back", "Compact", "Folded"):
        pairs = [path(m, name) for m in (16, 15)]
        retained = [100*projected(xy)[1] for xy in pairs]
        fractions = [f"{x:.0f}%" if min(abs(x),abs(x-100)) < 1e-8 else f"{x:.2f}%" for x in retained]
        steps = [22.4*hypot(x-u,y-v) for p in pairs for (x,y),(u,v) in pairwise(p)]
        table = " ".join([name, *fractions, f"{sum(steps)/1000:.2f}", f"{max(steps):.1f}"])
        assert table in page, table
    readme = (ROOT / "README.md").read_text()
    for mode in ("end", "even", "split", "cap"):
        q, _ = projected(path(15, "Out and back"), mode, 2)
        assert f"{q:,.1f}" in page
        q1, _ = projected(path(16, "Out and back"), mode, 2)
        assert f"{q1:,.2f} | {q:,.2f}" in readme
    assert f"{464*D:.3f}" in page and f"{464*D+2:.3f}" in page
    assert f"{146.4-4*2-2*2:.1f}" in page
    move_ms = 2 * 1000 * sqrt(89.6e-9 / .6)
    assert abs(1000*D-1.5-move_ms-1.889) < 0.0005


def coverage(depart, n):
    first = depart + 2 + D/2
    last = first + D*(n-1)
    alert = ceil(depart+5+n*D-1e-10)+.1
    timely = {u for u in range(96, 233) if alert-u <= 84}
    return alert, {u for u in timely if u < last}, {u for u in timely if u <= first}


def clocks(page):
    one = [coverage(96+1.25*r, 961) for r in range(1,128)]
    for j, maximum in ((1, 80), (2, 77)):
        assert max(len(v[j]) for v in one) == len(one[87][j]) == maximum
        assert f"{maximum}/137 ({maximum/137:.1%})" in page
    assert one[87][1] == set(range(132,212))
    assert one[87][0] == 215.1
    last = 264-.1375-(1.25-.1375)/256
    assert last - (104+1.25*ceil((215.1+2-104)/1.25)) > 20
    period = 39/32
    full = set(range(96, 233))
    second = coverage(96+108*period+4+496*D,465)
    assert second == (241.1, set(range(158,233)), set(range(158,233)))
    for r, limit, whole in ((62,175,173), (49,159,157)):
        first = coverage(96+r*period,496)
        assert max(first[1]) == limit and max(first[2]) == whole
        assert all(first[j] | second[j] == full for j in (1,2))
    index = ceil((second[0]+2-108)/period)
    row = 108+index*period
    final = 264-.1375-(period-.1375)/256
    assert index == 111 and f"{row:.5f}" in page and f"{final-row:.3f}" in page
    original_issues = (coverage(96+61*period,496)[0], coverage(96+119*period+4+496*D,465)[0])
    assert original_issues == (178.1, 255.1)
    assert f"{final-original_issues[1]:.3f}" == "8.758"
    assert f"{(128-index)*(period-.1375):.3f}" in page
    # This fixed-split bound uses an ideal two-sided test and a true 2% risk.
    capacity = lambda n: 84-ceil(3+(n-.5)*D)
    a, b = map(capacity, (496,465))
    assert (a,b) == (78,79)
    normal = NormalDist()
    c = normal.inv_cdf(.99)

    def power(*ns):
        d = .06*sqrt(sum(D**2*n*(n**2-1)/12 for n in ns))/.25
        return normal.cdf(d-c)+normal.cdf(-d-c)

    u,v,w = power(496),power(465),power(496,465)
    assert u+v > w
    bound = ((137-b)*u+(137-a)*v+(a+b-137)*w)/137
    assert abs(bound-.79072634) < 1e-8
    assert f"{bound:.1%}" in (ROOT / "README.md").read_text()
    # The four 14B wait placements share issue times even when their last readings differ.
    for r in (50,62):
        period = 152/128
        for g in (0,2):  # Delay through the final read. The remaining wait is charged at the end.
            departure = (96+r*period, 96+107*period+6+496*D)
            n = (496,465)
            first_samples = [t+2+D/2 for t in departure]
            last_samples = [s+(k-1)*D+g for k,s in zip(n,first_samples)]
            issues = [ceil(t+7+k*D-1e-10)+.1 for k,t in zip(n,departure)]
            assert issues == ([165.1,241.1] if r==50 else [179.1,241.1])
            assert all(any(u<=s and a<=u+84 for s,a in zip(first_samples,issues)) for u in full)
            assert all(any(u<e and a<=u+84 for e,a in zip(last_samples,issues)) for u in full)
    index = ceil((issues[-1]+2-112)/period)
    row = 112 + index*period
    final = 264-.1375-(period-.1375)/256
    assert index == 111 and f"{row:.4f}" in page and f"{final:.4f}" in page
    assert f"{final-row:.3f}" in page and f"{(128-index)*(period-.1375):.2f}" in page


def exact_upper(k, n):
    lo, hi = 0., 1.
    for _ in range(55):
        p = (lo+hi)/2
        prob = fsum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if prob > .05:
            lo = p
        else:
            hi = p
    return hi


def audit(page):
    assert E["12B_digest"] == "95304079dbd32f10f09393d4070008c3d59e5cc77c239ee0f0fc41bd1c7ed0e2"
    t = E["warning_time"]
    assert t["between_laws_disagreements"] == 0
    for law in ("alternating","persistent"):
        x = t[law]
        assert [x[k] for k in ("timely","premature","late","no_issue")] == [358,4,36,2]
        assert x["successful_issue_s"]["255.1"] == {"count":179,"specimen_addresses_remaining":923}
        assert x["successful_issue_s"]["178.1"]["count"] == 179
        for r in E["controls"]:
            if ((r["method"] == "bayes" and r["arm"] in ("two_tri", "two_fold")) or
                    (r["method"] == "weak_tilt" and r["threshold"] != "100:1")):
                assert str(r[law]) in page
    for r in E["risk"]:
        assert abs(exact_upper(r["false"],r["n"])-r["upper95"]) < 1e-12
    assert "7.17%" in page
    for r in E["contrasts"]:
        diff = r["hits"]-r["rival"]
        assert diff == r["gains"]-r["losses"] and diff/400 == r["gain"]
    assert {k for k,v in E["flags"].items() if v} == {"sensitivity"}


def measured(page):
    data = STUDIES["measured"]
    assert data["sessions"] == 1 and data["license"] == "cc-by-4.0"
    assert data["complete_sha256"] == "b292fceb3e2475a4ba2c7ad4e8d7ec7a64fb0f737f066b93546e035eb0fc94ee"
    records = {d["method"]: d for d in data["table"]}
    for key in ("last","prefix_setup","prefix_running"):
        rec = records[key]
        assert rec["available"] == "40"
        assert int(rec["current_points"]) == (0 if key == "last" else 450)
        assert f"{float(rec['MAE_nm']):.3f}" in page
    for claim in data["comparisons"]:
        other = records[claim["strongest"]]
        diff = float(other["MAE_nm"]) - float(records[claim["method"]]["MAE_nm"])
        assert abs(diff-claim["average_advantage_nm"]) < 1e-12
    assert [c["passes"] for c in data["comparisons"]] == [False, True, False]


def controls(page, name):
    d = STUDIES[name]
    key = "/".join(d["nominee"])
    rows = d["controls"]
    assert not d["operational_gate"] and not d["passed_absolute"]
    assert d["passed_clean"] and d["passed_timing"] and d["maximum_processing_s"] < .1
    if name == "13B":
        assert d["complete_sha256"] == "f4b41dfb4e7c6e4dd7c947162dbf62ec54137e3998b1cef9f442cb4ae5410957"
        assert key == "conditional/bayes" and len(rows) == 260 and d["test"] == 512
        labels = ("Ramp","Sweep","Ramp with lag","Sweep with lag")
    else:
        assert d["complete_sha256"] == "f2d3d99086e42c60e4ddc19dea1f61e0fd4d5f55646eaf3645dd2a989e49bde5"
        assert key == "cap2/fusion" and len(rows) == 312 and d["test"] == 576
        labels = ("Reset","Reset with lag","Ramp","Ramp with lag")
    assert d["train"] == 176 and d["calibrate"] == 640
    assert ceil(321*(1-d["fpr"])) == (317 if name=="13B" else 315)
    assert len(d["risks"]) == 6
    for r in d["risks"]:
        assert abs(exact_upper(r["count"],r["n"])-r["upper95"]) < 1e-12
    risk = max(r["upper95"] for r in d["risks"])
    assert risk < .05 and f"{risk:.2%}" in page
    assert isclose(rows[key][-1], risk)
    for i, law in enumerate(d["targets"]):
        r = next(x for x in d["sensitivity"] if x["law"] == law)
        n, k = d["test"], r["ready"]
        assert k == rows[key][i] and k <= n
        assert isclose(1-exact_upper(n-k,n), r["lower95"],abs_tol=1e-12)
        assert isclose(k/n,r["sensitivity"])
        printed = [labels[i], str(k), f"{k/n:.2%}", f"{r['lower95']:.2%}"]
        def best(*codes):
            return max(v[i] for model,v in rows.items() if model.split("/")[0] in codes)
        if name == "13B":
            printed.append(str(best("fixed","fixed49","fixed_alt","old")))
            assert r["lower95"] < .80 < r["sensitivity"]
        else:
            printed.extend(str(best(code)) for code in ("idle2","stretch2","gap2"))
            assert (r["lower95"] > .80) == (i < 2)
            assert r["late_issue_after225"] > .5*k
        assert " ".join(printed) in page, printed
        for c in (z for z in d["contrasts"] if z["law"] == law):
            assert c["ours"] == k and c["hits"] == rows[c["best"]][i]
            assert k-c["hits"] == c["gains"]-c["reversals"]
            assert isclose((k-c["hits"])/n, c["gain"])


def effects(page):
    d = STUDIES["14B"]
    models = d["controls"]
    methods = {"fusion":"Lag-adjusted profile", "fusion_white":"Profile without lag adjustment",
               "bayes":"Bayesian, unknown onset", "degenhardt_bayes":"Two passes, Bayesian [1]",
               "pair_energy":"Joint innovation [2]", "belikov_pair":"Velocity observer, joint [3]",
               "belikov_conditional":"Velocity observer, conditional [3]"}
    for key,label in methods.items():
        x = models["cap2/"+key]
        row = " ".join([label,*map(str,x[:4]),f"{x[-1]:.2%}"])
        assert row in page, row
    assert models["idle2/fusion"][:4] == [267,225,228,193]
    assert "267, 225, 228 and 193" in page
    assert "76.83" == f"{1000*d['maximum_processing_s']:.2f}"
    for code, counts in {"idle2":[267,225,228,193], "stretch2":[471,458,404,385],
                         "gap2":[491,480,434,425],"cap2":[491,484,435,423]}.items():
        assert models[code+"/fusion"][:4] == counts
        assert "| "+" | ".join(map(str,counts))+" |" in (ROOT/"README.md").read_text()
    best_valid = max(v[3] for key,v in models.items() if key.startswith("idle2/") and v[-1] < .05)
    assert best_valid == 206 and str(best_valid) in page
    assert f"{models['idle2/ramp_profile'][-1]:.2%}" in page
    contrasts = [x for x in d["contrasts"] if x["group"] == "paid_tail"]
    assert all(x["min_bin_exact"] > .1 for x in contrasts)
    assert d["groups"]["paid_tail"]["relative_robust"]
    assert not d["groups"]["ordinary"]["relative_robust"]
    for group in ("paid_tail","ordinary"):
        assert f"{d['groups'][group]['min_bin_exact']*100:.2f}" in page
    lagged = next(r for r in contrasts if r["law"] == "lag_slow")
    assert lagged["gains"] == 232 and lagged["reversals"] == 20
    assert all(f"{v*100:.2f}" in page for v in [lagged["gain"], *lagged["boot"]])
    for family in ("harsh_late","transfer_early"):
        r = [v for v in d["risks"] if v["family"] == family]
        assert [a["law"] for a in r] == ["clean","tilt","quiet_lag"]
        assert [a["count"] for a in r] == ([5,5,8] if family=="harsh_late" else [2,2,3])


def transfer(page, timing):
    """Read only aggregate sensitivity tests. No simulated subjects are opened."""
    data = json.loads((ROOT / "transfer.json").read_text())
    readme = (ROOT / "README.md").read_text()
    assert data["complete_sha256"] == "7a4b62ac25e3101e8c4c23738d9b6b22d8bc7ec488d5f6de4f21d8e6c3e771e8"
    assert data["source_sha256"]["clock.csv"] == STUDIES["14B"]["source_sha256"]["table.csv"]
    assert data["frozen_thresholds"]["cap2/fusion"] == STUDIES["14B"]["cutoff"]
    assert data["holder_count"] == 384
    assert data["audit"]["holders"] == 384 and data["audit"]["invalid"] == 0
    assert data["audit"]["stress_pass_count"] == 0
    elapsed = 1000*data["audit"]["peak_seconds"][0]
    assert elapsed > 100 and f"{elapsed:.2f}" in timing
    assert set(data["frozen_thresholds"]) == set(data["controls"])
    assert set(data["controls"]) <= set(STUDIES["14B"]["controls"])
    assert len(data["controls"]) == 115
    controls = {k:dict(zip(data["fields"],v,strict=True)) for k,v in data["controls"].items()}
    for r in data["risk"]:
        assert abs(exact_upper(r["errors"],r["n"])-r["upper"]) < 1e-12
    for arm in ("cap2","idle2","stretch2","gap2","gap0"):
        for law in set(data["negative_for_stress"].values()):
            r = [v for v in data["risk"] if v["clock"] == arm and v["law"] == law]
            assert len(r)==2 and sum(v["n"] for v in r)==384
            assert sum(v["errors"] for v in r)==controls[arm+"/fusion"][law+"_alarms"]
    for r in data["paired"]:
        law = r["law"]
        for key, arm in [("cap","cap2"),("tail","idle2"),("uniform","stretch2"),
                         ("hold","gap2"),("gapless","gap0")]:
            assert r[key] == controls[arm+"/fusion"][law+"_hits"]
        assert r["cap"]-r["tail"]==r["wins"]-r["losses"]
        assert isclose((r["wins"]-r["losses"])/384, r["net"])
        label = data["negative_for_stress"][law]
        worst = max(x["upper"] for x in data["risk"] if x["clock"]=="cap2" and x["law"]==label)
        assert isclose(worst, r["risk_upper"])
        assert isclose(1-exact_upper(384-r["cap"],384), r["power_lower"], abs_tol=1e-12)
        assert r["screen"] is False and (worst >= .05 or r["power_lower"] <= .80)
        if law in ("slow","lag_reset"):
            assert f"{worst:.2%}" in page
        if law in ("slow","powerless"):
            for key in ("net","lo95","hi95"):
                assert f"{abs(r[key])*100:.2f}" in readme
    required = data["audit"]["min_hits"]
    assert required == 321 and 1-exact_upper(384-required,384) > .8
    assert 1-exact_upper(385-required,384) <= .8
    for size, allowed in zip((179,205),data["audit"]["max_family_false_alarms"],strict=True):
        assert exact_upper(allowed,size) < .05 <= exact_upper(allowed+1,size)
    best = max(x[k+"_hits"] for x in controls.values() for k in data["negative_for_stress"])
    assert best == 320 and str(best) in page and str(required) in page
    assert controls["gap2/bayes"]["lag_reset_hits"] == best
    print_rows = ("clean_alarms","quiet_lag_alarms","decay_alarms","bias05_alarms",
                  "slow_hits","held_slow_hits","powerless_hits","half_ramp_hits","lag_slow_hits")
    for name in print_rows:
        values = [controls[k+"/fusion"][name] for k in ("cap2","idle2","stretch2","gap2")]
        assert "| "+" | ".join(map(str,values))+" |" in readme, name
    for phrase in ("Study 14C", "384 new simulated holders","14 false warnings","19 with lag",
                   "49 false warnings","304 to 81 versus 181","273 warnings","270 for capped spacing"):
        assert phrase in page, phrase


def latest_restart(page):
    d = EXTRA["16C"]
    assert d["closure"] == "46c6dd515b96ab3119fbc53d6671cd2cd7c647f8c7162565c66537ab998bc257"
    assert (d["setup"], d["calibrate"], d["test"], d["challenge"]) == (512,2048,4096,512)
    assert d["target"] == 1 and d["bootstrap"] == 10000 and d["actionable_s"] == 5
    def calibration_tail(k):
        return 12*fsum(comb(2048, j)*.01**j*.99**(2048-j) for j in range(k))
    assert d["rank"] == 10 and calibration_tail(10) < .05 < calibration_tail(11)
    for panel, summary in (("test","primary"), ("shift","stress")):
        a = d["summary"][summary]
        n = d[panel] if panel == "test" else d["challenge"]
        checks = d["support"][panel]
        assert checks["n"] == checks["observed_floor_matches"] == n
        assert checks["preceding_witnesses"] == checks["certified_by_prefix"] == n
        assert a["at_floor"] == n and a["below_floor"] == a["failed_conflicts"] == 0
        assert min(checks["smallest_accepted_margin_nm"], checks["smallest_preceding_margin_nm"]) > checks["max_support_perturbation_nm"]
        rows = d[panel+"_results"]
        assert all(r["n"] == n and r["deferred"] == 0 for r in rows.values())
        assert rows["observer"]["mean_wait_s"] == rows["mechanics_floor"]["mean_wait_s"]
        assert rows["observer"]["fail"] == 0 and rows["observer"]["worst_nm"] < 1
        assert isclose(rows["observer"]["mean_wait_s"]-rows["oracle"]["mean_wait_s"],a["oracle_gap"])
        # Successful repeats / charged time must imply one common preceding duration.
        durations = [3600*(1-r["fail"]/n)/r["valid_per_hr"]-r["mean_wait_s"]-256 for r in rows.values()]
        assert min(durations) > 0 and max(durations)-min(durations) < 1.e-8
    readme = (ROOT / "README.md").read_text()
    rows = d["test_results"]
    for name in ("command","fixed414","four","fixed_rate","observer","empirical15",
                 "cap_decay_history","cap_hybrid","oracle"):
        r = rows[name]
        values = f"| {r['mean_wait_s']:.3f} | {r['fail']} | {r['valid_per_hr']:.3f} |"
        assert values in readme, (name,values)
    assert isclose(1-.05**(1/4096), rows["observer"]["upper95"])
    assert rows["observer"]["upper95"] < .000732
    for r in d["comparisons"]:
        if r["candidate"]=="observer" and r["fastest"]=="four":
            assert all(f"{r[k]:.4f}" in readme for k in ("valid_gain_per_hr","gain_lo","gain_hi"))
        if r["candidate"]=="cap_hybrid" and r["fastest"]=="cap_decay_history":
            assert not r["over_five"] and r["valid_gain_per_hr"] < 0
    labels = {"four":"Earlier four-probe bound","fixed_rate":"Conservative rate",
              "observer":"Four-probe observer", "cap_decay_history":"Empirical history",
              "cap_hybrid":"Hybrid"}
    for key, label in labels.items():
        r = rows[key]
        printed = f"{label} {r['mean_wait_s']:.3f} {r['fail']} {r['worst_nm']:.3f} {r['valid_per_hr']:.3f}"
        assert printed in page, printed
    for ref in ("four", "fixed_rate"):
        contrast = next(c for c in d["comparisons"] if c["candidate"]=="observer" and c["fastest"]==ref)
        assert contrast["slower"] == 0 and contrast["faster"]+contrast["ties"] == 4096
        assert contrast["seconds"] == rows[ref]["mean_wait_s"]-rows["observer"]["mean_wait_s"]
        assert contrast["over_five"] == (ref=="four")
        assert all(f"{contrast[k]:.3f}" in page for k in ("seconds","lo95","hi95"))
    assert d["summary"]["primary"]["conditional_pass"] and not d["summary"]["primary"]["hybrid_pass"]
    assert f"{d['summary']['primary']['oracle_gap']:.3f}" in page
    assert rows["cap_hybrid"]["fail"]-rows["cap_decay_history"]["fail"] == 7
    assert rows["cap_hybrid"]["valid_per_hr"] < rows["cap_decay_history"]["valid_per_hr"] < rows["observer"]["valid_per_hr"]
    shifted = d["shift_results"]
    assert [shifted[k]["fail"] for k in ("cap_decay_history","cap_hybrid")] == [142,137]
    assert shifted["noise_HF"]["mean_wait_s"] == shifted["noise_observer"]["mean_wait_s"]
    for key in ("observer","HF","noise_observer","noise_HF"):
        assert shifted[key]["fail"] == 0 and f"{shifted[key]['mean_wait_s']:.3f}" in page
    assert "142 and 137" in page and "mK" in page


def response_clock(page):
    d = EXTRA["15T"]
    assert d["closure"] == "16fe5524154c6f71db326aa1bed608ce0b2d29a5284c57606b139f0b1d718932"
    assert (d["train"],d["calibrate"],d["test"]) == (176,1024,512)
    assert d["nominee"]==["cap105","fusion"] and len(d["controls"]) == 234
    P = 152/128
    end = 264-.1375-(P-.1375)/256
    last = 112+111*P
    assert end-last >= 20 and end-last-P < 20 and f"{last:.4f}" in page
    for row, issue, first_row in [(104,237.1,110),(105,238.1,111),(107,241.1,113)]:
        assert issue == ceil(112 + row*P + 1)+.1
        assert first_row == ceil((issue+5-112)/P)
        assert f"{end-112-first_row*P:.3f}" in page
        assert f"{last-issue:.4f}" in page
    assert d["closure"] in (ROOT/"README.md").read_text()
    assert len(d["quiet"]) == 10
    upper = max(x["upper95"] for x in d["quiet"])
    for x in d["quiet"]:
        assert abs(exact_upper(x["count"],x["n"])-x["upper95"]) < 1e-12
    assert upper < .05 and f"{upper:.2%}" in page
    labels = ["Reset","Reset with lag","Ramp","Ramp with lag"]
    for i, law in enumerate(d["targets"]):
        def count(arm, t):
            return next(r["ready"] for r in d["response"] if r["arm"]==arm and r["seconds"]==t and r["law"]==law)
        row = next(x for x in d["summary"] if x["law"] == law)
        assert row["ready"] == count("cap105",5) == d["controls"]["cap105/fusion"][i]
        assert row["ready"] < .8*512 and row["possible"] == (501 if i<2 else 512)
        assert isclose(row["lower95"],1-exact_upper(512-row["ready"],512),abs_tol=1.e-12)
        assert 0 <= row["premature"] <= 2
        if i == 3:
            assert row["ready"] == 344 and row["premature"] == 2 and 344+2+65+101 == 512
        assert count("cap105",2) == count("cap105",5)
        assert count("cap104",6) == count("cap104",5)
        for arm in ("cap105","cap107","cap104","stop105"):
            assert count(arm,5) == d["controls"][arm+"/fusion"][i]
        comp = next(r for r in d["comparisons"] if r["law"] == law and r["group"] == "existing_clock")
        assert comp["best"] == "cap107/bayes"
        assert comp["hits"] == max(v[i] for name,v in d["controls"].items() if name.startswith("cap107/"))
        assert comp["gain"] == (comp["ours"]-comp["hits"])/512 == (comp["gains"]-comp["reversals"])/512
        best_pause = max(v[i] for key,v in d["controls"].items() if key.startswith("stop105/"))
        assert best_pause >= count("stop105",5) > count("cap105",5)
        line = (f"{labels[i]} {comp['ours']} {comp['hits']} {100*comp['gain']:.2f} "
                f"[{100*comp['boot'][0]:.2f}, {100*comp['boot'][1]:.2f}] {best_pause}")
        assert line in page, line
    for k in (2,5):
        a = [r["ready"] for r in d["response"] if r["arm"]=="cap105" and r["seconds"]==k]
        b = [r["ready"] for r in d["response"] if r["arm"]=="cap107" and r["seconds"]==k]
        changes = [u-v for u,v in zip(a,b,strict=True)]
        assert (min(changes),max(changes)) == ((-7,13) if k==2 else (205,242))
    assert d["groups"]["existing_clock"]["relative_robust"]
    readme = (ROOT/"README.md").read_text()
    for arm,delta in [("cap107",2),("cap107",5),("cap105",5),("cap105",6),("cap104",6),("stop105",5)]:
        xx = [int(next(r["ready"] for r in d["response"] if r["arm"]==arm and
                       r["seconds"]==delta and r["law"]==law)) for law in d["targets"]]
        assert "| "+" | ".join(map(str,xx))+" |" in readme
    for missing in ("-7", "205", "242", "139", "344"):
        assert missing in page
    assert not d["groups"]["all"]["relative_robust"]
    assert f"{d['groups']['existing_clock']['min_envelope_lower']*100:.2f}" in page


def longer_pause(page):
    d = NOISY["17P"]
    assert d["closure"] == "aacb55d709f1c45ea22f106a4fb452ebfb35975316798304e7c7b8e0bc4633f7"
    assert d["nominee"] == ["stop4103","fusion"]
    controls = d["two_second_policy_counts"]
    assert len(controls) == 78
    assert {n.split("/")[0] for n in controls} == {"cap2104","stop2104"}
    assert len(d["comparisons"]) == 4
    for r in d["comparisons"]:
        i = d["co_primary"].index(r["law"])
        assert r["hits"] == max(x[i] for x in controls.values()) == controls[r["best"]][i]
        assert r["ours"]-r["hits"] == r["gains"]-r["reversals"] == r["gain"]*512
        assert r["boot"][0] < 0 < r["boot"][1] < .10
    guide = (ROOT / "README.md").read_text()
    assert d["closure"] in guide
    for row in d["comparisons"]:
        lo, hi = row["boot"]
        printed = f"| {row['ours']} | {row['hits']} | {100*row['gain']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |"
        assert printed in guide.replace("−","-"), printed
    gains = [r["gain"] for r in d["comparisons"]]
    assert f"{100*min(gains):.2f}" in page and f"{100*max(gains):+.2f}" in page
    assert d["stress"]["powerless"] == 7 and d["stress"]["slow"] == 397
    assert not d["diagnostics"]["relative_nominal"]
    assert "7/512" in page and "17P" in page


def bounded_restart(page):
    d = NOISY["18N"]
    assert d["closure"] == "c1fca621715eaf16a1981bcb01f0f66de287d04300b4775259c3943f1973ceeb"
    labels = {"regular1":"Standard, ±1", "regular3":"Standard, ±3",
              "novel1":"Irregular, ±1", "novel_high":"Irregular, fixed +1",
              "novel_low":"Irregular, fixed -1"}
    guide = (ROOT / "README.md").read_text()
    assert d["closure"] in guide
    assert set(d["panels"]) == set(labels) == set(d["summaries"])
    assert len(d["support"]) == 40
    assert sum(r["issued"] for r in d["support"]) == 28672
    for r in d["support"]:
        assert r["over1_prefix"] == r["over1_first"] == 0
        assert r["max_prefix_nm"] <= 1 and r["min_bound_minus_prefix_nm"] > 0
    for tag, panel in d["panels"].items():
        rows = panel["archive"]
        ab = panel["audit"]
        summary = d["summaries"][tag]
        n = 1024 if tag.startswith("regular") else 512
        assert len(rows) == 15 and len(panel["contrasts"]) == 8
        assert ab["episodes"] == summary["n"] == n and ab["valid_protected"] == 8*n
        assert ab["blocked"] == ab["invalid"] == summary["failures"] == 0
        assert ab["max_perturbation_K"] <= (.003 if tag=="regular3" else .001) + 1e-12
        assert summary["conflicts"] == summary["matched_box"] == 0
        candidate = rows["combined"]
        ref = rows["union_control"]
        for name, row in rows.items():
            assert row["n"] == n and row["defer"] == 0
            seconds = ab["prior_duration_s"] + n * (256+row["mean_s"])
            assert isclose(row["valid_per_hr"],3600*(n-row["fail"])/seconds)
            if name=="combined":
                assert seconds == ab["total_charged_s"]
            if name in {"four","HF","observer16","command18","screen18",
                        "union_control","shared_lag","combined"}:
                assert row["max_nm"] <= 1 and row["fail"] == 0
        for name, c in panel["contrasts"].items():
            assert c["faster"]+c["same"]+c["slower"] == n
            assert c["mean_seconds"] == rows[name]["mean_s"]-candidate["mean_s"]
            assert isclose(c["mean_extra_valid_per_h"],candidate["valid_per_hr"]-rows[name]["valid_per_hr"],abs_tol=1e-12)
        lead = panel["contrasts"]["union_control"]
        lag = panel["contrasts"]["shared_lag"]
        assert lead["faster"] == ab["strict_combined_improvements"]
        assert lead["same"] == ab["union_alone"] + ab["shared_ties"]
        assert lead["slower"] == lag["slower"] == 0
        assert lag["faster"] == ab["union_alone"]
        assert summary["pass_primary"] == ab["verdict"] == (tag!="regular3")
        assert (lead["lo95"]>2 and lead["rate_lo"]>0) == ab["verdict"]
        assert summary["mean_extra_over_box"] == candidate["mean_s"]-rows["box"]["mean_s"]
        fraction = lead["mean_seconds"]/(ref["mean_s"]-rows["box"]["mean_s"])
        assert isclose(fraction,ab["union_fraction"])
        line = f"{labels[tag]} {lead['mean_seconds']:.3f} [{lead['lo95']:.3f}, {lead['hi95']:.3f}]"
        assert line in page, line
        means = [rows[k]["mean_s"] for k in ("union_control","shared_lag","combined")]
        tablestr = "| "+f"{n:,} | "+" | ".join(f"{x:.3f}" for x in means)+" | "+line[len(labels[tag])+1:]+" |"
        assert tablestr in guide, tablestr
        if tag == "regular1":
            assert f"{100*ab['union_fraction']:.1f}%" in guide
    main = d["panels"]["regular1"]
    earlier, same = (main["contrasts"][k] for k in ("union_control","shared_lag"))
    rows = main["archive"]
    combined = rows["combined"]
    assert earlier["faster"] == 921 and earlier["same"] == 103
    assert same["same"] == 1020 and same["mean_seconds"]*1024 == 7
    assert d["panels"]["regular3"]["audit"]["union_alone"]==271
    for k in ("combined","shared_lag","union_control","decay"):
        assert f"{rows[k]['mean_s']:.3f}" in page
    for k in ("combined","union_control"):
        assert f"{rows[k]['valid_per_hr']:.4f}" in page
    for k in ("mean_extra_valid_per_h","rate_lo","rate_hi"):
        assert f"{earlier[k]:.5f}" in page
    assert f"{earlier['mean_extra_valid_per_h']/rows['union_control']['valid_per_hr']:.2%}" in page
    assert f"{1-.05**(1/1024):.3%}" in page
    assert f"{d['summaries']['regular1']['mean_extra_over_box']:.3f}" in page
    assert rows["decay"]["fail"] == 304 and rows["decay_plus2"]["fail"] == 210
    assert d["panels"]["novel_high"]["archive"]["decay"]["fail"] == 0
    assert d["panels"]["novel_low"]["archive"]["decay"]["fail"] == 256
    assert all(text in page for text in ("921","103","1,020","304","256 of 512","271"))


def reporting(page):
    """Check signed aggregate comparisons only, including the changed clock and sign."""
    old, new = REPORT["19S"], REPORT["19C"]
    assert old["closure"] == "b1af58f45b69f1344af8f35356b2373f87c2f0c967e970c154059e82b4b8d394"
    assert new["closure"] == "36ab762afb48f955884c65e25043c1a264d1029c3298507918da84e93a5ec12c"
    readme = (ROOT/"README.md").read_text()
    assert old["closure"] in readme and new["closure"] in readme
    for study, reports in (("19S",old), ("19C",new)):
        modern = study == "19C"
        for panel, rec in reports["panels"].items():
            rows, summary = rec["methods"], rec["summary"]
            assert summary["n"] == (512 if panel.startswith("regular") else 256)
            assert summary["conflicts"] == 0
            assert len(rows)==(14 if modern else 33)
            n = summary["n"]
            for row in rows.values():
                assert row["n"]==n and row["max_nm"] <= 1
                if modern:
                    assert row["fail"] == row["deferred"] == 0
                    billed = summary["warm_mean"]+row["mean_wait_s"]+256
                    assert isclose(3600/billed,row["valid_per_h"])
                else:
                    assert row["failures"] == 0
                    assert isclose(row["mean_wait"]-rows["pooled"]["mean_wait"],row["lost_s"])
                    assert row["gate"] == (row["hi"] < 2 and row["p95"] <= 5)
            if modern:
                pair = next(x for x in rec["comparisons"] if x["candidate"]=="older_east" and x["control"]=="pooled")
                delay, upper, p95, passed = -pair["wait_saved"], -pair["lo"], pair["p95_extra"], pair["sparse_pass"]
                assert not summary["pass_gate"] and not summary["contra"] and not summary["total_failures"]
                assert len(rec["comparisons"]) == 15
                assert rows["pooled"]["reported_mean"] == 4*(1+summary["warm_mean"]+rows["pooled"]["mean_wait_s"])
                assert rows["east"]["reported_max"] == rows["older_east"]["reported_max"] == 18
                for q in rec["comparisons"]:
                    a,b = (rows[q[k]] for k in ("candidate","control"))
                    assert isclose(q["wait_saved"],b["mean_wait_s"]-a["mean_wait_s"])
                    assert isclose(q["rate_gain"],a["valid_per_h"]-b["valid_per_h"],abs_tol=1.e-12)
                    assert q["earlier"]+q["ties"]+q["later"] == n
                    if q["candidate"] in ("east","older_east","northeast","four_sparse") and q["control"]=="pooled":
                        # Recorded time saved is the negative of delay. Negate the LOW endpoint for the upper delay.
                        assert q["sparse_pass"] == (-q["lo"] < 2 and q["p95_extra"] <= 5)
                        assert not q["sparse_pass"]
            else:
                pair = rows["SE+NE"]
                delay, upper, p95, passed = pair["lost_s"], pair["hi"], pair["p95"], pair["gate"]
                assert rows["pooled"]["mean_values"] == 4*(2+rows["pooled"]["mean_wait"])
                assert rows["SE+NE"]["max_values"] == 18 and rows["NE"]["max_values"] == 9
                assert rows["SE+NE"]["gate"] == (panel != "regular3")
                assert rows["NE"]["gate"] == (panel=="regular1")
            title = "regular" if panel.startswith("regular") else "irregular"
            result = "Pass" if passed else "Fail"
            row = f"| {study} {title} {panel[-1]} mK | {n} | {delay:.3f} | {upper:.3f} | {p95} | {result} |"
            assert row in readme, row
    s = old["panels"]["regular1"]["methods"]
    current = new["panels"]["regular1"]
    c = current["methods"]
    diffs = {(r["candidate"],r["control"]):r for r in current["comparisons"]}
    assert f"{1-s['SE+NE']['mean_values']/s['pooled']['mean_values']:.2%}" in page
    assert s["SE+NE"]["same"] == 324 and "324/512" in page
    assert f"{s['pooled']['mean_values']:,.2f}" in page and f"{c['pooled']['reported_mean']:,.2f}" in page
    for key,label in (("NE","NE, cooling"),("SE+NE","SE+NE, cooling"),("SW+SE+NW+NE","Four, cooling")):
        x=s[key]
        line=f"19S {label} {x['mean_values']:.2f} {x['lost_s']:.3f} {x['hi']:.3f} {x['p95']} {x['worst']} Pass"
        assert line in page, line
    for key,label in (("older_east","SE+NE, cooling"),("east","SE+NE, split"),("northeast","NE, split"),("four_sparse","Four, split")):
        x=diffs[key,"pooled"]
        line=f"19C {label} {c[key]['reported_mean']:.2f} {-x['wait_saved']:.3f} {-x['lo']:.3f} {x['p95_extra']} {x['worst_extra']} Fail"
        assert line in page,line
    assert diffs["older_east","pooled"]["over_five"]==160 and "160/512" in page
    joint, earlier = diffs["complete","control"],diffs["control","before"]
    assert joint["earlier"]==2 and joint["ties"]==510 and joint["later"]==0
    assert joint["wait_saved"]*512 == 2 and joint["lo"] == joint["rate_lower"] == 0
    assert all(f"{c[k]['mean_wait_s']:.3f}" in page for k in ("single","control","direct","complete"))
    assert all(f"{earlier[k]:.3f}" in page for k in ("wait_saved","lo","hi"))
    assert all(f"{joint[k]:.4f}" in page for k in ("wait_saved","hi"))
    assert all(f"{joint[k]:.6f}" in page for k in ("rate_gain","rate_upper"))
    assert "1.453, 1.535" in page and "3.195, 3.422" in page
    short = next(r for r in old["panels"]["regular1"]["comparisons"] if r["name"]=="SE+NE")
    assert short["saved"] == s["simple_SE+NE"]["mean_wait"]-s["SE+NE"]["mean_wait"]
    assert all(f"{short[k]:.3f}" in readme for k in ("saved","lo","hi"))
    assert all(f"{s[name][key]:.3f}" in page for name in ("SE+NE","pooled") for key in ("mean_wait","valid_per_h"))
    assert new["panels"]["shift3"]["summary"]["verified"]==88


if __name__ == "__main__":
    first, restart, noisy, order_page, timing, profile, response, communication = pages()
    twin(first)
    measured(first)
    latest_restart(restart)
    bounded_restart(noisy)
    geometry(order_page)
    clocks(timing)
    audit(timing)
    controls(timing,"13B")
    controls(profile,"14B")
    effects(profile)
    transfer(profile,timing)
    response_clock(response)
    longer_pause(response)
    reporting(communication)
    print("PASS | eight optional pages, thermal histories, measured replay, counts, risk and timing, "
          "12B through 14C, 15T and 17P response and 16C and 18N restart comparisons, 19S and 19C reporting")
