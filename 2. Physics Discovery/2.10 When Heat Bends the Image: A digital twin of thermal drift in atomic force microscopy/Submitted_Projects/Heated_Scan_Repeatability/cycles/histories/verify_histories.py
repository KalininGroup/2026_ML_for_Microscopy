"""Offline arithmetic verification of the archived 15H records. Python 3.9+."""
import argparse
import ast
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import struct
import sys
import zipfile


# Pin the evidence used by this verifier, independently of its installation path.
DATA_SHA256 = {
    "checkpoints.csv": "dc9afd182a43a4eb04f567809662001ba87073e4095c3b1eb8acc9c4fa937781",
    "comparison.csv": "49a34d23f62f2e1515e0596bde2eda441e8d8e210e433ca9e166649551f39899",
    "episodes.jsonl": "86305837cdba8fcf2a8afea218e8533e6fc59c5750fc454de21a72ef4190dfa1",
    "heaters15.json": "37f8c802e0cc4492e9ee81cb986330c5d1dcf3b650a7f928064e3a02d4f607cc",
    "oracle.csv": "fb8619498c2e832b0007ff9bbd4ce7fa3408a90aa354f029c9d6e5fab420e16d",
    "outcomes.csv": "5cb2df602b57a81b9453eabf40d34c007efba0c21b4b5939ed9879e5393e86c4",
    "releases.csv": "afd3eb2594cbefa0c7a9ca7bd09cf0647e1a796d240dea3b0c7e1f907749e589",
    "scores.npz": "7de9d74ec0a57285a64785b140d76a42890a5a483bc744ad2259a9ae578219c5",
    "summary.json": "b461bb95afe076d3f60b2a3a54e08f9f4ee935bfef2c33f66b7054292b8682d4",
    "trained.json": "87a212affafc4850a4b46b4a2b5b0470b22d16918390ee16f327f28faaf30676",
    "training.csv": "fb835bc6888c6605bea8909e858a9660c27d365d8685d9a911a0c5e64584f515",
    "verification.json": "26054bd4b8a4b0e74d22f50c551c23c8f310c1040042734b4952f61ff8362361",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(x, y, label):
    require(math.isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-10),
            f"{label} differs ({x} versus {y})")


def read_scores(blob):
    """Only the five fixed, unpickled v1 NPY arrays in this pinned ZIP."""
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        def rows(name, dtype, shape, fmt):
            raw = archive.read(name + ".npy")
            require(raw[:8] == b"\x93NUMPY\x01\x00", name + " format")
            end = 10 + int.from_bytes(raw[8:10], "little")
            header = ast.literal_eval(raw[10:end].decode("ascii"))
            require(header == dict(descr=dtype, fortran_order=False, shape=shape),
                    name + " layout")
            require(len(raw)-end == shape[0]*struct.calcsize(fmt), name + " length")
            return list(struct.iter_unpack(fmt, raw[end:]))

        methods = [s.decode("utf-32-le").rstrip("\0")
                   for s, in rows("methods", "<U15", (16,), "<60s")]
        waits = rows("wait_s", "<i8", (768, 16), "<16q")
        peaks = rows("error_nm", "<f8", (768, 16), "<16d")
        faults = rows("errors", "|b1", (768, 16), "<16?")
        durations = [d for d, in rows("previous_duration_s", "<i8", (768,), "<q")]
        return methods, waits, peaks, faults, durations


@lru_cache(None)
def upper95(k, n):
    """Solve P[Binomial(n,p) <= k] = 0.05 for the one-sided upper limit."""
    if k == n:
        return 1.
    if k == 0:
        return -math.expm1(math.log(.05)/n)
    coeff = [math.log(math.comb(n, j)) for j in range(k+1)]
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo+hi)/2
        a, b = math.log(p), math.log1p(-p)
        cdf = math.fsum(math.exp(c+j*a+(n-j)*b) for j,c in enumerate(coeff))
        if cdf > .05:
            lo = p
        else:
            hi = p
    return hi


def verify(folder):
    inputs = {}
    for name, expected in DATA_SHA256.items():
        raw = (folder/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, f"SHA-256 mismatch in {name}")
        inputs[name] = raw

    def table(name):
        return list(csv.DictReader(io.StringIO(inputs[name].decode("utf-8"))))

    plan = json.loads(inputs["heaters15.json"])
    prior_check = json.loads(inputs["verification.json"])
    summary = json.loads(inputs["summary.json"])
    fit = json.loads(inputs["trained.json"])
    training = table("training.csv")
    n = plan["test"]
    require((plan["setup"], n, plan["target"]) == (512, 768, 1.), "Study size or target")
    require([int(r["id"]) for r in training] == list(range(512)), "Setup IDs")
    required = sorted(int(r["required"]) for r in training)
    require(fit["maximum"] == required[-1] and
            fit["percentile99"] == required[math.ceil(.99*511)], "Fixed wait calibration")
    for method, cut in fit["cuts"].items():
        smallest = min(float(r[method]) for r in training)
        require(cut == math.nextafter(smallest, -math.inf), "Calibration of "+method)
    require(fit == prior_check["setup"], "Setup receipt")

    methods, waits, peaks, faults, durations = read_scores(inputs["scores.npz"])
    episodes = [json.loads(s) for s in inputs["episodes.jsonl"].splitlines()]
    observed = table("releases.csv")
    oracle = table("oracle.csv")
    require(len(episodes) == len(observed) == len(oracle) == n, "Incomplete episodes")
    require(len(set(methods)) == 16 and methods[-1] == "oracle", "Method names")
    witnesses = {}
    for i, case in enumerate(episodes):
        row, truth, settings = observed[i], oracle[i], case["settings"]
        require(case["case"] == int(row["id"]) == int(truth["case"]) == i and
                settings["i"] == 512+i, f"Episode ID {i}")
        require(durations[i] == int(row["prior_s"]) == settings["profile"][-1][0],
                f"History duration {i}")
        action = case["chosen"]
        require(action["fixed"] == fit["maximum"] and action["fixed99"] == fit["percentile99"]
                and action["immediate"] == 0, f"Fixed controls {i}")
        require(action["HF"] == min(action["command"],action["four"]) and
                action["four"] <= action["four_now"] <= action["NE"], f"Release logic {i}")
        safe = int(truth["first_safe_s"])
        require(truth["monotone"] == "True", f"Unverified first-safe boundary {i}")
        for j, method in enumerate(methods):
            w, z = waits[i][j], peaks[i][j]
            expected = safe if method == "oracle" else int(row[method])
            require(w == expected and (method == "oracle" or action[method] == w),
                    f"Wait {i} {method}")
            require(0 <= w <= 1800 and math.isfinite(z) and z >= 0, f"Missing score {i} {method}")
            require((w < safe) == (z > 1.) == faults[i][j], f"Violation {i} {method}")
            if (i,w) in witnesses:
                same(witnesses[i,w],z,f"Same wait {i}")
            witnesses[i,w] = z
        same(truth["immediate_nm"], witnesses[i,0], f"Immediate peak {i}")

    boundary = table("checkpoints.csv")
    require(len(boundary) == 32, "Checkpoint count")
    for record in boundary:
        i, w = int(record["case"]), int(record["wait_s"])
        safe = int(oracle[i]["first_safe_s"])
        z = float(record["peak_nm"])
        require(w in (safe-1,safe) and (w < safe) == (z > 1.), f"Checkpoint {i}")
        same(z,record["proof_bound_nm"], f"Boundary {i}")
        if (i,w) in witnesses:
            same(z,witnesses[i,w],f"Checkpoint overlap {i}")
        witnesses[i,w] = z
    for item in prior_check["independent_peaks"]:
        same(item["peak"],witnesses[item["id"],item["wait"]],"Independent receipt peak")

    results = table("outcomes.csv")
    require([r["method"] for r in results] == methods, "Outcome order")
    columns = dict(zip(methods,zip(*waits)))
    stats = {}
    for j, method in enumerate(methods):
        y = columns[method]
        z = [r[j] for r in peaks]
        k = sum(r[j] for r in faults)
        a = sorted(y)
        idx, frac = divmod(.95*(n-1), 1.)
        q = a[int(idx)]*(1-frac) + a[int(idx)+1]*frac
        elapsed = sum(durations)+256*n+sum(y)
        stats[method] = dict(n=n,mean_wait_s=statistics.mean(y),median_wait_s=statistics.median(y),
            p95_wait_s=q,mean_overshoot_s=(sum(y)-sum(columns["oracle"]))/n,
            early_or_missing=k,missing=0,upper95=upper95(k,n),mean_peak_nm=statistics.mean(z),
            max_peak_nm=max(z),valid_pairs_h=3600*(n-k)/elapsed)
        for name,value in stats[method].items():
            same(value,results[j][name],method+" "+name)
            same(value,summary["methods"][j][name],method+" summary "+name)
    eligible = [k for k in methods if k not in {"HF","oracle","fixed","fixed99","immediate"}
                and stats[k]["upper95"] < .01]
    fastest = min(sum(columns[k]) for k in eligible)
    best = [k for k in eligible if sum(columns[k]) == fastest]
    require(best == prior_check["best"] and eligible == prior_check["eligible"], "Adaptive controls")
    require(columns["HF"] == columns["four"] == columns["four_now"], "Four-corner tie")
    require(columns["empirical_NE"] == columns["empirical_max"], "Empirical tie")
    require([i for i,r in enumerate(faults) if r[methods.index("empirical_NE")]]
            == prior_check["empirical_failures"], "Empirical failures")

    comparisons = table("comparison.csv")
    require(len(comparisons) == len(prior_check["comparisons"]), "Contrast count")
    for row in comparisons:
        label, other = row["group"], row["other"]
        require(other in (best if label == "adaptive" else [label]), label+" comparator")
        d = [a-b for a,b in zip(columns[other],columns["HF"])]
        for name,value in dict(earlier=sum(x>0 for x in d), ties=d.count(0),
                               later=sum(x<0 for x in d), saved_mean_s=statistics.mean(d)).items():
            same(value,row[name],label+" "+name)
        old = prior_check["comparisons"][label]
        for source, field in (("mean","saved_mean_s"),("lo","lo95"),("hi","hi95")):
            same(old[source],row[field],label+" "+source)
        margin = {"fixed":30., "adaptive":10.}.get(label,0.)
        ok = (float(row["lo95"]) > margin and stats["HF"]["upper95"] < .01
              and stats["HF"]["early_or_missing"] <= stats[other]["early_or_missing"])
        require(row["criterion"] == str(ok) and ok == old["passed"],label+" criterion")
    print(f"PASS: {len(inputs)} pinned files, {len(training)} calibration summaries, "
          f"{n} paired histories, {n*len(methods):,} scored releases.")
    for label in ("HF","fixed",*best):
        s=stats[label]
        print(f"{label:14s} {s['mean_wait_s']:7.3f} s mean wait, "
              f"{s['early_or_missing']}/{n} early, upper 95% risk {s['upper95']:.3%}")
    for k in ("fixed","adaptive"):
        v=prior_check["comparisons"][k]
        print(f"HF vs {k}: {v['mean']:+.3f} s saved, "
              f"recorded 95% interval [{v['lo']:.3f}, {v['hi']:.3f}], "
              f"criterion {'passed' if v['passed'] else 'failed'}.")
    print("Checked saved arithmetic. No thermal solver, training or resampling was run.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=Path(__file__).resolve().parent,
                        help="evidence folder (defaults to this script's directory)")
    try:
        verify(parser.parse_args().folder)
    except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile, struct.error) as exc:
        sys.exit(f"FAIL: {exc}")
