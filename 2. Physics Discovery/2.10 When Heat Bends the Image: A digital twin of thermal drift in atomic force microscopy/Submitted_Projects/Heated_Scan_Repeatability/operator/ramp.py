"""Offline 20F commissioning screen. No controller output or hardware commands."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RAMP = HERE.parent / "ramp"
if HERE.name == "rampapp20" and HERE.parent.name == "team":
    RAMP = HERE.parents[1] / "rampcheck20"
CHANNELS = ("SW", "SE", "NW", "NE")
HEADER = ("time_s", "SW_K", "SE_K", "NW_K", "NE_K")
WITH_STAGE = ("time_s", "stage_rise_K", *HEADER[1:])
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")
HASHES = {
    "ramp20.py": "d886a61d9dd5b529a8f3e6b336875c68ccc16b710341bb26da9ac320649b0a41",
    "physics.py": "b66611555451791438435b9296057d39589304064bbcb4d626d7bb6471269b27",
    "study/fixed.npz": "5248c0e35be7f70260cdc8f279208c192af99182716fa323025e819529fea8fc",
    "study/data.npz": "9aea688b40ec4506294871011b0ad2f49073a8eb24c5347f5defda40024e51f5",
}
LIMIT = ("This checks consistency only. It does not identify a fault, establish "
         "calibration, recommend a restart or authorize hardware use.")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(name):
    path = RAMP / name
    require(path.is_file() and not path.is_symlink(), f"Missing original ramp/{name}")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == HASHES[name],
            f"Integrity check failed for ramp/{name}")
    return data


def load_module(name):
    """Compile the digest-checked bytes only, independent of cached modules."""
    body = verified(name)
    key = "_frozen20f_" + Path(name).stem
    spec = importlib.util.spec_from_file_location(key, RAMP / name)
    require(spec is not None, f"Cannot load ramp/{name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    exec(compile(body, str(RAMP / name), "exec", dont_inherit=True), module.__dict__)
    return module


def frozen_gate(np):
    """Recover the frozen coefficient bank without fitting or running an LP."""
    ph = load_module("physics.py")
    solver = load_module("ramp20.py")
    net = ph.apparatus()
    rates, U, _ = ph.modes(net)
    require(tuple(ph.CORNERS) == CHANNELS and tuple(ph.LAG) == solver.TAU,
            "Incompatible thermometer order or lag")
    m = dict(n=net, r=rates, U=U, ids=list(ph.CORNERS.values()))
    gate = solver.prepare(m, bins=8, lp=False)
    with np.load(io.BytesIO(verified("study/fixed.npz")), allow_pickle=False) as source:
        W, grid = source["W"], source["rates"]
    require(W.shape == (240, 80) and np.isfinite(W).all()
            and np.max(np.sum(abs(W), axis=1)) <= 1.+1.e-12
            and np.array_equal(grid, gate.rates), "Invalid frozen weights or thermal-rate grid")
    for tick, bank in enumerate(W.reshape(20, 12, 80), 1):
        require(not bank[:, tick*4:].any(), "A stored contrast would use a future reading")
    A, R = solver._response(rates, U, net.S, grid)
    R *= np.diff(grid).max()**2 / 8.
    gate.signed = solver._pack(A, R, W)
    gate.W = W
    return solver, gate


def number(value, line):
    require(NUMBER.fullmatch(value), f"Invalid decimal in row {line}")
    n = float(value)
    require(math.isfinite(n) and (n != 0. or Decimal(value) == 0),
            f"Nonfinite or out-of-range number in row {line}")
    return n


def parse_allowance(value):
    if not NUMBER.fullmatch(value):
        raise argparse.ArgumentTypeError("use a finite nonnegative decimal in mK")
    result = float(value)
    if not math.isfinite(result) or result < 0 or (result == 0 and Decimal(value) != 0):
        raise argparse.ArgumentTypeError("use a representable nonnegative error in mK")
    return result


def read_csv(path, through=None):
    """Consume exactly the selected prefix. Later rows are neither parsed nor hashed."""
    source = Path(path)
    require(source.is_file(), "Supply a local temperature CSV")
    sha = hashlib.sha256()
    out = []
    with source.open("rb", buffering=0) as handle:
        def record(line):
            chunk = handle.readline(8193)
            if not chunk:
                return None
            require(len(chunk) <= 8192, f"CSV row {line} exceeds 8192 bytes")
            sha.update(chunk)
            text = chunk.decode("utf-8-sig" if line == 1 else "utf-8")
            return tuple(next(csv.reader([text], strict=True)))
        header = record(1)
        require(header in (HEADER, WITH_STAGE),
                "Expected time_s,SW_K,SE_K,NW_K,NE_K with optional stage_rise_K after time_s")
        while through is None or len(out) < through:
            tick = len(out)+1
            row = record(tick+1)
            if row is None:
                break
            require(tick <= 20, "A ramp contains at most 20 post-cold rows")
            require(len(row) == len(header), f"Wrong field count at second {tick}")
            require(row[0] == str(tick), f"Expected time_s {tick} without gaps or duplicates")
            if header == WITH_STAGE:
                number(row[1],tick+1)
                require(Decimal(row[1]) == Decimal(tick)/2,
                        f"Stage rise must be {tick/2:g} K at second {tick}")
            out.append([number(v,tick+1) for v in row[-4:]])
    require(out, "No post-cold readings")
    require(through is None or through == len(out), "CSV ends before the requested tick")
    return out, sha.hexdigest()


def examples(np, n, error_K):
    """Use only recorded lagged inputs and their recorded additive perturbations."""
    with np.load(io.BytesIO(verified("study/data.npz")), allow_pickle=False) as z:
        clean, noise = z["clean"], z["perturb"]
        require(clean.shape == (256,13,20,4) and noise.shape == (256,20,4),
                "Unexpected archived example shapes")
        require(tuple(z["contact"][[0,2]]) == (-1,0) and
                tuple(z["loss"][[0,2]]) == (0.,.25), "Unexpected archived example indices")
        first = clean[0]
        # Rows 0..n-1 correspond to seconds 1..n. No archived decisions are read.
        inputs = first[[0,2],:n,:] + error_K*noise[0,None,:n,:]
    return [("Nominal contact", inputs[0]), ("25% SW contact loss", inputs[1])]


def evaluate(np, solver, gate, label, readings, error_K):
    y = np.asarray(readings,dtype=float)
    require(y.ndim == 2 and 1 <= len(y) <= 20 and y.shape[1] == 4 and np.isfinite(y).all(),
            "Missing or nonfinite thermometer value")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = solver.predict(gate, y, error_K=error_K)
    n = len(y)
    require(1 <= result["signed"] <= result["common"] <= result["point"] <= 21
            and all(v <= n or v == 21 for v in result.values()), "Inconsistent alarm ticks")
    ticks = {k:(None if v == 21 else int(v)) for k,v in result.items()}
    first = ticks["signed"]
    at = first or n
    ix = slice(4*(at-1),4*at)
    low = gate.point_lo[ix]-error_K-solver.PAD
    high = gate.point_hi[ix]+error_K+solver.PAD
    evidence = {c:dict(rise_K=float(meas), point_range_K=[float(a),float(b)])
                for c,meas,a,b in zip(CHANNELS,y[at-1],low,high)}
    return dict(trace=label, status="CONTRADICTION" if first else "NO_CONTRADICTION_OBSERVED",
                first_contradiction_s=first, first_by_method_s=ticks,
                evidence_at_s=at, evidence=evidence,
                readings_through_first_or_latest=4*at)


def assess(*, temperatures=None, example=False, error_mK=None, through_s=None,
           confirm_cold=False, confirm_ramp=False):
    require(through_s is None or (type(through_s) is int and 1 <= through_s <= 20),
            "--through-s must be an integer from 1 to 20")
    if example:
        require(temperatures is None and not confirm_cold and not confirm_ramp,
                "Use --example alone without a file or hardware declarations")
        error_mK = 3. if error_mK is None else error_mK
        require(error_mK in (1.,3.), "Saved examples support 1 or 3 mK")
    else:
        require(temperatures is not None and confirm_cold is True and confirm_ramp is True,
                "Supply --temperatures, --confirm-cold and --confirm-ramp for custom data")
    require(error_mK is not None and math.isfinite(error_mK) and error_mK>=0.,
            "Supply --error-mK as a finite nonnegative simultaneous bound after subtraction")
    error_K = error_mK/1000.
    require(error_K > 0. or error_mK == 0., "Error bound is too small to represent")
    prefix_hash = None
    if not example:
        data, prefix_hash = read_csv(temperatures,through_s)
        n = len(data)
    else:
        n = through_s or 20
    import numpy as np
    solver, gate = frozen_gate(np)
    traces = examples(np,n,error_K) if example else [("Supplied CSV",data)]
    results = [evaluate(np,solver,gate,label,values,error_K) for label,values in traces]
    return dict(protocol="20F", status="EXAMPLE_ONLY" if example else results[0]["status"],
                example=example, example_holder_index=0 if example else None,
                through_s=n, planned_ramp_s=20, stage_rise_K=n*.5,
                cold_values_per_trace=4, readings_per_trace=4*n, error_mK=error_mK,
                channel_order=list(CHANNELS), results=results, consumed_csv_sha256=prefix_hash,
                verified_sha256={k:v for k,v in HASHES.items() if example or k!="study/data.npz"},
                action_flag=False, hardware_command=False, calibration_established=False,
                scope=LIMIT)


def display(report):
    print("20F  •  Thermal ramp screen  • ", report["status"])
    if report["example"]:
        print("Archived simulations only. Labels describe the supplied simulation settings.")
    n = report["through_s"]
    print(f"Observed through {n} of 20 s at 0.5 K/s. Error allowance ±{report['error_mK']:g} mK.")
    print(f"Per trace, 4 cold values and {4*n} post-cold readings.")
    print("First contradiction in seconds")
    print("Input                    Per reading    Common rate    Signed contrasts")
    for row in report["results"]:
        ticks = row["first_by_method_s"]
        fields = [str(ticks[k]) if ticks[k] is not None else "—" for k in ("point","common","signed")]
        print(f"{row['trace']:<24}{fields[0]:>12}{fields[1]:>15}{fields[2]:>20}")
    print("— means no contradiction in the observed prefix.")
    for row in report["results"]:
        t = row["first_contradiction_s"]
        print()
        print(row["trace"])
        if t and report["example"]:
            print(f"First model contradiction at {t} s in this simulation.")
        elif t:
            print(f"First model contradiction at {t} s. Withhold this model estimate and investigate.")
        else:
            print(f"No contradiction observed through {n} s. This does not establish calibration.")
        print(f"At {row['evidence_at_s']} s, observed rises and individual permitted ranges in K")
        for name,d in row["evidence"].items():
            lo,hi = d["point_range_K"]
            print(f"  {name}    {d['rise_K']:.7g}    [{lo:.7g}, {hi:.7g}]")
        if t and row["first_by_method_s"]["point"] != t:
            print("The readings conflict jointly even though each fits its individual range.")
    print()
    print(LIMIT)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--temperatures","--csv",type=Path,help="CSV of rises in K at seconds 1 to n")
    source.add_argument("--example",action="store_true",help="Two archived simulations only")
    p.add_argument("--through-s",type=int,help="Read only seconds 1 through this tick, inclusive")
    p.add_argument("--error-mK",type=parse_allowance,help="Simultaneous absolute error bound after subtraction in mK")
    p.add_argument("--confirm-cold",action="store_true",
                   help="Cold equilibrium, measured baseline subtracted once, lag states intact")
    p.add_argument("--confirm-ramp",action="store_true",
                   help="Unbroken linear 0.5 K/s from cold, 1 Hz SW SE NW NE updates, declared setup")
    p.add_argument("--json",action="store_true",help="Emit one JSON object")
    args = p.parse_args(argv)
    opts = vars(args).copy()
    machine = opts.pop("json")
    try:
        report = assess(**opts)
        if machine:
            print(json.dumps(report,allow_nan=False,indent=2))
        else:
            display(report)
        return 3 if report["status"]=="CONTRADICTION" else 0
    except (ValueError,ArithmeticError,OSError,ImportError,RuntimeError,csv.Error,KeyError) as exc:
        invalid = dict(status="UNSUPPORTED_INPUT",reason=str(exc),action_flag=False,
                       hardware_command=False,calibration_established=False)
        if machine:
            print(json.dumps(invalid,allow_nan=False))
        else:
            print("Unsupported input. "+str(exc),file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for key in ("OPENBLAS","OMP","MKL","BLIS","NUMEXPR","NUMBA"):
        os.environ[key+"_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    raise SystemExit(main())
