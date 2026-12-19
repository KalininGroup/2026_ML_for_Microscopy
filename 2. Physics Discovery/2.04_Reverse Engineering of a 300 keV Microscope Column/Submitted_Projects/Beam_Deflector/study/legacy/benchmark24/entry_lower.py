"""Create a 2.4 practice file from camera observations or a fresh public simulator."""
import argparse, json, sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
CAM = BASE / "camera_only"
sys.path.insert(0, str(CAM))
from design import nom, prior_sigma
from estimate import infer
from acquire import commands, capture

FRAMES = {"L1": 19, "L2": 38}

def label(ratio):
    return "well" if ratio < .1 else "coarse" if ratio < .5 else "not"

def official(estimates, level, seed, team="ASTRA"):
    verdicts = {f"{e}.{k}":label(s / prior_sigma(k, nom[e]))
                for e, row in estimates.items() for k, (v,s) in row.items()}
    return dict(team=team, level=level, seed=seed, acquisitions=FRAMES[level],
                estimates=estimates, identifiability=verdicts)

def check_camera(record,level):
    expected = commands(level)
    if len(expected) != len(record["obs"]):
        raise ValueError("wrong number of direct observations")
    for r, c in zip(record["obs"], expected):
        n = 4 if level == "L1" else 5
        if len(r) != 9 or any(abs(x - y)>1e-10 for x,y in zip(r[:n],c[:n])):
            raise ValueError(f"incompatible measurement sequence {r[:n]} vs {c[:n]}")
    if level=="L2" and (len(record['det'])!=8 or record['det'][:4] != [None]*4):
        raise ValueError("four diffraction measurements required at slots 4–7")

def replay(record,level,seed,team="ASTRA"):
    check_camera(record,level)
    pred = infer(record)
    if pred["level"] != level or pred["frames"] != FRAMES[level]:
        raise ValueError("observation protocol does not match metadata")
    return official(pred["estimates"],level,seed,team)

def solve(camera,level,seed,team="ASTRA"):
    return replay(capture(camera,level),level,seed,team)

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", choices=FRAMES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--team", default="ASTRA")
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--input",type=Path)
    source.add_argument("--simulate", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args=ap.parse_args()
    if not 0 <= args.seed < 1000:
        ap.error("only public practice seeds are supported here")
    if args.simulate:
        from mlm3.column_oracle import ColumnOracle
        sub = solve(ColumnOracle(args.level,args.seed),args.level,args.seed,args.team)
    else:
        sub = replay(json.loads(args.input.read_text()),args.level,args.seed,args.team)
    with args.output.open("x") as output:
        print(json.dumps(sub,allow_nan=False,indent=2),file=output)
