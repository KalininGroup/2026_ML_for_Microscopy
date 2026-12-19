"""Recompute the recorded comparisons without network access or third-party packages."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

if __package__:
    from . import frane_replays, replay_sources
else:
    import frane_replays
    import replay_sources

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "tools/replays.json").read_text())


def groups(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def aspirin(rows):
    scores = {}
    for (population, setting), block in groups(rows, "population", "glide_setting").items():
        require(sorted(int(r["seed"]) for r in block) == list(range(1, 17)), "invalid seed set")
        scores[population + "_" + setting] = {
            m: sum(int(r[m + "_complete"]) for r in block)
            for m in ("geometry", "intensity", "ambigator")
        }
    return scores


def masks(rows):
    sem = [r for r in rows if r["dataset"] == "sem"]
    reserved = [r for r in sem if r["split"] == "reserved"]
    changes = [float(r["revised"]) - float(r["learned"]) for r in rows if r["dataset"] != "sem"]

    def hits(block):
        return {k: sum(int(r[k]) for r in block) for k in ("baseline", "learned", "revised")}

    return dict(public=hits(sem), reserved=hits(reserved), public_n=len(sem), reserved_n=len(reserved),
                improved=sum(x > 0 for x in changes), worse=sum(x < 0 for x in changes),
                ties=changes.count(0))


def scanning(rows):
    wins = Counter()
    for (_, recon, _), block in groups(rows, "sequence", "recon", "fraction").items():
        means = {r["policy"]: float(r["mean_db"]) for r in block}
        require(len(block) == len(means) == 5, "incomplete policy set")
        adaptive = means.pop("adaptive")
        wins[recon] += int(adaptive > max(means.values()))
    return dict(wins_per_14=dict(wins), excluding_prev=sum(wins.values()) - wins["prev"])


def graphene(rows):
    scores = {}
    for method in ("starter", "fixed", "full"):
        exact = weighted = 0
        for r in rows:
            t, e, w = (float(r[method + "_" + k]) for k in ("theta", "eps", "w0w1"))
            exact += max(t, e, w) < 1e-6
            if t <= 0.021 and e <= 1.0001 and w < 1e-6:
                weighted += {"easy": 1, "medium": 2, "hard": 3}[r["level"]]
        scores[method] = dict(exact=exact, weighted=weighted)
    return scores


def microscope(rows):
    pairs = [r for r in rows if r["pair"]]
    for block in groups(pairs, "pair").values():
        require(len(block) == 2 and {r["arm"] for r in block} == {"candidate", "revised"}
                and len({r["planned_nm"] for r in block}) == 1, "unmatched start")
    endpoints = sum(float(r["achieved_nm"]) == float(r["planned_nm"])
                    and r["still_nm"] == r["video_nm"] == "-60"
                    and r["still_goals"] == r["video_goals"] == "2"
                    and r["stale_rejected"] == "True" for r in pairs)
    return dict(starts=len(rows), endpoints=endpoints,
                automatic=sum(r["independent_sequence"] == "True" for r in pairs),
                reviewed=sum(r["reviewed_full_sequence"] == "True" for r in pairs))


def detection(rows):
    scores = {}
    for (rate,), block in groups(rows, "rate").items():
        require(len(block) == 60, "incomplete mask set")
        for arm in ("aware", "direct"):
            tp, fp, fn = (sum(int(r[arm + "_" + k]) for r in block) for k in ("tp", "fp", "fn"))
            scores[arm + "_" + rate] = round(2 * tp / (2 * tp + fp + fn), 5)
    return scores


def holography(rows):
    scores = {}
    for family in groups(rows, "seed").values():
        costs = {r["arm"]: r["n"] for r in family}
        require(costs["matched_poisson"] == costs["poisson"], "different frame budgets")
    for (arm,), block in groups(rows, "arm").items():
        accepted = [r for r in block if r["decision"] == "accept"]
        scores[arm] = dict(correct=sum(r["joint_wrong"] == "False" for r in accepted),
                           wrong=sum(r["joint_wrong"] == "True" for r in accepted),
                           pairs=sum(int(r["n"]) for r in block))
    return scores


def calculate(task, rows):
    if task == "1.1":
        return aspirin(rows)
    if task == "1.8":
        return masks(rows)
    if task == "1.2":
        return scanning(rows)
    if task == "2.3":
        return graphene(rows)
    if task == "3.22":
        return microscope(rows)
    if task == "1.5":
        return {r["arm"]: round(math.hypot(float(r["column_rmse"]), float(r["row_rmse"]))
                                / math.sqrt(2), 3) for r in rows}
    if task == "1.6":
        return dict(regions=dict(Counter(r["regional_image_status"] for r in rows)),
                    three_landmarks=sum(int(r["within_8nm"]) >= 3 for r in rows))
    if task == "1.7":
        require(all(r["fits_per_slab"] == "3" for r in rows), "unequal search budget")
        return dict(both=sum(float(r["eligible_ssim"]) > float(r["control_ssim"])
                             and float(r["eligible_abs_difference"]) < float(r["control_abs_difference"])
                             for r in rows))
    if task == "1.12":
        return {k: sum(int(r[k]) for r in rows) for k in ("scans", "frozen", "candidate")}
    if task == "1.16":
        return {slot: dict(centers=sorted({r["x"] + "," + r["y"] for r in block}),
                           same_digest=len({r["output_hash"] for r in block}) == 1)
                for (slot,), block in groups(rows, "slot").items()}
    if task == "1.18":
        return {k: sum(int(r[k]) for r in rows) for k in rows[0]}
    if task == "1.19":
        return dict(lengths_nm=[round(float(r["arc_pixels"]) * float(r["nm_per_pixel"]), 1)
                                for r in rows])
    if task == "1.20":
        require(len({r["matched"] for r in rows}) == 1, "different denominators")
        errors = {r["method"]: float(r["mae_pm"]) for r in rows}
        return dict(reduction_percent=round(100 * (1 - errors["UNet_pool"] / errors["Atomap_pool"]), 2))
    if task == "1.21":
        return {k: round(mean(abs(float(r[k]) - float(r["reference"])) for r in rows), 3)
                for k in ("initial", "continued", "dice")}
    if task == "1.24":
        pairs = groups(rows, "site", "sweep", "V")
        require(all(sorted(r["repeat"] for r in p) == ["1", "2"] for p in pairs.values()),
                "missing or duplicated repeat")
        return dict(settings=len(pairs), supported=sum(all(r["accepted"] == "1" for r in p)
                                                       for p in pairs.values()))
    if task == "1.25":
        return detection(rows)
    if task == "2.1":
        return {arm: round(mean(mean(float(r["mae_nm"]) for r in series)
                                for series in groups(block, "series").values()), 3)
                for (arm,), block in groups(rows, "arm").items()}
    if task == "2.5":
        return {k: round(mean(float(r[k]) for r in rows), 5) for k in ("fixed", "prediction")}
    if task == "2.6":
        return {method + "_" + regime: sum(r["k"] != r["pred"] for r in block
                                            if (r["sign"] == "0") == (regime == "nearest"))
                for (method,), block in groups(rows, "method").items()
                for regime in ("nearest", "diagonal")}
    if task == "3.20":
        return holography(rows)
    raise ValueError("unrecognized task")


def replay(task, sources=None, models=None):
    meta = MANIFEST[task]
    folder = ROOT / "tasks" / task
    if task in ("1.26", "2.11"):
        checker = folder / "results/score-check/check.py"
        result = subprocess.run([sys.executable, "-IB", str(checker)], check=True,
                                capture_output=True, text=True)
        return json.loads(result.stdout)
    raw = (folder / "reproduction/evidence.csv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == meta["sha256"], "evidence digest mismatch")
    if sources is not None:
        replay_sources.verify(task, sources / task, meta["sources"], raw)
    if models is not None:
        for name, digest in meta.get("models", {}).items():
            path = models / task / name
            require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Model digest mismatch for {name}")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    require(len(rows) == meta["records"], "record count mismatch")
    scores = calculate(task, rows)
    require(scores == meta["expected"], f"unexpected scores {scores}")
    return scores


def run_fabijan(tasks, args):
    failed = 0
    for task in tasks:
        try:
            scores = replay(task, args.sources, args.models)
        except (OSError, ValueError, KeyError, ArithmeticError, subprocess.CalledProcessError) as err:
            print(f"FAIL {task} {err}", file=sys.stderr)
            failed += 1
        else:
            print(f"PASS {task} {MANIFEST[task]['scope']}")
            if args.models and "models" in MANIFEST[task]:
                print(f"  Verified {len(MANIFEST[task]['models'])} model files")
            if args.details:
                print(json.dumps(scores, ensure_ascii=False))
    print(f"{len(tasks) - failed}/{len(tasks)} recorded comparisons passed (Fabijan)")
    return failed


def run_frane(tasks, args):
    failed = 0
    for task in tasks:
        try:
            output = frane_replays.replay(task)
        except (OSError, KeyError, frane_replays.PackError) as err:
            print(f"FAIL {task} {err}", file=sys.stderr)
            failed += 1
        else:
            meta = frane_replays.MANIFEST[task]
            print(f"PASS {task} {meta['scope']} ({len(meta['files'])} anchored files)")
            if args.details:
                print(output.rstrip())
    print(f"{len(tasks) - failed}/{len(tasks)} packaged replays passed (Frane)")
    return failed


def main():
    frane = frane_replays.MANIFEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--all", action="store_true",
                        help=f"check Fabijan's {len(MANIFEST)} recorded comparisons and Frane's {len(frane)} packaged replays")
    parser.add_argument("--frane", action="store_true", help=f"run Frane's {len(frane)} packaged replays")
    parser.add_argument("--details", action="store_true", help="also print the recomputed values")
    parser.add_argument("--sources", type=Path,
                        help="also verify original exports in DIR/<task ID>/ (Fabijan's comparisons only)")
    parser.add_argument("--models", type=Path,
                        help="also check frozen model files in DIR/<task ID>/ (Fabijan's comparisons only)")
    args = parser.parse_args()
    unknown = set(args.tasks) - MANIFEST.keys() - frane.keys()
    if args.all + args.frane + bool(args.tasks) != 1 or unknown:
        parser.error("choose --all, --frane or task IDs from " + ", ".join([*MANIFEST, *frane]))
    fabijan_tasks = list(MANIFEST) if args.all else [t for t in args.tasks if t in MANIFEST]
    frane_tasks = list(frane) if args.all or args.frane else [t for t in args.tasks if t in frane]
    if frane_tasks and (args.sources or args.models):
        print("NOTE --sources and --models apply to Fabijan's comparisons only; "
              "Frane's packs check their own anchored files", file=sys.stderr)
    failed = 0
    if fabijan_tasks:
        failed += run_fabijan(fabijan_tasks, args)
    if frane_tasks:
        failed += run_frane(frane_tasks, args)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
