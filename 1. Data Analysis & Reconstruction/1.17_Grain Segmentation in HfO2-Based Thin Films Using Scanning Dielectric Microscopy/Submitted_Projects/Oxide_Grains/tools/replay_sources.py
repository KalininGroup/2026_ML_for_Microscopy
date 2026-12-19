"""Verify the compact evidence against a local copy of the exact archived exports."""
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from statistics import mean


def project(task, files, fields):
    """Yield the public columns in archive order. Never write the supplied exports."""
    def rows(name):
        return list(csv.DictReader(io.StringIO(files[name]), delimiter="\t" if name.endswith(".tsv") else ","))

    def obj(name):
        return json.loads(files[name])

    if task == "1.8":
        for dataset in ("sem", "placenta", "cryo"):
            for r in rows(dataset + ".csv"):
                yield [dataset, r["split"], r["baseline_selected"], r["learned_selected"], r["revised_selected"]]
    elif task == "1.2":
        groups = defaultdict(list)
        for r in rows("replay_heldout.csv"):
            if int(r["changed_observed"]):
                raise ValueError("Measured pixels changed")
            if r["policy"] in {"uniform", "uniform_ends", "interleaved", "random", "adaptive"}:
                key = r["sequence"], r["recon"], r["fraction"], r["policy"]
                groups[key].append(float(r["PSNR"]))
        for (sequence, recon, fraction, policy), values in sorted(groups.items()):
            finite = list(filter(math.isfinite, values))
            yield [sequence.split("/")[0], recon, fraction, policy, len(finite), mean(finite)]
    elif task == "2.3":
        predictions = [{r["id"]: r for r in rows(f"dev_{arm}.csv")} for arm in ("starter", "fixed", "full")]
        for r in rows("answers.csv"):
            errors = [round(abs(float(p[r["id"]][k]) - float(r[k])), 8)
                      for p in predictions for k in ("theta", "eps", "w0w1")]
            yield [r["level"], *errors]
    elif task == "3.22":
        for r in rows("matched.tsv"):
            yield [r[k] for k in fields]
        for r in rows("attempts.tsv"):
            if r["kind"] != "paired" and r["started_simulator"] == "True":
                yield ["", r["kind"]] + [""] * (len(fields) - 2)
    elif task == "1.5":
        scores = obj("evaluation.json")["scores"]
        for arm in ("baseline_fixed", "height_auto", "auto"):
            yield [arm, scores["cols"][arm]["all"], scores["rows"][arm]["all"]]
    elif task == "1.12":
        values = obj("sensitivity.json")
        for key, v in values["frozen"].items():
            if key.startswith(("blurnoise", "sweep")):
                yield [key, v["n"], v["raised"], values["candidate"][key]["raised"]]
    elif task == "1.16":
        for subset in obj("evidence.json")["subsets"].values():
            for method, v in subset["methods"].items():
                yield [subset["raw_declaration"]["500v"][0], method,
                       *v["defects"]["synthetic-stripes"][0], v["prediction_sha256"]]
    elif task == "1.19":
        for r in obj("sites.json"):
            yield [r["arc_raw_px"], 2.128151512145996]
    elif task == "1.20":
        for r in rows("pair_summary.csv"):
            if r["scope"] == "common" and r["kind"] == r["noise"] == "all":
                yield [r["method"], r["n"], r["mae"]]
    elif task == "1.21":
        for fields_by_arm in zip(rows("B0.csv"), rows("continuation.csv"), rows("dice.csv"), strict=True):
            if len({r["field"] for r in fields_by_arm}) != 1:
                raise ValueError("Different validation fields")
            yield [fields_by_arm[0]["martensite_ref_pct"], *(r["martensite_pred_pct"] for r in fields_by_arm)]
    elif task == "1.25":
        records = iter(rows("cases.csv"))
        for left, right in zip(records, records, strict=True):
            pair = sorted([left, right], key=lambda r: r["arm"])
            if ([r["arm"] for r in pair] != ["aware", "direct"]
                    or left["mask_sha256"] != right["mask_sha256"] or left["rate"] != right["rate"]):
                raise ValueError("Unpaired detection rows")
            yield [left["rate"], *(r[k] for r in pair for k in ("tp", "fp", "fn"))]
    else:
        filters = {
            "1.18": lambda r: r["cohort"] == "real",
            "2.1": lambda r: r["arm"] in {"persistence", "warp", "shared_step"},
            "2.6": lambda r: r["method"] in {"textbook", "conditional"},
            "3.20": lambda r: r["world"] == "clean" and r["split"] == "confirmation"
                             and r["arm"] in {"poisson", "starter", "matched_poisson"},
        }
        name, = files
        for r in rows(name):
            if task not in filters or filters[task](r):
                yield [r[k] for k in fields]


def verify(task, directory, digests, evidence):
    files = {}
    for name, digest in digests.items():
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Original export digest mismatch for {name}")
        files[name] = raw.decode("utf-8")
    fields = evidence.decode("utf-8").splitlines()[0].split(",")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(project(task, files, fields))
    if output.getvalue().encode("utf-8") != evidence:
        raise ValueError("Source projection differs from saved evidence")
