"""Fit the gpt0 / gpt1 content models on set-A DEV and write them out (decision D-013, step 1).

Two modes.

  default (preview)  writes reports/gpt01_freeze_preview.json. This is NOT the freeze: its
                     status is not "FROZEN", it lives elsewhere, and dmf.protocol.verify
                     rejects it, so gpt2 labels stay locked. It shows exactly what a freeze
                     would contain.

  --freeze           writes reports/frozen/gpt01_content_models.json: a sealed record that,
                     while it stays valid, unlocks gpt2 labels in dmf.dataset.load_choices.
                     Requires a clean git working tree (so the recorded commit identifies the
                     code), raw data matching the audited SHA-256 values, and primary models
                     that match the reviewed preview. Never overwrites. Commit the file at once.

Models (all fitted on the 70 set-A DEV steps, 11 content features per representation,
ridge penalty chosen by 4-fold step-grouped CV):

  <trace>/raw, <trace>/display, <trace>/both   one model per fixed representation
  <trace>/selected                             pointer to the representation chosen by the
                                               same CV (decision D-026, part B)
  shared/raw, shared/display, shared/both      one coefficient vector for gpt0 and gpt1

Roles (decisions D-033, D-034) are written into the record and cannot be reassigned later.

    python scripts/freeze_gpt01.py            # preview
    python scripts/freeze_gpt01.py --freeze   # the real freeze; see above
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dmf import choice, dataset, evaluate, experiment, features, io, protocol, transfer

GPT = ("gpt0", "gpt1")
REPS = transfer.REPRESENTATIONS
PREVIEW = "reports/gpt01_freeze_preview.json"
CONFIG = "configs/dev_experiments.json"
PROTOCOL_DOC = "docs/GPT2_TRANSFER_PROTOCOL.md"
SCRIPTS = ("scripts/freeze_gpt01.py", "scripts/run_gpt2_transfer.py")
AUTHORISATION = {
    "decision": "D-036", "by": "project lead", "date": "2026-12-15",
    "basis": "review round 2 complete (docs/reviews/round2/PEER_REVIEW_ROUND_2.md); protocol approved (D-034); "
             "P0 corrections committed before this record was written",
}
# The primary transfer models are the per-trace selected models. The reviewed preview selected
# the representation "both" for both traces, which makes the primary contrast representation-
# matched; a freeze that selects anything else is refused (protocol section 2).
PRIMARY_REPRESENTATION = "both"
ROLES = {
    "transfer_primary": {"gpt0": "gpt0/selected", "gpt1": "gpt1/selected"},
    "transfer_sensitivity": {rep: {t: f"{t}/{rep}" for t in GPT} for rep in REPS},
    "explanation": {"gpt0": "gpt0/raw", "gpt1": "gpt1/display"},
    "descriptive": [f"shared/{rep}" for rep in REPS],
}


def designs_for(set_name: str, names) -> dict[str, np.ndarray]:
    """The three representations of one collection's DEV candidates. Label-free."""
    raw = features.feature_matrix(experiment.dev_content(set_name), names)
    disp = features.feature_matrix(experiment.dev_display_content(set_name), names)
    return transfer.stack_representations(raw, disp)


def fit_models(cfg: dict) -> dict:
    names, grid, inner_k, seed = cfg["content_features"], cfg["grids"], cfg["cv"]["inner_k"], cfg["seed"]
    designs = designs_for("A", names)
    y = experiment.dev_choices(GPT)
    models = {}

    def record(key, x, labels, mode, rep):
        coef, scaler, hyper = evaluate.fit_full(x, labels, mode, grid[mode], inner_k, seed)
        models[key] = transfer.record(coef[0], scaler, mode, rep, hyper["lam"], names)

    for a, trace in enumerate(GPT):
        for rep in REPS:
            record(f"{trace}/{rep}", designs[rep], y[a], "independent", rep)
        _, _, chosen = evaluate.fit_full(designs, y[a], "independent", grid["independent"], inner_k, seed)
        assert chosen["lam"] == models[f"{trace}/{chosen['rep']}"]["lam"]
        models[f"{trace}/selected"] = {"pointer": f"{trace}/{chosen['rep']}"}
        print(f"{trace}: selected representation {chosen['rep']}, lam {chosen['lam']}")
    for rep in REPS:
        record(f"shared/{rep}", designs[rep], y, "shared", rep)
    return models


def build_record(root: Path, config_path: str, status: str) -> dict:
    cfg = experiment.load_config(root / config_path)
    choice.fit_report(reset=True)
    models = fit_models(cfg)
    code = sorted(str(p.relative_to(root)) for p in (root / "src/dmf").glob("*.py")) + list(SCRIPTS)
    return {
        "schema": protocol.GPT01_SCHEMA, "status": status, "created": protocol.run_metadata(root)["time"],
        "run": protocol.run_metadata(root), "authorisation": AUTHORISATION,
        "training_data": "set A, steps 0-69, traces gpt0 and gpt1",
        "selection": "representation and ridge penalty by 4-fold step-grouped CV on those 70 steps",
        "feature_names": cfg["content_features"], "roles": ROLES, "models": models,
        "optimizer": choice.fit_report(),
        "config": cfg, "config_sha256": protocol.hash_files(root, [config_path]),
        "code_sha256": protocol.hash_files(root, code),
        "protocol_sha256": protocol.hash_files(root, [PROTOCOL_DOC]),
        "data_sha256": protocol.data_hashes(root / "data"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", help="write the real, sealed freeze record (unlocks gpt2 labels)")
    args = ap.parse_args()
    root = io.project_root()

    if not args.freeze:
        record = build_record(root, CONFIG, "PREVIEW - not a freeze; gpt2 labels remain locked")
        (root / PREVIEW).write_text(json.dumps(protocol.seal(record), indent=2))
        print(f"wrote {PREVIEW} (preview; unlocks nothing)")
        return

    target = root / protocol.GPT01_FREEZE_FILE
    if target.exists():
        sys.exit(f"{target} already exists; a freeze is never overwritten")
    dirty = protocol.run_metadata(root)["git_uncommitted"]
    if dirty is None or dirty:
        sys.exit(f"the freeze needs a clean git working tree; uncommitted: {dirty}")
    bad = [f for f, ok in io.verify_inventory(root / "data", root / "reports/data_audit_summary.json").items() if not ok]
    if bad:
        sys.exit(f"raw data differ from the audited inventory: {bad}")
    record = build_record(root, CONFIG, protocol.FROZEN)
    selected = {t: transfer.resolve(record["models"], k)["representation"] for t, k in ROLES["transfer_primary"].items()}
    if set(selected.values()) != {PRIMARY_REPRESENTATION}:
        sys.exit(f"selected representations {selected} differ from the reviewed preview ({PRIMARY_REPRESENTATION}); "
                 "amend the protocol and rerun the power simulation before freezing")
    if any(row["not_converged"] for row in record["optimizer"].values()):
        sys.exit(f"an optimiser run did not converge: {record['optimizer']}")
    protocol.write_once(target, json.dumps(protocol.seal(record), indent=2))
    protocol.verify(root, "gpt01", root / "data", strict=True)
    print(f"FROZEN: {target}\nA valid record now unlocks gpt2 labels in dmf.dataset.load_choices. Commit this file now.")


if __name__ == "__main__":
    main()
