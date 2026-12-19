"""Export verified demonstration episodes and their micrographs for the twin, video and notebook.

Every exported frame is rendered by the pinned SEM-FASTGym simulator at the episode's acquired
setting and must reproduce the frame identifier saved in the frozen vol_20 trace before it is
written. Scores are looked up in the packaged feature table by the same frame hash.

    python presentation/export_cases.py PREPARED_DATA_DIR presentation/assets

PREPARED_DATA_DIR is the output of ``last prepare-data ... --volumes vol_20``. Requires the
replay environment with the pinned simulator installed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sem_fastgym.simulator import SEMSimulator

from last.classical import sharpness
from last.evidence import TRACE_FIXTURE, json_lines
from last.protocol import ASSETS, add
from last.setup import verify_installed_source

VOLUME = "vol_20"
CAP = 25
ARMS = ("L+E", "L+E+F", "history")
CASES = {
    "case-a": (-2, 3, 1),
    "case-b": (-4, -1, 1),
    "case-c": (-3, -2, 1),
}
FRAME_EVENTS = {"reset", "acquire"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify_installed_source()
    frames_dir = args.output / "frames"
    frames_dir.mkdir(parents=True)
    with np.load(ASSETS / "tables" / f"{VOLUME}.npz", allow_pickle=False) as table:
        lmin_by_hash = dict(
            zip(table["hashes"], table["feats"][:, 0].tolist(), strict=True)
        )
    sim = SEMSimulator(args.data, volume_id=VOLUME, open_world_margin=2, seed=17)
    sim.reset(volume_id=VOLUME, start=(0, 0, 0), seed=17)
    grid = sim._get_grid_images(VOLUME)
    written: dict[str, dict] = {}

    def frame_record(absolute: tuple[int, int, int]) -> dict:
        image = sim._render_at(absolute)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest not in written:
            name = f"{digest[:16]}.webp"
            Image.fromarray(image).save(frames_dir / name, quality=88, method=6)
            written[digest] = dict(
                file=f"frames/{name}",
                sha256=digest,
                setting=list(absolute),
                recorded=bool(grid.inside(absolute)),
                steer_lmin_log=lmin_by_hash[digest[:16]],
                tenengrad=sharpness(image),
            )
        return written[digest]

    traces = {
        (tuple(row["start"]), row["arm"]): row
        for row in json_lines(TRACE_FIXTURE)
        if row["cap"] == CAP
        and row["arm"] in ARMS
        and tuple(row["start"]) in CASES.values()
    }
    cases = []
    for case_id, start in CASES.items():
        arms = {}
        for arm in ARMS:
            row = traces[start, arm]
            events = []
            for index, event in enumerate(row["events"]):
                item = dict(index=index, **event)
                if event["kind"] in FRAME_EVENTS:
                    absolute = add(start, tuple(event["acquired"]))
                    frame = frame_record(absolute)
                    if not frame["sha256"].startswith(event["frame"]):
                        raise ValueError(
                            f"{case_id} {arm} event {index}: frame mismatch"
                        )
                    if (
                        "origin" in event
                        and (event["origin"] == "recorded") != frame["recorded"]
                    ):
                        raise ValueError(
                            f"{case_id} {arm} event {index}: origin mismatch"
                        )
                    item["frame_file"] = frame["file"]
                    item["recorded"] = frame["recorded"]
                    item["steer_lmin_log"] = frame["steer_lmin_log"]
                    item["tenengrad"] = frame["tenengrad"]
                events.append(item)
            arms[arm] = dict(
                outcome=row["outcome"],
                success=row["success"],
                charges=row["charges"],
                last_acquired=row["last_acquired"],
                distance=row["distance"],
                events=events,
            )
        cases.append(
            dict(
                id=case_id,
                volume=VOLUME,
                cap=CAP,
                start=list(start),
                target_relative=[-c for c in start],
                arms=arms,
            )
        )
    lattice = {
        axis: [
            frame_record(tuple(k if a == i else 0 for a in range(3)))["file"]
            for k in range(-4, 5)
        ]
        for i, axis in enumerate(("focus", "stig_x", "stig_y"))
    }
    payload = dict(
        source=dict(
            dataset="SEM-FASTGym v1.0, doi:10.5281/zenodo.25042491, CC BY 4.0",
            simulator="SEM-FASTGym 95d5048c8623050ba747a8a16940952c23c87350",
            trace_fixture="src/last/assets/vol_20-traces.jsonl.gz",
            note="Frames are WebP display copies of simulator frames whose raw SHA-256 matches the "
            "saved trace frame identifiers. recorded=false marks frames rendered in the two-step margin.",
        ),
        half_extent=[int(h) for h in grid.half],
        settings_unit="lattice steps relative to the expert setting",
        cases=cases,
        lattice=lattice,
        frames=sorted(written.values(), key=lambda f: f["file"]),
    )
    with (args.output / "cases.json").open("x", encoding="utf-8") as target:
        json.dump(payload, target, indent=1)
    print(
        f"Exported {len(cases)} cases and {len(written)} verified frames to {args.output}"
    )


if __name__ == "__main__":
    main()
