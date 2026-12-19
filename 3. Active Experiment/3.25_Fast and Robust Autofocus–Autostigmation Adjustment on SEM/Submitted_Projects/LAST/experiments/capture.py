"""Build the compact episode evidence and vol_20 trace fixture from the original frozen ledgers."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from last.protocol import ASSETS, load_protocol, sha256


def read(path):
    return json.loads(path.read_bytes())


def canonical(row):
    return json.dumps(row, separators=(",", ":"), sort_keys=True).encode()


def written(path, rows):
    with (
        path.open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
    ):
        for row in rows:
            compressed.write(canonical(row) + b"\n")


def coord(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def checked(row, edge):
    events = row["events"]
    target = tuple(-x for x in row["start"])
    last = (0, 0, 0)
    charge = 0
    first = None
    assert events[0]["kind"] == "reset"
    for event in events:
        kind = event["kind"]
        charge += kind in {"reset", "acquire", "left_area"}
        assert charge == event["charged"] <= row["cap"]
        if kind in {"reset", "acquire"}:
            last = tuple(event["acquired"])
            assert (
                all(abs(x) <= edge for x in coord(row["start"], last))
                and event["frame"]
            )
            if kind == "acquire":
                assert last == tuple(event["request"])
            if last == target and first is None:
                first = charge
        assert last == tuple(event["acquired"])
        if kind == "left_area":
            assert (
                max(map(abs, coord(row["start"], event["request"]))) > edge
                and "frame" not in event
            )
    terminal = events[-1]["kind"]
    success = terminal == "stop" and last == target
    assert success == row["success"] == (row["outcome"] == "success")
    assert row["outcome"] == (
        ("success" if success else "wrong_stop") if terminal == "stop" else terminal
    )
    assert row["charges"] == charge and tuple(row["last_acquired"]) == last
    assert row.get("target_ever_acquired", first is not None) == (first is not None)
    assert row["distance"] == sum(
        map(
            abs,
            coord(
                row["start"], events[-1]["request"] if terminal == "left_area" else last
            ),
        )
    ), (row["outcome"], row["distance"], row["start"], last)
    return [
        row["volume"],
        row["cap"],
        row["start"],
        row["arm"],
        row["outcome"],
        charge,
        first,
        last,
        terminal,
        hashlib.sha256(canonical(row)).hexdigest(),
    ]


def verified(row, scores, expected):
    # Independent reconstruction from paid frames up to the intercepted request or stop.
    acquired = {}
    prefix = []
    mode = "fixed"
    for event in row["events"]:
        kind = event["kind"]
        if kind in {"acquire", "left_area"} and event["charged"] == row["cap"]:
            mode = "reserve"
            break
        if kind == "stop":
            mode = "verify" if event["charged"] < row["cap"] else "fixed"
            if mode == "verify":
                break
        prefix.append(event)
        if kind in {"reset", "acquire"}:
            acquired[tuple(event["acquired"])] = event
    if mode == "fixed":
        events = row["events"]
        how = "no_budget" if events[-1]["kind"] == "stop" else "unchanged"
    else:
        last = tuple(prefix[-1]["acquired"])
        charge = prefix[-1]["charged"]
        best = max(acquired, key=lambda point: scores[coord(row["start"], point)])
        moves = best != last
        how = "return" if moves else "stay"
        if mode == "reserve" or moves:
            prefix.append(
                dict(
                    kind="reserve" if mode == "reserve" else "verify_return",
                    request=best,
                    acquired=last,
                    charged=charge,
                )
            )
        if moves:
            charge += 1
            prefix.append(
                dict(
                    acquired[best],
                    kind="acquire",
                    request=best,
                    acquired=best,
                    charged=charge,
                )
            )
        prefix.append(dict(kind="stop", request=best, acquired=best, charged=charge))
        events = prefix
    term = events[-1]
    distance = sum(
        map(
            abs,
            coord(
                row["start"],
                term["request"] if term["kind"] == "left_area" else term["acquired"],
            ),
        )
    )
    success = term["kind"] == "stop" and distance == 0
    outcome = (
        ("success" if success else "wrong_stop")
        if term["kind"] == "stop"
        else term["kind"]
    )
    assert [success, term["charged"], outcome, how] == expected
    return dict(
        volume=row["volume"],
        start=row["start"],
        cap=row["cap"],
        arm="verified",
        outcome=outcome,
        success=success,
        charges=term["charged"],
        distance=distance,
        last_acquired=term["acquired"],
        events=events,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "classical", type=Path, help="Directory of frozen classical ledger gz files"
    )
    parser.add_argument(
        "early", type=Path, help="Directory of frozen L and L+E gz files"
    )
    parser.add_argument("full", type=Path, help="Directory of frozen L+E+F gz files")
    parser.add_argument(
        "classical_outcomes", type=Path, help="Original outer-classical-e.json"
    )
    parser.add_argument(
        "output", type=Path, help="New directory for compact rows and replay fixture"
    )
    args = parser.parse_args()
    plan = load_protocol()
    reference = (
        Path(__file__).resolve().parent.parent / "evidence/original-ledgers.json"
    )
    fingerprints = read(reference)
    verified_rows = {
        (r["volume"], r["cap"], tuple(r["start"])): r["lmin_E2"]
        for r in read(args.classical_outcomes)
    }
    folders = (
        ("outer-fold0-frozen", args.classical),
        ("outer-L", args.early),
        ("outer-F", args.full),
    )
    args.output.mkdir()
    rows = []
    traces = []
    for vol in plan["evaluation_volumes"]:
        with np.load(ASSETS / "tables" / (vol + ".npz"), allow_pickle=False) as table:
            scores = dict(
                zip(map(tuple, table["pos"]), table["feats"][:, 0], strict=True)
            )
            edge = int(table["half"][0]) + plan["margin"]
        for historical_key, folder in folders:
            path = folder / (vol + ".jsonl.gz")
            if sha256(path) != fingerprints[historical_key][path.name]:
                raise ValueError(f"Unexpected original ledger bytes: {path}")
            with gzip.open(path, "rt", encoding="utf-8") as raw:
                for line in raw:
                    row = json.loads(line)
                    row.pop("elapsed", None)
                    rows.append(checked(row, edge))
                    if vol == "vol_20":
                        traces.append(row)
                    if row["arm"] == "history":
                        key = (vol, row["cap"], tuple(row["start"]))
                        actual = verified(row, scores, verified_rows.pop(key))
                        rows.append(checked(actual, edge))
                        if vol == "vol_20":
                            traces.append(actual)

    arms = [*plan["arms"], "L", "L+E", "L+E+F", "verified"]
    expected = {
        (vol, cap, tuple(start), arm)
        for vol in plan["evaluation_volumes"]
        for start in plan["starts"][vol]
        for cap in plan["caps"]
        for arm in arms
    }
    keys = {(v, cap, tuple(s), a) for v, cap, s, a, *_ in rows}
    assert len(keys) == len(rows) == len(expected) and keys == expected
    rows.sort(key=lambda row: row[:4])
    traces.sort(key=lambda row: [row[k] for k in ("volume", "cap", "start", "arm")])
    written(args.output / "episodes.jsonl.gz", rows)
    written(args.output / "vol_20-traces.jsonl.gz", traces)
    print(
        "Checked and captured",
        len(rows),
        "paired arm rows and",
        len(traces),
        "complete vol_20 traces",
    )
    print(Counter((row[1], row[3]) for row in rows))


if __name__ == "__main__":
    main()
