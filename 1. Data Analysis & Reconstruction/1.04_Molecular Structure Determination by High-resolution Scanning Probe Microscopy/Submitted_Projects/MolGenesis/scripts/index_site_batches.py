"""Audit finished archives independently, cache known-site patches and assemble a catalog."""
import argparse
import csv
from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile

from molgenesis._env import configure_runtime_env
configure_runtime_env()

import numpy as np

from molgenesis.site_patches import core_split, extract_patch, registration_stress, THREE_HEIGHTS

DATA = Path(__file__).resolve().parents[1] / "data"
PAIRS = (("COOH", "OH"), ("COOH", "CH2CH3"), ("CH2CH3", "NH2"), ("NH2", "OH"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(folder):
    root, name = folder.parents[1], folder.name
    record = json.loads((folder / "verified.json").read_text())
    archive = root / (name + ".zip")
    checksum = (root / (name + ".zip.sha256")).read_text().split()[0]
    if sha256(archive) != record["sha256"] or checksum != record["sha256"]:
        raise ValueError(f"{name}: archive checksum mismatch")
    rows = read_csv(folder / "site_labels.csv")
    if len(rows) != 100 or len({r["sample_id"] for r in rows}) != 100:
        raise ValueError(f"{name}: incomplete labels")
    ids, clean, noisy, masks, stats, pairs = [], [], [], [], [], []
    by_panel = {}
    geometry = {}
    with ZipFile(archive) as z:
        for f in ("site_labels.csv", "manifest.csv", "overview.png", "README.md"):
            if z.read(f"{name}/{f}") != (folder / f).read_bytes():
                raise ValueError(f"{name}: index mismatch")
        for r in rows:
            sid = r["sample_id"]
            prefix = f"{name}/{sid}/"
            m = json.loads(z.read(prefix + "metadata.json"))
            g = m["attachments"][0]
            if (m["sample_id"], m["mol_id"], g["group"], g["attachment_index"]) != (
                    sid, r["mol_id"], r["site_group"], int(r["site_index"])):
                raise ValueError(f"{sid}: bad label")
            n = int(r["pixels"])
            scan = m["scan"]
            if (scan["shape"] != [16, n, n] or n < 128 or scan["units"] != "Hz"
                    or scan["step_xyz_A"] != [.18, .18, .1] or scan["periodic"]
                    or scan["oscillation_amplitude_pm"] not in (50., 60., 70.)
                    or scan["tip_multipole"] != "dz2" or scan["ppafm_charge_parameter"] != -.025):
                raise ValueError(f"{sid}: incompatible scan")
            np.testing.assert_allclose(scan["z_center_A"], np.arange(16)*.1 + 6.8 + float(r["amplitude_pm"])/100)
            coords = np.array(m["coords_A"])
            frame = np.array(m["pose"]["rotation_matrix"])
            np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-8)
            np.testing.assert_allclose(np.linalg.det(frame), 1., atol=1e-8)
            aligned = (coords - m["pose"]["translation_A"]) @ frame
            if r["variant"] == "base":
                if r["panel_id"].endswith("p00"):
                    geometry[r["site_group"]] = aligned
                if r["panel_id"].endswith(("p01", "p02")):
                    np.testing.assert_allclose(geometry[r["site_group"]], aligned, atol=.0002)
                by_panel.setdefault(r["panel_id"], {})[r["site_group"]] = len(ids)
            ids.append(sid)
            hashes = {}
            for fname, out in (("df_clean.npy", clean), ("df_exp.npy", noisy)):
                stack = np.load(BytesIO(z.read(prefix + fname)), allow_pickle=False)
                if stack.shape != (16, n, n) or not np.isfinite(stack).all():
                    raise ValueError(f"{sid}: incorrect stack")
                hashes[fname] = hashlib.sha256(stack.tobytes()).hexdigest()
                patch, valid = extract_patch(stack, r)
                out.append(patch)
            masks.append(valid)
            stats.append(dict(sample_id=sid, raw_sha256=hashes["df_clean.npy"], exp_sha256=hashes["df_exp.npy"],
                              coverage=round(float(valid.mean()), 5), noise_seed=m["noise_seed"],
                              site_z_A=coords[int(r["site_index"]), 2], min_z_A=coords[:, 2].min(),
                              max_z_A=coords[:, 2].max()))
    for panel, groups in by_panel.items():
        contrasts = (("F", "H"), ("F", "SH"), ("CF3", "OCF3"), ("SCH3", "SO2CH3")) if "F" in groups else PAIRS
        if "Cl" in groups:
            contrasts = (("F", "Cl"), ("Cl", "Br"), ("SH", "OH"), ("NH2", "OH"))
        elif "OCF3" in groups and "NH2" in groups:
            contrasts = (("CF3", "OCF3"), ("SCH3", "CH2CH3"), ("COOH", "OH"), ("NH2", "OH"))
        for label, foil in contrasts:
            a, b = groups[label], groups[foil]
            common = masks[a] & masks[b]
            diff = (clean[a] - clean[b])[:, common]
            rms = np.sqrt((diff**2).mean(axis=1))
            pairs.append(dict(panel_id=panel, target=label, alternative=foil, target_id=ids[a],
                              alternative_id=ids[b], closest_rms_Hz=rms[0],
                              three_height_rms_Hz=np.sqrt(np.mean(rms[list(THREE_HEIGHTS)]**2)),
                              full_rms_Hz=np.sqrt(np.mean(rms**2)), peak_layer=int(rms.argmax())))
    if len(pairs) != 40:
        raise ValueError(f"{name}: invalid contrast set")
    tmp = folder / "patches.npz.part"
    with tmp.open("wb") as file:
        np.savez(file, sample_id=np.array(ids), clean_hz=np.stack(clean), noisy_hz=np.stack(noisy),
                 valid=np.stack(masks))
    tmp.replace(folder / "patches.npz")
    write_csv(folder / "signals.csv", stats)
    write_csv(folder / "pairs.csv", pairs)
    result = dict(archive_sha256=checksum, patches_sha256=sha256(folder / "patches.npz"),
                  valid_fraction=float(np.mean(masks)), pairs=len(pairs), stacks=len(ids))
    tmp = folder / "audit.json.part"
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(folder / "audit.json")
    print(f"Audited {name}, mean patch coverage {result['valid_fraction']:.4f}", flush=True)


def previous_smiles():
    history = {}
    for folder in ["MolGenesis_HR_AFM_pilot", *(f"MolGenesis_complex_{n:03d}" for n in (1, 2, 3))]:
        path = DATA / folder / "manifest.csv"
        if path.is_file():
            for r in read_csv(path):
                history.setdefault(r["smiles"], set()).add(folder.split("_")[-1])
    return history


def swap_pairs(rows):
    """Find positional swaps without assuming anything about future batch numbers."""
    base = {(r["panel_id"], r["site_group"]): r for r in rows if r["variant"] == "base"}
    for (panel, group), a in base.items():
        if group != "H" or not panel.endswith(("p06", "p08")):
            continue
        other = panel[:-2] + f"{int(panel[-2:])+1:02d}"
        b = base[other, "H"]
        if (a["site_index"], a["azimuth_deg"], a["tilt_deg"]) != (
                b["site_index"], b["azimuth_deg"], b["tilt_deg"]):
            continue
        first, *extra = a["fixed_groups"].split("|")
        second, *rest = b["fixed_groups"].split("|")
        i, left = first.split(":")
        j, right = second.split(":")
        if i != j or extra != rest or left == right:
            raise ValueError(f"{panel}: incorrect swapped positions")
        x, y = base[panel, right], base[other, left]
        if x["smiles"] == y["smiles"] or x["formula"] != y["formula"]:
            raise ValueError(f"{panel}: swapped graphs should be distinct isomers")
        yield dict(batch=x["batch"], split=x["split"], core=x["core"], formula=x["formula"],
                   target_index=x["site_index"], other_index=i, first_id=x["sample_id"],
                   second_id=y["sample_id"], first_label=right, second_label=left,
                   fixed_groups="|".join(extra),
                   registration_stress=max(x["registration_stress"], y["registration_stress"]))


def depth_pairs(rows):
    """Order the two tilt controls by measured target z, independent of tilt sign."""
    base = {(r["panel_id"], r["site_group"]): r for r in rows if r["variant"] == "base"}
    for (panel, group), a in base.items():
        if not panel.endswith(("p01", "p06")):
            continue
        other = panel[:-2] + f"{int(panel[-2:])+1:02d}"
        b = base[other, group]
        if (a["mol_id"], a["azimuth_deg"], a["site_index"], a["fixed_groups"]) != (
                b["mol_id"], b["azimuth_deg"], b["site_index"], b["fixed_groups"]):
            continue
        if {float(a["tilt_deg"]), float(b["tilt_deg"])} != {-6., 6.}:
            continue
        low, high = sorted((a, b), key=lambda r: float(r["site_z_A"]))
        yield dict(batch=a["batch"], split=a["split"], core=a["core"], mol_id=a["mol_id"],
                   site_group=group, site_index=a["site_index"], lower_id=low["sample_id"],
                   higher_id=high["sample_id"], lower_z_A=low["site_z_A"], higher_z_A=high["site_z_A"],
                   difference_A=round(float(high["site_z_A"]) - float(low["site_z_A"]), 4),
                   registration_stress=max(a["registration_stress"], b["registration_stress"]))


def summarize(root):
    history = previous_smiles()
    graphs, ids, signals, seeds, splits = {}, set(), {}, set(), {}
    batches, samples, pairs, duplicates = [], [], [], []
    for audit_path in sorted((root / "index").glob("*/audit.json")):
        folder = audit_path.parent
        name = folder.name
        b = json.loads((folder / "verified.json").read_text())
        audit_record = json.loads(audit_path.read_text())
        if b["sha256"] != audit_record["archive_sha256"]:
            raise ValueError(f"{name}: stale audit")
        split = core_split(b["core"])
        batches.append({**b, "split": split, **audit_record})
        for info, label, sig in zip(read_csv(folder / "manifest.csv"), read_csv(folder / "site_labels.csv"),
                                    read_csv(folder / "signals.csv"), strict=True):
            sid, smiles, graph = info["sample_id"], info["smiles"], info["mol_id"]
            if sid in ids or sid != label["sample_id"] or sid != sig["sample_id"] or graph != label["mol_id"]:
                raise ValueError(f"{name}: inconsistent or duplicate ID")
            if graphs.setdefault(graph, smiles) != smiles or splits.setdefault(smiles, split) != split:
                raise ValueError(f"{name}: inconsistent graph or scaffold split")
            if sig["noise_seed"] in seeds:
                raise ValueError(f"{sid}: repeated noise seed")
            seeds.add(sig["noise_seed"])
            ids.add(sid)
            prev = signals.setdefault(sig["raw_sha256"], sid)
            if prev != sid:
                duplicates.append(dict(sample_id=sid, duplicate_of=prev))
            info.update(label)
            info.update(sig)
            samples.append(dict(batch=b["batch"], archive=name+".zip", split=split,
                                prior_batches="|".join(sorted(history.get(smiles, ()))),
                                duplicate_of=prev if prev != sid else "", **info))
        pairs.extend(dict(batch=b["batch"], split=split, **r) for r in read_csv(folder / "pairs.csv"))
    if not batches:
        return
    stress = registration_stress(samples)
    for r in samples + pairs:
        r["registration_stress"] = int(r["panel_id"] in stress)
    write_csv(root / "batches.csv", batches)
    write_csv(root / "catalog.csv", samples)
    write_csv(root / "matched_pairs.csv", pairs)
    swaps = list(swap_pairs(samples))
    if swaps:
        write_csv(root / "swap_pairs.csv", swaps)
    write_csv(root / "depth_pairs.csv", list(depth_pairs(samples)))
    print(f"Indexed {len(batches)} archives, {len(ids)} scans, {len(graphs)} graphs, "
          f"{len(duplicates)} duplicate raw stacks", flush=True)


def main(args):
    root = args.root
    last = 0.
    while True:
        work = []
        for record in sorted((root / "index").glob("*/verified.json")):
            folder = record.parent
            if not (folder / "audit.json").exists():
                work.append(folder)
        for folder in work:
            audit(folder)
        stopping = not args.until or time.time() >= args.until.timestamp() or (root / "STOP_INDEX").exists()
        if stopping or (work and time.monotonic() - last > 240) or last == 0:
            summarize(root)
            last = time.monotonic()
        if stopping:
            break
        time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA / "MolGenesis_site_run")
    parser.add_argument("--until", type=datetime.fromisoformat, help="Poll for archives until this ISO timestamp")
    args = parser.parse_args()
    main(args)
