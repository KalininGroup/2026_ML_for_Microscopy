def generate_dataset(out_dir, n=10, seed=0, prefix="scan", shape=(1024, 1024),
                     pixel_size_nm=5.0, surface_kind=None, tip_class=None,
                     balanced=True, scans="both", line_rate_hz=None,
                     tip_radius_nm=2.0, tip_half_angle_deg=15.0, tip_profile="cone",
                     confounders="random", conf=None, formats=("png", "npy"),
                     channels=("trace",), png_percentiles=(0.5, 99.5),
                     save_truth=False, save_masks=True, masks_dir="masks",
                     mask_mode="affected", mask_threshold_nm=0.1, mask_value=255,
                     workers=1, overwrite=True,
                     simulator_dir=r"C:\Users\h99233jj\Downloads\challenge_3_10_participants_gated_only",
                     verbose=True):
    """Generate a tip-degradation image dataset (and artifact masks) from the simulator.

    Self-contained: paste this one function into a notebook cell and call it.
    Returns the dataset.csv as a pandas DataFrame (a list of dicts without pandas).

    out_dir          output folder: images/, masks/, dataset.csv, run_config.json
    n, seed          number of samples; sample i uses seed + i (replayable)
    prefix           file name prefix
    shape            (ny, nx) in pixels, ny >= 32; 1024 x 1024 is full size
    pixel_size_nm    one value, or a list to draw from per sample
    surface_kind     list of kinds (None = all), e.g. ["beads", "pores"]
    tip_class        list of classes (None = all), e.g. ["clean", "double_tip"]
    balanced         cycle through classes/kinds evenly instead of random draws
    scans            "0", "90" (perpendicular rescan) or "both"
    line_rate_hz     None = chosen by the simulator from the seed
    tip_*            baseline tip before degradation
    confounders      "random", "default" or "none"; conf = {"line_noise_nm": 0.2}
    formats          any of "png" (viewing only, contrast stretched), "npy" (float32 nm), "tiff"
    channels         any of "trace", "retrace", "ideal" (noise-free contact image)
    png_percentiles  percentiles mapped to black/white in the PNGs
    save_truth       also save truth/*.npz (true surface, per-line tip radius, ideal images)
    save_masks       save one binary mask PNG per sample and scan angle in masks_dir:
                     0 = clean pixel, mask_value (default 1) = pixel affected by the tip
                     artifact. Same height and width as the images. Clean tips give all 0.
    masks_dir        folder for the masks: relative to out_dir, or absolute
    mask_mode        "affected": pixels where the degraded-tip image differs from what the
                     undamaged base tip would give by more than mask_threshold_nm
                     (damage on flat substrate marks nothing)
                     "lines": every pixel of every scan line from the onset line on
    mask_value       use 255 to make the masks visible in an image viewer
    workers          >1 uses threads (a notebook cannot spawn worker processes on Windows)
    overwrite        True: reuse out_dir; files from an earlier run in out_dir that follow
                     this function's naming (<prefix>_NNNNN_*) are deleted first so the CSV
                     and the folders always agree. False: raise if dataset.csv exists.
    simulator_dir    folder containing simulator/ (the package root, its code/ folder, or
                     the simulator/ folder itself); the current folder and its parents
                     are searched if this does not work
    """
    params = dict(locals())  # recorded in run_config.json

    import csv
    import json
    import platform
    import struct
    import sys
    import time
    import zlib
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import fields, replace
    from pathlib import Path

    import numpy as np

    def as_list(value):
        if value is None:
            return None
        return [value] if isinstance(value, (str, int, float)) else list(value)

    # ---- 1. locate and import the simulator ----------------------------------
    candidates = []
    if simulator_dir:
        p = Path(simulator_dir).expanduser()
        if p.name == "simulator":
            p = p.parent
        candidates += [p, p / "code"]
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        candidates += [folder, folder / "code"]
    root = next((c for c in candidates
                 if (c / "simulator" / "__init__.py").is_file()
                 and (c / "simulator" / "twin.py").is_file()), None)
    if root is None:
        raise FileNotFoundError(
            "Could not find the 'simulator' package. Set simulator_dir to the folder "
            "that contains simulator/ (e.g. <package>\\code).")
    root = root.resolve()
    loaded = sys.modules.get("simulator")
    if loaded is not None and Path(getattr(loaded, "__file__", None) or "").resolve().parent \
            != (root / "simulator"):
        for name in [k for k in sys.modules if k == "simulator" or k.startswith("simulator.")]:
            del sys.modules[name]  # a different copy was imported earlier
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from simulator import surfaces, tips, twin

    # ---- 2. validate the arguments ---------------------------------------------
    if isinstance(shape, (int, np.integer)):
        shape = (shape, shape)
    ny, nx = (int(v) for v in shape)
    n, seed = int(n), int(seed)
    scans = str(scans)
    formats = list(dict.fromkeys(as_list(formats)))
    channels = list(dict.fromkeys(as_list(channels)))
    kinds = as_list(surface_kind) or list(surfaces.SURFACE_KINDS)
    classes = as_list(tip_class) or list(tips.CLASSES)
    pitches = [float(v) for v in as_list(pixel_size_nm)]
    conf = dict(conf or {})
    conf_names = [f.name for f in fields(twin.Confounders)]
    if n < 1 or seed < 0:
        raise ValueError("n must be >= 1 and seed >= 0")
    if ny < 32 or nx < 1:
        raise ValueError("shape needs ny >= 32 and nx >= 1")
    if scans not in ("0", "90", "both"):
        raise ValueError("scans must be '0', '90' or 'both'")
    if not formats or not set(formats) <= {"png", "npy", "tiff"}:
        raise ValueError("formats must be chosen from png, npy, tiff")
    if not channels or not set(channels) <= {"trace", "retrace", "ideal"}:
        raise ValueError("channels must be chosen from trace, retrace, ideal")
    if not set(kinds) <= set(surfaces.SURFACE_KINDS):
        raise ValueError(f"surface_kind must be chosen from {surfaces.SURFACE_KINDS}")
    if not set(classes) <= set(tips.CLASSES):
        raise ValueError(f"tip_class must be chosen from {tips.CLASSES}")
    if tip_profile not in tips.PROFILES:
        raise ValueError(f"tip_profile must be one of {tips.PROFILES}")
    if confounders not in ("random", "default", "none"):
        raise ValueError("confounders must be 'random', 'default' or 'none'")
    if not set(conf) <= set(conf_names):
        raise ValueError(f"conf keys must be chosen from {conf_names}")
    if not pitches or any(not (v > 0 and np.isfinite(v)) for v in pitches):
        raise ValueError("pixel_size_nm values must be positive")
    if not 0 <= png_percentiles[0] < png_percentiles[1] <= 100:
        raise ValueError("png_percentiles needs 0 <= low < high <= 100")
    if mask_mode not in ("affected", "lines"):
        raise ValueError("mask_mode must be 'affected' or 'lines'")
    if mask_threshold_nm < 0 or not 1 <= int(mask_value) <= 255:
        raise ValueError("mask_threshold_nm must be >= 0 and mask_value in 1..255")
    if int(workers) < 1:
        raise ValueError("workers must be >= 1")

    # ---- 3. output folders -------------------------------------------------------
    out = Path(out_dir).expanduser().resolve()
    csv_path = out / "dataset.csv"
    if csv_path.exists() and not overwrite:
        raise FileExistsError(f"{csv_path} exists; use a new out_dir or overwrite=True")
    img_dir, truth_dir = out / "images", out / "truth"
    mdir = Path(masks_dir)
    mask_dir = mdir if mdir.is_absolute() else out / mdir
    if csv_path.exists():  # remove files of the earlier run (only our naming pattern)
        removed = 0
        for folder in (img_dir, truth_dir, mask_dir):
            if folder.is_dir() and (folder == out or out in folder.parents):
                for old in folder.glob(f"{prefix}_[0-9][0-9][0-9][0-9][0-9]_*"):
                    if old.suffix in (".png", ".npy", ".tiff", ".npz"):
                        old.unlink()
                        removed += 1
        if verbose and removed:
            print(f"Removed {removed} files from the previous run in {out}")
    img_dir.mkdir(parents=True, exist_ok=True)
    if save_truth:
        truth_dir.mkdir(exist_ok=True)
    if save_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)

    # ---- 4. helpers -----------------------------------------------------------------
    def save_gray_png(path, u8):
        h, w = u8.shape
        raw = np.hstack([np.zeros((h, 1), np.uint8), u8]).tobytes()

        def chunk(tag, data):
            body = tag + data
            return (struct.pack(">I", len(data)) + body
                    + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n"
                               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                               + chunk(b"IDAT", zlib.compress(raw, 6))
                               + chunk(b"IEND", b""))

    def write_png(path, array):
        a = np.asarray(array, dtype=np.float64)
        vmin, vmax = (float(v) for v in np.percentile(a, list(png_percentiles)))
        if not vmax > vmin:
            vmax = vmin + 1.0
        save_gray_png(path, np.rint(np.clip((a - vmin) / (vmax - vmin), 0, 1) * 255)
                      .astype(np.uint8))
        return vmin, vmax

    def write_tiff(path, array):
        try:
            import tifffile
        except ImportError:
            raise RuntimeError("tiff output needs the 'tifffile' package")
        tifffile.imwrite(str(path), np.asarray(array, dtype=np.float32))

    base = tips.TipState(radius_nm=float(tip_radius_nm),
                         half_angle_deg=float(tip_half_angle_deg), profile=tip_profile)
    rescan_offset = 2 ** 31  # keeps the 90-degree noise independent of the 0-degree noise
    channel_key = {"trace": "height_trace", "retrace": "height_retrace", "ideal": "ideal"}

    def artifact_mask(surface, ideal, pitch, angle, degraded, onset):
        """True where the tip artifact acts (see the docstring)."""
        if not degraded:
            return np.zeros(ideal.shape, bool)
        if mask_mode == "lines":
            mask = np.zeros(ideal.shape, bool)
            mask[(onset if angle == 0 else 0):] = True
            return mask
        clean = twin.dilate_rows(surface, tips.hold_tip_state(base, ideal.shape[0]),
                                 pitch, scan_angle_deg=angle).astype(np.float64)
        clean += base.z_offset_nm
        return np.abs(ideal.astype(np.float64) - clean) > mask_threshold_nm

    def plan_sample(i):
        sample_seed = seed + i
        rng = np.random.Generator(np.random.PCG64([sample_seed, 99]))
        if balanced:
            cls = classes[i % len(classes)]
            kind = kinds[(i + i // len(classes)) % len(kinds)]
        else:
            cls = classes[int(rng.integers(len(classes)))]
            kind = kinds[int(rng.integers(len(kinds)))]
        return sample_seed, cls, kind, float(pitches[int(rng.integers(len(pitches)))])

    columns = ["sample_id", "scan_angle_deg", "channel"]
    columns += [f"file_{f}" for f in formats]
    columns += ["seed", "noise_seed", "surface_kind", "surface_seed", "pixel_size_nm",
                "surface_ny", "surface_nx", "image_ny", "image_nx",
                "degradation_class", "degradation_class_id", "is_degraded",
                "onset_line_scan0", "onset_line_in_scan", "tip_mode", "tip_params",
                "base_tip_radius_nm", "base_tip_half_angle_deg", "base_tip_profile",
                "final_tip_radius_nm", "line_rate_hz", "confounder_mode"]
    columns += [f"conf_{c}" for c in conf_names]
    columns += ["png_vmin", "png_vmax", "min_nm", "max_nm", "truth_file"]
    if save_masks:
        columns += ["mask_file", "mask_fraction"]

    def to_json(o):
        return o.item() if hasattr(o, "item") else str(o)

    # ---- 5. one sample -> its CSV rows ------------------------------------------------
    def do_sample(i):
        try:
            sample_seed, cls, kind, pitch = plan_sample(i)
            surface = surfaces.generate_surface(kind, seed=sample_seed, shape=(ny, nx),
                                                pixel_size_nm=pitch)
            schedule, meta = tips.sample_tip_schedule(cls, seed=sample_seed,
                                                      pixel_size_nm=pitch, n_lines=ny,
                                                      base=base)
            if confounders == "random":
                c = twin.sample_confounders(sample_seed)
            elif confounders == "default":
                c = twin.Confounders()
            else:
                c = twin.NO_CONFOUNDERS
            if conf:
                c = replace(c, **{k: float(v) for k, v in conf.items()})
            rate = (float(line_rate_hz) if line_rate_hz is not None
                    else twin.sample_line_rate_hz(sample_seed, pitch))
            rescan_seed = sample_seed + rescan_offset

            scan = {}
            if scans in ("0", "both"):
                scan[0] = twin.simulate_scan(surface, schedule, pitch, seed=sample_seed,
                                             confounders=c, line_rate_hz=rate)
            if scans in ("90", "both"):  # holds the final tip state of the schedule
                scan[90] = twin.rescan_perpendicular(surface, schedule, pitch,
                                                     seed=rescan_seed, confounders=c,
                                                     line_rate_hz=rate)

            stem = f"{prefix}_{i:05d}"
            degraded = cls != "clean"
            truth_rel = ""
            if save_truth:
                truth_rel = f"truth/{stem}_truth.npz"
                arrays = {"true_surface": surface,
                          "radius_per_line_scan0": tips.radius_per_line(schedule),
                          "z_offset_per_line_scan0": np.array(
                              [t.z_offset_nm for t in schedule], dtype=np.float32)}
                for angle, s in scan.items():
                    arrays[f"ideal_{angle}deg"] = s["ideal"]
                np.savez_compressed(out / truth_rel, **arrays)

            masks = {}
            if save_masks:
                for angle, s in scan.items():
                    mask = artifact_mask(surface, s["ideal"], pitch, angle, degraded,
                                         meta["onset_line"])
                    name = f"{stem}_{angle}deg_mask.png"
                    save_gray_png(mask_dir / name, mask.astype(np.uint8) * np.uint8(mask_value))
                    masks[angle] = ((mdir / name).as_posix(), float(mask.mean()))

            conf_values = {f"conf_{f.name}": float(getattr(c, f.name)) for f in fields(c)}
            rows = []
            for angle, s in scan.items():
                for channel in channels:
                    array = np.asarray(s[channel_key[channel]], dtype=np.float32)
                    row = {
                        "sample_id": i, "scan_angle_deg": angle, "channel": channel,
                        "seed": sample_seed,
                        "noise_seed": sample_seed if angle == 0 else rescan_seed,
                        "surface_kind": kind, "surface_seed": sample_seed,
                        "pixel_size_nm": pitch, "surface_ny": ny, "surface_nx": nx,
                        "image_ny": array.shape[0], "image_nx": array.shape[1],
                        "degradation_class": cls,
                        "degradation_class_id": meta["degradation_class"],
                        "is_degraded": int(degraded),
                        "onset_line_scan0": meta["onset_line"],
                        "onset_line_in_scan": (meta["onset_line"] if angle == 0
                                               else (0 if degraded else -1)),
                        "tip_mode": "scheduled" if angle == 0 else "held_final_state",
                        "tip_params": json.dumps(meta["tip_params"], default=to_json),
                        "base_tip_radius_nm": base.radius_nm,
                        "base_tip_half_angle_deg": base.half_angle_deg,
                        "base_tip_profile": base.profile,
                        "final_tip_radius_nm": float(schedule[-1].radius_nm),
                        "line_rate_hz": float(rate),
                        "confounder_mode": confounders + ("+overrides" if conf else ""),
                        "png_vmin": "", "png_vmax": "",
                        "min_nm": float(array.min()), "max_nm": float(array.max()),
                        "truth_file": truth_rel, **conf_values,
                    }
                    for fmt in formats:
                        rel = f"images/{stem}_{angle}deg_{channel}.{fmt}"
                        if fmt == "npy":
                            np.save(out / rel, array)
                        elif fmt == "tiff":
                            write_tiff(out / rel, array)
                        else:
                            row["png_vmin"], row["png_vmax"] = write_png(out / rel, array)
                        row[f"file_{fmt}"] = rel
                    if save_masks:
                        row["mask_file"], row["mask_fraction"] = masks[angle]
                    rows.append(row)
            return rows
        except Exception as exc:
            raise RuntimeError(f"sample {i} failed: {type(exc).__name__}: {exc}") from exc

    # ---- 6. run -----------------------------------------------------------------------
    (out / "run_config.json").write_text(json.dumps(
        {"call": params, "simulator_root": str(root), "python": platform.python_version(),
         "numpy": np.__version__, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
        indent=2, default=str))

    t0 = time.time()
    n_images = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        pool = ThreadPoolExecutor(int(workers)) if int(workers) > 1 else None
        try:
            results = pool.map(do_sample, range(n)) if pool else map(do_sample, range(n))
            for i, rows in enumerate(results):
                writer.writerows(rows)
                fh.flush()
                n_images += len(rows)
                if verbose:
                    r = rows[0]
                    print(f"[{i + 1}/{n}] {r['degradation_class']:<16} on "
                          f"{r['surface_kind']:<15} {r['pixel_size_nm']:g} nm/px "
                          f"({time.time() - t0:.0f} s)", flush=True)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
    if verbose:
        print(f"Done: {n} samples, {n_images} images"
              + (f", {n * (2 if scans == 'both' else 1)} masks" if save_masks else "")
              + f", {time.time() - t0:.0f} s. Output: {out}")

    '''try:
        import pandas as pd
        return pd.read_csv(csv_path)
    except ImportError:
        with open(csv_path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))'''