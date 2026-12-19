"""Deterministic analysis of the deposited ACS movie frames. No learned image processing."""

from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, signal
from movies.annotate import MOVIES, get_movie

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "movies/.cache"
DERIVED = ROOT / "evidence"
IDS = np.arange(71, 81)
SIZE = 200
PAD = 52
BAR_NM = {"S1": 5.0, "S2": 10.0}
# For native coordinates, the lower-left bars occupy different row bands.
BAR_ROWS = {"S1": (659, 664), "S2": (661, 664)}
MAP = pd.read_csv(ROOT / "data/movie-frame-pulse-map.csv")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract(folder=CACHE, download=False, out=DERIVED, raw=ROOT / "outputs/frames"):
    """Rebuild compact, offline numerical inputs from the two verified 678x678 MP4s."""
    if shutil.which("ffmpeg"):
        binary = "ffmpeg"
    else:
        import imageio_ffmpeg

        binary = imageio_ffmpeg.get_ffmpeg_exe()
    out, raw = Path(out), Path(raw)
    out.mkdir(exist_ok=True, parents=True)
    raw.mkdir(exist_ok=True, parents=True)
    records = []
    for movie, spec in MOVIES.items():
        path = get_movie(Path(folder), spec, download)  # includes the ACS MD5 check
        x, y = spec["after"]
        cmd = [
            binary,
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            r"select=eq(n\,0)+between(n\,71\,80)",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "11",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        buf = subprocess.run(cmd, capture_output=True, check=True).stdout
        decoded = np.frombuffer(buf, np.uint8).reshape((11, 678, 678, 3))
        rgb = decoded[1:]
        for i, arr in zip(IDS, rgb):
            Image.fromarray(arr).save(raw / f"{movie}-{i}.png")
        grey = np.stack([np.asarray(Image.fromarray(a).convert("L")) for a in rgb])
        untreated = Image.fromarray(decoded[0])
        untreated.save(raw / f"{movie}-0.png")
        base = np.asarray(untreated.convert("L"))[y : y + SIZE, x : x + SIZE]
        # These are literal samples from decoded frames, no rescaling or smoothing.
        store = out / f"{movie}-windows.npz"
        np.savez_compressed(
            store,
            roi=grey[:, y - PAD : y + SIZE + PAD, x - PAD : x + SIZE + PAD],
            bar=grey[:, 650:670, :220],
            full80=rgb[-1],
            control0=base,
            origin_xy=[x - PAD, y - PAD],
            frames=IDS,
        )
        rec = dict(
            movie=movie,
            filename=spec["name"],
            source_md5=spec["md5"],
            source_url=f"https://ndownloader.figshare.com/files/{spec['id']}",
            derived_file=store.name,
            derived_sha256=digest(store),
            frames=[0, *IDS.tolist()],
            decoder=subprocess.check_output(
                [binary, "-version"], text=True
            ).splitlines()[0],
        )
        records.append(rec)
    (out / "frames.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def inputs(folder=DERIVED):
    data = {}
    for rec in json.loads((folder / "frames.json").read_text()):
        path = folder / rec["derived_file"]
        movie = rec["movie"]
        if (
            digest(path) != rec["derived_sha256"]
            or rec["source_md5"] != MOVIES[movie]["md5"]
        ):
            raise ValueError(f"{movie} evidence checksum mismatch")
        with np.load(path, allow_pickle=False) as z:
            data[movie] = {k: z[k] for k in z.files}
        maprows = MAP[MAP.movie_id == movie].set_index("frame_index_0_based").loc[IDS]
        if not (
            np.array_equal(data[movie]["frames"], IDS)
            and np.array_equal(maprows.power_label_mW, np.repeat([8.9, 9.2], 5))
            and np.array_equal(maprows.figure_s5_step, np.repeat([15, 16], 5))
            and np.array_equal(maprows.inferred_nominal_pulse_ordinal, IDS)
            and (maprows.publisher_filename == rec["filename"]).all()
        ):
            raise ValueError("Check movie frames and experimental pulse mapping")
    return data


def scale_table(data):
    """Measure width of the contiguous bright bar through x=100, three thresholds."""
    out = []
    for m, content in data.items():
        a, b = BAR_ROWS[m]
        for i, bar in zip(IDS, content["bar"]):
            line = bar[a - 650 : b - 650].mean(axis=0)
            for threshold in (215, 225, 235):
                dark = np.where(line < threshold)[0]
                left = dark[dark < 100][-1] + 1
                right = dark[dark > 100][0] - 1
                width = right - left + 1
                out.append(
                    dict(
                        movie=m,
                        frame=i,
                        cutoff=threshold,
                        x0=left,
                        x1=right,
                        bar_px=width,
                        bar_nm=BAR_NM[m],
                        nm_px=BAR_NM[m] / width,
                    )
                )
    return pd.DataFrame(out)


def correlate(reference, moving, size, sigma):
    """Integer translation that maximizes local zero-mean normalized cross-correlation."""

    def filt(im):
        a = im.astype(float)
        return ndimage.gaussian_filter(a, sigma) - ndimage.gaussian_filter(a, 22.0)

    pad = (reference.shape[0] - size) // 2
    patch = filt(reference)[pad : pad + size, pad : pad + size]
    patch -= patch.mean()
    # Restrict the displacement range for each matching window.
    src = filt(moving)[pad - PAD : pad + size + PAD, pad - PAD : pad + size + PAD]

    def sums(x):
        ii = np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return (
            ii[size:, size:]
            - ii[size:, :-size]
            - ii[:-size, size:]
            + ii[:-size, :-size]
        )

    variance = sums(src**2) - sums(src) ** 2 / patch.size
    corr = signal.fftconvolve(src, patch[::-1, ::-1], mode="valid") / np.sqrt(
        variance * (patch**2).sum()
    )
    y, x = np.unravel_index(np.argmax(corr), corr.shape)
    return int(x - PAD), int(y - PAD), float(corr[y, x]), float(corr[PAD, PAD])


def register(data):
    """Follow the reference in frame 80. Unfiltered native pixels for all measurements."""
    out = []
    images = {}
    for m, content in data.items():
        refs = content["roi"]
        images[m, 0] = content["control0"]
        for i, im in zip(IDS, refs):
            tests = [
                correlate(refs[-1], im, n, s)
                for n, s in [(176, 2.0), (144, 1.0), (200, 3.0)]
            ]
            dx, dy, score, raw = tests[0]
            x, y = content["origin_xy"] + [PAD + dx, PAD + dy]
            dev = max(np.hypot(tx - dx, ty - dy) for tx, ty, _, _ in tests)
            images[m, i] = im[PAD + dy : PAD + dy + SIZE, PAD + dx : PAD + dx + SIZE]
            out.append(
                dict(
                    movie=m,
                    frame=i,
                    power_mW=8.9 if i <= 75 else 9.2,
                    x0_px=x,
                    y0_px=y,
                    dx_px=dx,
                    dy_px=dy,
                    ncc=score,
                    before_ncc=raw,
                    max_shift_change_px=dev,
                    at_search_boundary=max(abs(dx), abs(dy)) == PAD,
                )
            )
    return images, pd.DataFrame(out)


def strip(im, offset=0.0, angle=20.5, span=15):
    """Average a bilinearly interpolated strip normal to the annotated S1 bands."""
    a = np.deg2rad(angle)
    s = np.arange(70.0)
    q = np.arange(-span, span + 1)[:, None] + offset
    # (539,245) in native frame 80. Hold the mid-point fixed as angle varies.
    mid = np.deg2rad(20.5)
    x = 539 - 386 - 31 * np.sin(mid) - (s - 31) * np.sin(a) + q * np.cos(a)
    y = 245 - 166 + 31 * np.cos(mid) + (s - 31) * np.cos(a) + q * np.sin(a)
    return ndimage.map_coordinates(
        im.astype(float), [y, x], order=1, mode="nearest"
    ).mean(axis=0)


def profile_table(images, nm_px):
    rows = []
    profiles = []
    for i in IDS:
        for shift in (-10, 0, 10):
            for angle in (18.5, 20.5, 22.5):
                line = strip(images["S1", i], shift, angle, 10)
                smooth = ndimage.gaussian_filter1d(line, 1.0)
                windows = [(2, 19), (23, 39), (45, 64)]
                idx = [a + np.argmin(smooth[a:b]) for a, b in windows]
                widths = np.diff(idx)
                prominences = [
                    np.max(smooth[a:b]) - smooth[k] for (a, b), k in zip(windows, idx)
                ]
                # Minima windows were selected on frame 80. Report boundary hits explicitly.
                rows.append(
                    dict(
                        frame=i,
                        power_mW=8.9 if i <= 75 else 9.2,
                        offset_px=shift,
                        angle_deg=angle,
                        band1=idx[0],
                        band2=idx[1],
                        band3=idx[2],
                        d12_nm=widths[0] * nm_px,
                        d23_nm=widths[1] * nm_px,
                        mean_nm=widths.mean() * nm_px,
                        min_contrast=min(prominences),
                        boundary_hit=any(
                            k in (a, b - 1) for (a, b), k in zip(windows, idx)
                        ),
                    )
                )
                if angle == 20.5:
                    profiles.append(
                        pd.DataFrame(
                            dict(
                                frame=i,
                                offset_px=shift,
                                s_px=np.arange(len(line)),
                                s_nm=np.arange(len(line)) * nm_px,
                                intensity=line,
                                smoothed=smooth,
                            )
                        )
                    )
    return pd.DataFrame(rows), pd.concat(profiles, ignore_index=True)


def spectrum(im, nm_px, nfft=512):
    """Hann-windowed mean-subtracted DFT. Padding samples the spectrum more densely."""
    h, w = im.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    x = im.astype(float)
    data = (x - np.average(x, weights=window)) * window
    p = np.abs(np.fft.fftshift(np.fft.fft2(data, s=(nfft, nfft)))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(nfft, d=nm_px))
    return f, p


def patch(im, movie):
    # S1 crops the fringe family. S2 uses periodic contrast adjacent to the dark cluster.
    return im[45:169, 73:197] if movie == "S1" else im[:96, :96]


def fft_table(images, scale):
    rows = []
    specs = {}
    for m in ["S1", "S2"]:
        for i in [0, *IDS]:
            region = patch(images[m, i], m)
            f, p = spectrum(region, scale[m])
            X, Y = np.meshgrid(f, f)
            rho = np.hypot(X, Y)
            angle = np.degrees(np.arctan2(Y, X)) % 180.0
            # Report a conditional search, never an unconstrained phase assignment.
            if m == "S1":
                use = (rho >= 0.95) & (rho <= 2.1) & (np.abs(angle - 110.5) < 25)
            else:
                use = (rho >= 2.7) & (rho <= 4.2)
            y, x = np.unravel_index(np.where(use, p, 0.0).argmax(), p.shape)
            rows.append(
                dict(
                    movie=m,
                    frame=i,
                    power_mW=0.0 if i == 0 else (8.9 if i <= 75 else 9.2),
                    peak_inv_nm=rho[y, x],
                    period_nm=1 / rho[y, x],
                    direction_deg=angle[y, x],
                    peak_over_median=p[y, x] / np.median(p[use]),
                    bin_inv_nm=1 / (len(region) * scale[m]),
                    patch_px=len(region),
                )
            )
            if i in (0, 75, 80):
                specs[m, i] = (f, p)
    return pd.DataFrame(rows), specs


def analyze():
    data = inputs()
    bars = scale_table(data)
    nm = {m: float(BAR_NM[m] / g.bar_px.median()) for m, g in bars.groupby("movie")}
    im, reg = register(data)
    bands, profiles = profile_table(im, nm["S1"])
    peaks, spec = fft_table(im, nm)
    return dict(
        raw=data,
        scales=nm,
        bars=bars,
        images=im,
        registration=reg,
        bands=bands,
        profiles=profiles,
        peaks=peaks,
        spectra=spec,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Rebuild the numerical TEM inputs in a separate directory"
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reextracted")
    parser.add_argument("--movie-dir", type=Path, default=CACHE)
    a = parser.parse_args()
    print(extract(a.movie_dir, a.download, a.out))
