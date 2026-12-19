"""Inputs of the paper height model, from one tilt-0 frame and frames at stage tilts: the image and, per tilt, the
height from semi-global matching (stereo.py) with its validity. All maps on the tilt-0 pixel grid, downsampled by
``ds`` (block mean)."""
import numpy as np
import cv2
from stereo import stereo_height

ZSCALE = 30.0           # um: heights enter and leave the network divided by this


def block(x, ds):
    if ds == 1:
        return x
    H, W = x.shape
    return x[:H // ds * ds, :W // ds * ds].reshape(H // ds, ds, W // ds, ds).mean((1, 3))


def norm_img(im):
    lo, hi = np.percentile(im, (1, 99))
    return ((im - lo) / max(hi - lo, 1e-6) - 0.5).astype(np.float32)


def features(ref, tilted, phi, px_um, ds=2, sig=2.0, zrange=(-20.0, 80.0), full=None):
    """ref: tilt-0 frame (H, W); tilted: {tilt_deg: frame}. Returns (C, H/ds, W/ds) float32. ``full``: a list that
    receives the stereo heights at the frames' own resolution (for the refinement stage)."""
    ch = [norm_img(block(ref.astype(np.float32), ds))]
    a = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), sig)
    for tl in sorted(tilted):
        b = cv2.GaussianBlur(tilted[tl].astype(np.float32), (0, 0), sig)
        z = stereo_height(a, b, float(tl), phi, px_um, zrange[0], zrange[1], block=5, p1=8, p2=96, uniq=0, speckle=0)
        if full is not None:
            full.append(z)
        ok = np.isfinite(z)
        zf = np.where(ok, z, 0.0)
        # block means of the valid heights and the valid fraction
        w = block(ok.astype(np.float32), ds)
        zz = block(zf.astype(np.float32), ds) / np.maximum(w, 1e-6)
        ch += [(np.where(w > 0, zz, 0.0) / ZSCALE).astype(np.float32), w.astype(np.float32)]
    return np.stack(ch)


def fuse_sharp(frames, win=31):
    """Per-pixel sharpest of a few frames at different WDs (local Laplacian energy): an all-in-focus input image
    when the depth of field is much smaller than the relief (S2-d)."""
    if len(frames) == 1:
        return frames[0].astype(np.float32)
    F = []
    for f in frames:
        g = cv2.GaussianBlur(f.astype(np.float32), (0, 0), 1.0)
        F.append(cv2.blur(cv2.Laplacian(g, cv2.CV_32F) ** 2, (win, win)))
    k = np.argmax(np.array(F), 0)
    return np.take_along_axis(np.array(frames, np.float32), k[None], 0)[0]


# per task: the frames of collect_train.py / the tool -> the network inputs
#   S2-c: frames at 98 nm, the middle-height frame of each tilt, maps at ds 2 (196 nm)
#   S2-d: tilt-0 frames at 24.5 nm, tilted frames at 49 nm (1024 x 768 store), fused, all brought to 98 nm, ds 1
PREP = {"S2-c": dict(pre0=1, pre_t=1, ds=2, fuse=False), "S2-d": dict(pre0=4, pre_t=2, ds=1, fuse=True)}


def task_features(task, frames0, hts0, tilted_frames, hts_t, phi, px0_um, use_h=(10.0, 30.0, 50.0), extra=None):
    """frames0: tilt-0 frames at heights hts0 (full store); tilted_frames: {tilt: frames at heights hts_t}.
    ``extra``: a dict that receives the full-resolution tilt-0 image and the stereo heights (refinement inputs)."""
    P = PREP[task]

    def pick(frames, hts):
        if not P["fuse"]:
            return frames[int(np.argmin(np.abs(np.asarray(hts) - 30.0)))].astype(np.float32)
        ks = sorted({int(np.argmin(np.abs(np.asarray(hts) - u))) for u in use_h})
        return fuse_sharp([frames[k] for k in ks])
    ref_full = pick(frames0, hts0)
    ref = block(ref_full, P["pre0"])
    tl = {t: block(pick(f, hts_t), P["pre_t"]) for t, f in tilted_frames.items()}
    full = []
    x = features(ref, tl, phi, px0_um * P["pre0"], P["ds"], full=full)
    if extra is not None:
        extra["image"] = ref_full; extra["stereo"] = full
    return x


def refine_inputs(image, coarse_um, stereo):
    """Refinement inputs at the full frame resolution: the tilt-0 image, the coarse height (network 1, upsampled
    bilinearly) and the stereo heights with their validity (nearest)."""
    H, W = image.shape
    up = lambda z, m: cv2.resize(z.astype(np.float32), (W, H), interpolation=m)
    ch = [norm_img(image.astype(np.float32)), up(coarse_um, cv2.INTER_LINEAR) / ZSCALE]
    for z in stereo:
        ok = np.isfinite(z)
        ch += [up(np.where(ok, z, 0.0), cv2.INTER_NEAREST) / ZSCALE, up(ok.astype(np.float32), cv2.INTER_NEAREST)]
    return np.stack(ch).astype(np.float32)
