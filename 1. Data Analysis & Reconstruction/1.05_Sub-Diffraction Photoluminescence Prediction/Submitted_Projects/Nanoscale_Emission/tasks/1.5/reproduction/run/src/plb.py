"""Shared helpers for the PL-brightness pipeline (task 1.5).

Frames used everywhere
----------------------
* AFM frame (micrometres): the time-resolved EFM scan covers x in [0, 20], y in [0, 10].
  Pixel (i, j) of the 64 x 128 grid has its centre at x = (j + 0.5) * 20/128, y = (i + 0.5) * 10/64.
* Canvas: 128 x 128 pixels at the same 156.25 nm pitch, y in [-5, 15], x in [0, 20]. Rows 32..95 are the
  AFM grid. The canvas exists because the 20 x 20 um KPFM scan measures height beyond the 20 x 10 um strip.
* Optical frame (micrometres): u = (c - 19.5) * 0.5, v = (r - 10.5) * 0.5 for continuous ROI indices (r, c);
  0.5 um is the raw PL pixel (45 um / 90 px).
* Registration (optical -> AFM): X = m (cos(phi) u - sin(phi) v) + 10 + tx,  Y = m (sin(phi) u + cos(phi) v) + 5 + ty.
"""
import hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parent.parent
DATA15 = Path(os.environ['PLB_DATA15']).resolve()
INSTFREQ = DATA15 / 'instfreq.npy'
RAWH5 = DATA15 / 'wrinkle705_00.h5'
OUT = Path(os.environ.get('PLB_OUT', ROOT / 'out'))
FIG = Path(os.environ.get('PLB_FIG', ROOT / 'figures'))

# md5 digests published in the Zenodo record 24968106 (file listing of the record API).
ZENODO_MD5 = {
    'wrinkle705.ibw': '5a60ec003a5798d8fae2791c439df203', 'shift.npy': 'd2d1636bf13aa1e9f10f87fb26427511',
    'tfp.npy': '03c7e29d445326614adf812eba21e81f', 'topo.npy': '5beca72e5bf2c34e9383f281df269916',
    'PL_brightness_raw.txt': '4c3445527f7bf869ca2a7cc1652c45c1', 'PL_brightness_ROI.npy': '73f464e3a6fb60175490b8189e875d2e',
    'valley1_640nm_histogram_data.txt': '9d08c3610da0e13bfb2677275c6da580', 'peak1_640nm_histogram_data.txt': '25277c933f02142ca1aecae5f4a811d3',
    'valley3_640nm_histogram_data.txt': '5bfbf1ec52b6af144a29c3f241bd2f36', 'wrinkle_region_kpfm.ibw': 'a489b4e44eb41d09b119b691e02b23c9',
    'peak2_640nm_histogram_data.txt': '9c2ea131b58c2896495ac49aced3207c', 'peak3_640nm_histogram_data.txt': '5b23ba9f9dde9730b7ec9570b05b7813',
    'instfreq.npy': '219a7af4512dafe75a64149f6d9ed98d', 'valley2_640nm_histogram_data.txt': '1df1ec715697b7ba76c2d8315629136b',
    'wrinkle705_00.h5': '7bb5cad9111143cb4114b6942ba735ac'}
ROLES = {
    'PL_brightness_raw.txt': 'Raw 90 x 90 optical PL image (45 um). Source of the crop; native optical grid of the forward operator; noise-floor estimate.',
    'PL_brightness_ROI.npy': 'UW 22 x 40 crop. Scored optical target and training labels.',
    'topo.npy': 'trEFM-pass height on the 128 x 64 AFM grid (raw, unflattened). Height predictor and AFM-AFM registration anchor.',
    'wrinkle705.ibw': 'Igor wave of the trEFM scan: axis scaling and height (identical to topo.npy); other three layers are empty.',
    'wrinkle_region_kpfm.ibw': '20 x 20 um, 256 x 256 KPFM scan: height, amplitude, phase, surface potential. Registered to the AFM grid by height.',
    'tfp.npy': 'Published time-to-frequency-peak map. Channel comparison.',
    'shift.npy': 'Published frequency-shift map. Channel comparison.',
    'instfreq.npy': 'Processed instantaneous-frequency traces (64 x 128 x 40000, 10 MHz). Trace-derived features, compared with tfp/shift.',
    'wrinkle705_00.h5': 'Raw trEFM HDF5 (deflection, SVD, FFTA products). Second source of trace features; stored tfp/shift compared with the published maps.',
    'peak1_640nm_histogram_data.txt': 'Time-resolved PL decay, region A.', 'peak2_640nm_histogram_data.txt': 'Time-resolved PL decay, region B.',
    'peak3_640nm_histogram_data.txt': 'Time-resolved PL decay, region C.', 'valley1_640nm_histogram_data.txt': 'Time-resolved PL decay, region D.',
    'valley2_640nm_histogram_data.txt': 'Time-resolved PL decay, region E.', 'valley3_640nm_histogram_data.txt': 'Time-resolved PL decay, region F.'}

def source_path(name):
    if name == 'instfreq.npy': return INSTFREQ
    if name == 'wrinkle705_00.h5': return RAWH5
    return DATA15 / name

def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

# ---------------------------------------------------------------- geometry
PX_OPT = 0.5                      # um per raw optical pixel (45 um / 90 px)
AFM_SHAPE = (64, 128)
PITCH = 20.0 / 128                # um per AFM pixel (same in y: 10/64)
CANVAS_SHAPE = (128, 128)
CANVAS_Y0 = -5.0                  # y of the lower canvas edge (um)
ROI_SHAPE = (22, 40)
UW_ANGLE, UW_CENTER, UW_ROWS, UW_COLS = 95, (45.0, 45.0), (30, 52), (25, 65)

def uw_crop(raw):
    """UW helper notebook: flip rows, rotate by 95 degrees about (45, 45), crop [30:52, 25:65]."""
    import cv2
    M = cv2.getRotationMatrix2D(UW_CENTER, UW_ANGLE, 1)
    rot = cv2.warpAffine(raw[::-1, :], M, (raw.shape[1], raw.shape[0]))
    return rot[UW_ROWS[0]:UW_ROWS[1], UW_COLS[0]:UW_COLS[1]], M

def uw_operator(shape=(90, 90)):
    """Exact linear operator W (880 x 8100) with ROI.ravel() == W @ raw.ravel(), built from unit impulses,
    and the continuous ROI coordinates (r, c) of every raw pixel centre."""
    import cv2
    n = shape[0] * shape[1]
    W = np.zeros((ROI_SHAPE[0] * ROI_SHAPE[1], n))
    for k in range(n):
        e = np.zeros(n); e[k] = 1.0
        W[:, k] = uw_crop(e.reshape(shape))[0].ravel()
    M = uw_crop(np.zeros(shape))[1]
    R, C = np.mgrid[:shape[0], :shape[1]]
    xs, ys = C.astype(float), (shape[0] - 1 - R).astype(float)       # coordinates in the row-flipped source
    cx = M[0, 0] * xs + M[0, 1] * ys + M[0, 2]
    cy = M[1, 0] * xs + M[1, 1] * ys + M[1, 2]
    return W, cy - UW_ROWS[0], cx - UW_COLS[0]

def opt_to_afm(r, c, p):
    """Continuous ROI indices -> AFM-frame micrometres under registration p = dict(tx, ty, phi_deg, m)."""
    u, v = (np.asarray(c, float) - 19.5) * PX_OPT, (np.asarray(r, float) - 10.5) * PX_OPT
    phi, m = np.deg2rad(p.get('phi_deg', 0.0)), p.get('m', 1.0)
    X = m * (np.cos(phi) * u - np.sin(phi) * v) + 10 + p.get('tx', 0.0)
    Y = m * (np.sin(phi) * u + np.cos(phi) * v) + 5 + p.get('ty', 0.0)
    return X, Y

def afm_to_opt(X, Y, p):
    phi, m = np.deg2rad(p.get('phi_deg', 0.0)), p.get('m', 1.0)
    a, b = (np.asarray(X, float) - 10 - p.get('tx', 0.0)) / m, (np.asarray(Y, float) - 5 - p.get('ty', 0.0)) / m
    u, v = np.cos(phi) * a + np.sin(phi) * b, -np.sin(phi) * a + np.cos(phi) * b
    return v / PX_OPT + 10.5, u / PX_OPT + 19.5

def canvas_index(X, Y):
    return (np.asarray(Y) - CANVAS_Y0) / PITCH - 0.5, np.asarray(X) / PITCH - 0.5

def flatten(h, order=1, mask=None):
    """Remove a least-squares polynomial surface (order 1 = plane)."""
    y, x = np.mgrid[:h.shape[0], :h.shape[1]]
    x, y = x / h.shape[1] - .5, y / h.shape[0] - .5
    cols = [np.ones(h.size), x.ravel(), y.ravel()]
    if order >= 2: cols += [x.ravel() ** 2, y.ravel() ** 2, (x * y).ravel()]
    A = np.column_stack(cols)
    m = np.isfinite(h).ravel() if mask is None else (mask & np.isfinite(h)).ravel()
    coef = np.linalg.lstsq(A[m], h.ravel()[m], rcond=None)[0]
    return h - (A @ coef).reshape(h.shape)

def nblur(img, sigma_px, valid=None):
    """Gaussian blur normalised by the blurred validity mask (no zero-padding bias). NaN outside valid."""
    if valid is None: valid = np.isfinite(img)
    z = np.where(valid, img, 0.0)
    if sigma_px <= 0: return np.where(valid, z, np.nan)
    num = gaussian_filter(z, sigma_px, mode='constant')
    den = gaussian_filter(valid.astype(float), sigma_px, mode='constant')
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)

class Forward:
    """Fine canvas map -> blur -> sample at the raw optical pixel centres -> exact UW rotation/crop -> 22 x 40.

    The operator is linear in the fine map, so regression coefficients fitted on projected features apply to
    the fine features directly."""
    def __init__(self, W=None, r=None, c=None):
        """Without arguments the operator is rebuilt from the UW recipe (needs OpenCV). W, r, c may be passed
        instead: W (880 x n) and the continuous crop indices (r, c) of the n raw pixels it reads."""
        if W is None:
            W, r, c = uw_operator()
            used = np.abs(W).sum(0) > 0
            W, r, c = W[:, used], r.ravel()[used], c.ravel()[used]
        self.W, self.r, self.c = np.asarray(W, float), np.asarray(r, float), np.asarray(c, float)
    def coords(self, p):
        X, Y = opt_to_afm(self.r, self.c, p)
        return canvas_index(X, Y)
    def project(self, fine, p, sigma_um, valid=None):
        """fine: (128, 128) canvas map or stack (k, 128, 128). Returns (k, 880) or (880,)."""
        fine = np.asarray(fine, float)
        single = fine.ndim == 2
        stack = fine[None] if single else fine
        iy, ix = self.coords(p)
        out = np.empty((len(stack), self.W.shape[0]))
        for k, f in enumerate(stack):
            v = np.isfinite(f) if valid is None else valid
            num = gaussian_filter(np.where(v, f, 0.0), sigma_um / PITCH, mode='nearest')
            # replicate-edge extrapolation outside the canvas; unsupported fraction is reported by support()
            out[k] = self.W @ map_coordinates(num, [iy, ix], order=1, mode='nearest')
        return out[0] if single else out
    def support(self, mask, p, sigma_um):
        """Fraction of each optical pixel's footprint that falls on mask (canvas boolean), zero outside canvas."""
        b = gaussian_filter(mask.astype(float), sigma_um / PITCH, mode='constant')
        iy, ix = self.coords(p)
        return self.W @ map_coordinates(b, [iy, ix], order=1, mode='constant', cval=0.0)

def afm_mask():
    m = np.zeros(CANVAS_SHAPE, bool); m[32:96] = True
    return m

def to_canvas(a64):
    """Embed a 64 x 128 AFM-grid map in the canvas with edge replication (flagged unsupported elsewhere)."""
    return np.pad(np.asarray(a64, float), ((32, 32), (0, 0)), mode='edge')

def dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
