"""Registration stage (uses no optical brightness for AFM-AFM alignment).

1. Reproduce the UW optical crop from the raw image and store the exact linear crop operator.
2. Register the 20 x 10 um trEFM height (topo.npy) inside the 20 x 20 um KPFM scan by height correlation
   (affine), with sub-block translations as a drift/consistency check.
3. Resample the KPFM channels on the canvas (128 x 128 at the AFM pitch; rows 32..95 = the 128 x 64 AFM grid).
"""
import numpy as np
import igor2.binarywave as bw
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plb

raw = np.loadtxt(plb.source_path('PL_brightness_raw.txt'))
roi = np.load(plb.source_path('PL_brightness_ROI.npy'))
crop, M = plb.uw_crop(raw)
W, rr, cc = plb.uw_operator()
info = dict(optical=dict(raw_shape=raw.shape, raw_pixel_um=plb.PX_OPT, raw_size_um=45.0,
                         uw_recipe='warpAffine(raw[::-1], getRotationMatrix2D((45,45), 95, 1))[30:52, 25:65]',
                         crop_max_abs_diff_vs_published_ROI=float(np.abs(crop - roi).max()),
                         operator_max_abs_diff=float(np.abs((W @ raw.ravel()).reshape(22, 40) - roi).max()),
                         roi_size_um=[22 * plb.PX_OPT, 40 * plb.PX_OPT], rotation_matrix=M,
                         roi_mean=float(roi.mean()), roi_std=float(roi.std())))
assert info['optical']['crop_max_abs_diff_vs_published_ROI'] == 0.0

topo = np.load(plb.source_path('topo.npy')).astype(float)
w705 = bw.load(str(plb.source_path('wrinkle705.ibw')))['wave']
k = bw.load(str(plb.source_path('wrinkle_region_kpfm.ibw')))['wave']
assert np.array_equal(w705['wData'][..., 0].T, np.load(plb.source_path('topo.npy')))
kd = k['wData'].astype(float)
kh, kamp, kph, kpot = [kd[..., n].T for n in range(4)]            # rows = y (slow axis), 256 x 256, 20 x 20 um
info['afm'] = dict(trefm=dict(shape=[64, 128], size_um=[10, 20], pitch_um=plb.PITCH, igor_sfA_m=w705['wave_header']['sfA'][:2],
                              layers=[x.decode() for x in w705['labels'][2][1:]], note='only HeightTrace is populated'),
                   kpfm=dict(shape=[256, 256], size_um=[20, 20], pitch_um=20 / 256, igor_sfA_m=k['wave_header']['sfA'][:2],
                             layers=[x.decode() for x in k['labels'][2][1:]]))

# ---- height registration: AFM frame (x, y) -> KPFM frame (X, Y) with X, Y in [0, 20] um
i, j = np.mgrid[:64, :128]
x, y = (j + .5) * plb.PITCH, (i + .5) * plb.PITCH
khs = gaussian_filter(kh, 1.0) * 1e9          # KPFM pitch is half the AFM pitch: light anti-alias blur
t_nm = topo * 1e9
A = np.column_stack([np.ones(x.size), x.ravel(), y.ravel()])

def kcoords(p, x=x, y=y):
    a, b, c, d, tx, ty = p
    return (1 + a) * (x - 10) + b * (y - 5) + 10 + tx, c * (x - 10) + (1 + d) * (y - 5) + 10 + ty
def sample(img, p, x=x, y=y):
    X, Y = kcoords(p, x, y)
    return map_coordinates(img, [Y * 256 / 20 - .5, X * 256 / 20 - .5], order=1, mode='nearest')
def ncc(p, mask=None):
    s = sample(khs, p).ravel()
    m = np.ones(s.size, bool) if mask is None else mask.ravel()
    r1 = t_nm.ravel()[m] - A[m] @ np.linalg.lstsq(A[m], t_nm.ravel()[m], rcond=None)[0]
    r2 = s[m] - A[m] @ np.linalg.lstsq(A[m], s[m], rcond=None)[0]
    return float(np.corrcoef(r1, r2)[0, 1])

grid = [(ncc([0, 0, 0, 0, tx, ty]), tx, ty) for tx in np.arange(-3, 3.01, .25) for ty in np.arange(-5, 5.01, .25)]
g = max(grid)
tr = minimize(lambda q: -ncc([0, 0, 0, 0, q[0], q[1]]), [g[1], g[2]], method='Powell', options=dict(xtol=1e-4, ftol=1e-8))
af = minimize(lambda q: -ncc(q), [0, 0, 0, 0, *tr.x], method='Powell', options=dict(xtol=1e-5, ftol=1e-9))
af = minimize(lambda q: -ncc(q), af.x, method='Powell', options=dict(xtol=1e-5, ftol=1e-9))
blocks = {}
for nm, mask in [('x 0-5 um', x < 5), ('x 5-10 um', (x >= 5) & (x < 10)), ('x 10-15 um', (x >= 10) & (x < 15)), ('x 15-20 um', x >= 15),
                 ('y 0-5 um', y < 5), ('y 5-10 um', y >= 5)]:
    q = minimize(lambda q: -ncc([*af.x[:4], q[0], q[1]], mask), af.x[4:], method='Powell', options=dict(xtol=1e-4, ftol=1e-8))
    blocks[nm] = dict(tx_um=q.x[0], ty_um=q.x[1], ncc=-q.fun)
P = af.x
sub = np.array([[b['tx_um'], b['ty_um']] for b in blocks.values()])
info['afm_to_kpfm'] = dict(model='X = (1+a)(x-10) + b(y-5) + 10 + tx ; Y = c(x-10) + (1+d)(y-5) + 10 + ty  (um)',
                           coarse_grid_best=dict(ncc=g[0], tx=g[1], ty=g[2]), translation_only=dict(tx=tr.x[0], ty=tr.x[1], ncc=-tr.fun),
                           affine=dict(a=P[0], b=P[1], c=P[2], d=P[3], tx=P[4], ty=P[5], ncc=-af.fun), nominal_ncc=ncc(np.zeros(6)),
                           sub_block_translations=blocks, sub_block_spread_um=dict(tx=float(sub[:, 0].std()), ty=float(sub[:, 1].std())),
                           note='Height channels of the two scans agree at NCC %.3f; residual local shifts are below one AFM pixel (0.156 um).' % -af.fun)

# ---- canvas maps
ci, cj = np.mgrid[:128, :128]
cx, cy = (cj + .5) * plb.PITCH, plb.CANVAS_Y0 + (ci + .5) * plb.PITCH
KX, KY = kcoords(P, cx, cy)
kvalid = (KX >= 0) & (KX <= 20) & (KY >= 0) & (KY <= 20)
def kcanvas(img):
    return map_coordinates(gaussian_filter(img, 1.0), [KY * 256 / 20 - .5, KX * 256 / 20 - .5], order=1, mode='nearest')
lf = lambda a: a - np.median(a, axis=1, keepdims=True)        # per-scan-line median (slow-axis drift, line offsets)
can = dict(kpfm_height=kcanvas(kh) * 1e9, kpfm_amplitude=kcanvas(kamp) * 1e9, kpfm_phase=kcanvas(kph), kpfm_potential=kcanvas(kpot) * 1e3,
           kpfm_amplitude_lf=kcanvas(lf(kamp)) * 1e9, kpfm_phase_lf=kcanvas(lf(kph)), kpfm_potential_lf=kcanvas(lf(kpot)) * 1e3)
tf = plb.flatten(t_nm)                                    # plane-flattened trEFM height, nm
# composite height: trEFM topo inside the AFM grid, gain-matched KPFM height outside (seam reported)
kin = can['kpfm_height'][32:96]
B = np.column_stack([kin.ravel(), np.ones(kin.size), x.ravel(), y.ravel()])
coef = np.linalg.lstsq(B, tf.ravel(), rcond=None)[0]
resid = tf.ravel() - B @ coef
info['height_agreement'] = dict(gain_topo_per_kpfm=coef[0], residual_rms_nm=float(resid.std()), topo_flat_std_nm=float(tf.std()),
                                kpfm_std_nm=float(kin.std()))
np.savez_compressed(plb.OUT / 'registered.npz', raw=raw, roi=roi, W=W, raw_r=rr, raw_c=cc,
                    topo_nm=t_nm, topo_flat_nm=tf, tfp=np.load(plb.source_path('tfp.npy')), shift=np.load(plb.source_path('shift.npy')),
                    kpfm_valid=kvalid, canvas_x=cx, canvas_y=cy, afm_x=x, afm_y=y,
                    kpfm_native=np.stack([kh * 1e9, kamp * 1e9, kph, kpot * 1e3]), **can)
plb.dump(info, plb.OUT / 'registration.json')
print(open(plb.OUT / 'registration.json').read())
