"""Brightness model: registration, blur and regression fitted from training optical pixels only.

fit_predict(...) is the single entry point. It receives the optical brightness of the training pixels and
nothing else optical; every data-dependent choice (shift, rotation, magnification, blur, feature set, ridge
penalty) is made inside it from those training pixels, by inner spatial cross-validation where a choice
controls model complexity.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
import plb

CFG = dict(
    guard=2,                                            # optical pixels dropped between train and test blocks
    col_blocks=[[0, 10], [10, 20], [20, 30], [30, 40]],
    row_blocks=[[0, 6], [6, 11], [11, 16], [16, 22]],
    inner_k=4,
    reg=dict(t_range=2.5, t_step=0.25, sigma0=0.5, sigma_bounds=[0.10, 2.0], phi_bounds=[-6.0, 6.0], m_bounds=[0.90, 1.10], starts=3),
    reg_orders=['T', 'TR', 'TRM'],                      # translation; + rotation; + magnification
    alphas=[1e-3, 1e-2, 1e-1, 1, 10, 100, 1000],
    psf_sigma_um=0.25,                                  # assumed optical PSF sigma for the fine map (FWHM 0.59 um)
    lowpass_um=1.5,
    height_family={'h': ['h'], 'h+lp': ['h', 'hlp'], 'h+sq': ['h', 'h2'], 'h+slope': ['h', 'slope'],
                   'h+lp+sq+slope': ['h', 'hlp', 'h2', 'slope'], 'h+plane': ['h', 'u', 'v'], 'h+lp+plane': ['h', 'hlp', 'u', 'v']},
    channels={'amplitude': ['amp'], 'phase': ['phase'], 'potential': ['pot'], 'tfp_published': ['tfp'], 'shift_published': ['shift'],
              'trace_npy': ['npy_dip', 'npy_tmin', 'npy_tfall', 'npy_trec', 'npy_late'], 'tfp_h5': ['h5_tfp'],
              # 'all' leaves out npy_dip: it duplicates the published shift (r = 0.99) and the pair is not separable
              'all': ['amp', 'phase', 'pot', 'tfp', 'shift', 'npy_tmin', 'npy_tfall', 'npy_trec', 'npy_late', 'h5_tfp']},
    trend=dict(length_bounds_um=[1.0, 20.0]),          # optical-scale residual trend (Gaussian process)
)

# ------------------------------------------------------------------ fine features on the canvas (AFM side only)
def _std(a, valid, clip=True):
    v = a[valid]
    if clip:
        lo, hi = np.percentile(v, [0.5, 99.5]); a = np.clip(a, lo, hi); v = a[valid]
    return (a - v.mean()) / v.std()

def line_flatten(a):
    """Subtract each scan line's median (slow-axis drift and per-line offsets). Rows are scan lines."""
    return a - np.nanmedian(a, axis=1, keepdims=True)

def build_canvas(reg, trace=None, height='kpfm'):
    """Standardised fine maps on the 128 x 128 canvas. reg, trace: loaded npz files. No optical data.
    Non-height channels are line-flattened (per-line median removed) in their native scan frame, because several
    of them drift along the slow scan axis; height is left as delivered (KPFM) or plane-flattened (trEFM topo)."""
    afm = plb.afm_mask(); kv = reg['kpfm_valid']
    C, valid = {}, {}
    if height == 'kpfm':
        h = _std(reg['kpfm_height'], kv, clip=False); hv = kv
    else:
        h = _std(plb.to_canvas(reg['topo_flat_nm']), afm, clip=False); hv = afm
    hs = gaussian_filter(h, 1.0, mode='nearest')
    gy, gx = np.gradient(hs, plb.PITCH)
    C['h'] = h
    C['hlp'] = gaussian_filter(h, CFG['lowpass_um'] / plb.PITCH, mode='nearest')
    C['h2'] = hs ** 2 - (hs[hv] ** 2).mean()
    C['slope'] = _std(np.hypot(gx, gy), hv, clip=False)
    for k in ['h', 'hlp', 'h2', 'slope']: valid[k] = hv
    for k, src in [('amp', 'kpfm_amplitude'), ('phase', 'kpfm_phase'), ('pot', 'kpfm_potential')]:
        C[k] = _std(reg[src + '_lf'], kv); valid[k] = kv
    for k, src in [('tfp', 'tfp'), ('shift', 'shift')]:
        C[k] = _std(plb.to_canvas(line_flatten(np.asarray(reg[src], float))), afm); valid[k] = afm
    if trace is not None:
        for k, src in [('npy_dip', 'npy_dip_hz'), ('npy_tmin', 'npy_t_min_s'), ('npy_tfall', 'npy_t_halffall_s'), ('npy_trec', 'npy_t_halfrecover_s'),
                       ('npy_late', 'npy_late_hz'), ('h5_tfp', 'h5_stored_tfp_s')]:
            a = np.array(trace[src], float); a = np.where(np.isfinite(a), a, np.nanmedian(a))
            C[k] = _std(plb.to_canvas(line_flatten(a)), afm); valid[k] = afm
    return C, valid

# ------------------------------------------------------------------ splits
RR, CCOL = [a.ravel() for a in np.mgrid[:22, :40]]
def outer_splits():
    out = []
    for axis, blocks, coord in [('cols', CFG['col_blocks'], CCOL), ('rows', CFG['row_blocks'], RR)]:
        for f, (a, b) in enumerate(blocks):
            test = (coord >= a) & (coord < b)
            train = (coord < a - CFG['guard']) | (coord >= b + CFG['guard'])
            out.append(dict(name=f'{axis}{f}', axis=axis, fold=f, block=[a, b], test=test, train=train))
    return out

def inner_folds(train):
    """Spatial blocks inside the training region, along both axes, with the same guard."""
    folds = []
    for coord in (CCOL, RR):
        vals = np.unique(coord[train])
        for grp in np.array_split(vals, CFG['inner_k']):
            val = train & np.isin(coord, grp)
            fit = train & ((coord < grp[0] - CFG['guard']) | (coord > grp[-1] + CFG['guard']))
            if val.sum() >= 10 and fit.sum() >= 60: folds.append((fit, val))
    return folds

# ------------------------------------------------------------------ regression helpers
def ridge_fit(X, y, alpha):
    """Standardised ridge with unpenalised intercept. Returns (intercept, coef on raw X)."""
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (X - mu) / sd
    b = np.linalg.solve(Z.T @ Z + alpha * len(y) / 100.0 * np.eye(Z.shape[1]), Z.T @ (y - y.mean())) / sd
    return y.mean() - mu @ b, b

def cv_ridge(X, y, folds, train):
    """Pooled inner-CV squared errors per alpha. X, y are full-length (880); only fold masks are read."""
    sse = np.zeros((len(CFG['alphas']), len(folds))); n = np.zeros(len(folds))
    for j, (fit, val) in enumerate(folds):
        n[j] = val.sum()
        for i, a in enumerate(CFG['alphas']):
            b0, b = ridge_fit(X[fit], y[fit], a)
            sse[i, j] = ((b0 + X[val] @ b - y[val]) ** 2).sum()
    return sse, n

# ------------------------------------------------------------------ registration
def _theta(q, order):
    p = dict(tx=q[0], ty=q[1], phi_deg=0.0, m=1.0)
    if order in ('TR', 'TRM'): p['phi_deg'] = q[3]
    if order == 'TRM': p['m'] = q[4]
    return p, float(np.exp(q[2]))

def _rss(fwd, h, y, mask, p, sigma):
    x = fwd.project(h, p, sigma)[mask]
    yy = y[mask]
    xc, yc = x - x.mean(), yy - yy.mean()
    sxx = xc @ xc
    return float(yc @ yc - (xc @ yc) ** 2 / sxx) if sxx > 0 else float(yc @ yc)

def register(fwd, h, y, mask, order, grid_cache=None):
    """Estimate shift (and rotation, magnification) and total blur by least squares of brightness on projected
    height over the pixels in mask. Returns (theta dict, sigma_um, rss)."""
    R = CFG['reg']
    if grid_cache is None:
        ts = np.arange(-R['t_range'], R['t_range'] + 1e-9, R['t_step'])
        g = sorted((_rss(fwd, h, y, mask, dict(tx=tx, ty=ty), R['sigma0']), tx, ty) for tx in ts for ty in ts)
        starts = []
        for _, tx, ty in g:                                # distinct local starts, at least 1 um apart
            if all(np.hypot(tx - a, ty - b) >= 1.0 for a, b in starts): starts.append((tx, ty))
            if len(starts) == R['starts']: break
        grid_cache = starts
    n = {'T': 3, 'TR': 4, 'TRM': 5}[order]
    bounds = [(-R['t_range'] - .5, R['t_range'] + .5)] * 2 + [tuple(np.log(R['sigma_bounds'])), tuple(R['phi_bounds']), tuple(R['m_bounds'])]
    best = None
    for tx, ty in grid_cache:
        q0 = np.array([tx, ty, np.log(R['sigma0']), 0.0, 1.0])[:n]
        f = lambda q: _rss(fwd, h, y, mask, *_theta(q, order))
        res = minimize(f, q0, method='Powell', bounds=bounds[:n], options=dict(xtol=1e-3, ftol=1e-7, maxfev=3000))
        if best is None or res.fun < best.fun: best = res
    p, s = _theta(best.x, order)
    return p, s, float(best.fun), grid_cache

def choose_order(fwd, h, y, train, folds):
    """Inner-CV choice of registration order (one-standard-error rule towards the simpler model)."""
    mse = np.zeros((len(CFG['reg_orders']), len(folds)))
    for j, (fit, val) in enumerate(folds):
        cache = None
        for i, order in enumerate(CFG['reg_orders']):
            p, s, _, cache = register(fwd, h, y, fit, order, cache)
            x = fwd.project(h, p, s)
            b0, b = ridge_fit(x[fit, None], y[fit], 0.0)
            mse[i, j] = ((b0 + x[val] * b[0] - y[val]) ** 2).mean()
    m = mse.mean(1); k = int(m.argmin())
    se = mse[k].std(ddof=1) / np.sqrt(mse.shape[1])
    pick = int(np.argmax(m <= m[k] + se))
    return CFG['reg_orders'][pick], {o: float(np.sqrt(v)) for o, v in zip(CFG['reg_orders'], m)}

OPT_POS = np.column_stack([RR, CCOL]).astype(float) * plb.PX_OPT      # optical pixel centres (um), rows then columns

def trend_gp(resid, mask):
    """Gaussian process (RBF + white noise) fitted to residuals at the pixels in mask. The length scale is bounded
    below by 1 um so the trend cannot follow pixel-scale noise."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    r = resid[mask]
    k = ConstantKernel(max(r.var() / 2, 20.0), (1e1, 1e6)) * RBF(3.0, tuple(CFG['trend']['length_bounds_um'])) + WhiteKernel(max(r.var() / 2, 20.0), (1e1, 1e5))
    return GaussianProcessRegressor(k, n_restarts_optimizer=1, random_state=0).fit(OPT_POS[mask], r)

# ------------------------------------------------------------------ main entry
def design(fwd, C, names, p, sigma):
    cols = []
    for nme in names:
        if nme == 'u': cols.append((CCOL - 19.5) * plb.PX_OPT)
        elif nme == 'v': cols.append((RR - 10.5) * plb.PX_OPT)
        else: cols.append(fwd.project(C[nme], p, sigma))
    return np.column_stack(cols)

def _select(cands, X, y, folds, train):
    """cands: {name: column list}. Returns per-candidate inner-CV rmse, best alpha, and the 1-SE pick
    (fewest columns among candidates within one standard error of the best)."""
    info = {}
    for nme, cols in cands.items():
        sse, n = cv_ridge(X[:, cols], y, folds, train)
        i = int(sse.sum(1).argmin())
        info[nme] = dict(alpha=CFG['alphas'][i], mse_folds=sse[i] / n, rmse=float(np.sqrt(sse[i].sum() / n.sum())), k=len(cols))
    best = min(info, key=lambda k: info[k]['rmse'])
    fb = info[best]['mse_folds']
    ok = []
    for nme, d in info.items():
        diff = d['mse_folds'] - fb
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if nme != best else 0.0
        if diff.mean() <= se: ok.append(nme)
    pick = min(ok, key=lambda k: (info[k]['k'], info[k]['rmse']))
    return info, best, pick

def fit_predict(fwd, C, y_train, train, arms=('height', 'height_auto', 'auto'), order=None, theta=None, sigma=None, want_fine=False):
    """y_train: brightness of the pixels where train is True (row-major). Returns predictions for all 880 pixels.

    Arms: 'height' (registered, linear in height), 'height_auto' (height-only family chosen by inner CV),
    '+<channel>' (height_auto plus one channel group), 'auto' (inner-CV choice among height_auto and the channel
    groups, one-standard-error rule towards fewer terms; this is the frozen selected procedure),
    'height_auto+trend' (adds an optical-scale Gaussian-process residual trend)."""
    train = np.asarray(train, bool)
    y = np.full(880, np.nan); y[train] = np.asarray(y_train, float)
    folds = inner_folds(train)
    out = dict(pred={}, meta={})
    if theta is None:
        if order is None: order, order_cv = choose_order(fwd, C['h'], y, train, folds)
        else: order_cv = None
        theta, sigma, rss, _ = register(fwd, C['h'], y, train, order)
        out['meta'].update(order=order, order_cv_rmse=order_cv, train_rss=rss)
    out['meta'].update(theta=theta, sigma_um=sigma, n_train=int(train.sum()))
    fam, chans = CFG['height_family'], CFG['channels']
    names = ['h', 'hlp', 'h2', 'slope', 'u', 'v'] + [k for k in chans['all'] if k in C]
    X = design(fwd, C, names, theta, sigma)
    ix = {k: i for i, k in enumerate(names)}
    def final(cols, alpha):
        b0, b = ridge_fit(X[train][:, cols], y[train], alpha)
        return b0 + X[:, cols] @ b, b0, b
    # height-only, linear (the reference predictor)
    out['pred']['height'], b0, b = final([ix['h']], 0.0)
    out['meta']['height_coef'] = dict(b0=float(b0), h=float(b[0]))
    fine_models = {'height': (b0, {'h': float(b[0])})}
    if any(a in arms for a in ('height_auto', 'auto', 'channels')):
        cands = {k: [ix[c] for c in v] for k, v in fam.items()}
        info, best, pick = _select(cands, X, y, folds, train)
        out['pred']['height_auto'], b0, b = final(cands[pick], info[pick]['alpha'])
        out['meta']['height_auto'] = dict(pick=pick, best=best, cv_rmse={k: v['rmse'] for k, v in info.items()}, alpha=info[pick]['alpha'])
        fine_models['height_auto'] = (b0, dict(zip(fam[pick], map(float, b))))
        hcols, hnames = cands[pick], fam[pick]
        if 'auto' in arms or 'channels' in arms:
            ccands = {'height_auto': hcols}
            for cn, cl in chans.items():
                cl = [c for c in cl if c in ix]
                if cl: ccands['+' + cn] = hcols + [ix[c] for c in cl]
            cinfo, cbest, cpick = _select(ccands, X, y, folds, train)
            for cn in ccands:
                if cn == 'height_auto': continue
                out['pred'][cn], b0c, bc = final(ccands[cn], cinfo[cn]['alpha'])
                fine_models[cn] = (b0c, dict(zip([names[i] for i in ccands[cn]], map(float, bc))))
            out['pred']['auto'] = out['pred'][cpick] if cpick != 'height_auto' else out['pred']['height_auto']
            fine_models['auto'] = fine_models[cpick]
            out['meta']['auto'] = dict(pick=cpick, best=cbest, cv_rmse={k: v['rmse'] for k, v in cinfo.items()}, alpha={k: v['alpha'] for k, v in cinfo.items()})
            out['meta']['inner_cv_rmse_auto'] = cinfo[cpick]['rmse']
        out['meta']['inner_cv_rmse_height_auto'] = info[pick]['rmse']
        if 'trend' in arms:
            # optical-scale residual trend: a Gaussian process on the training residuals of the height model
            # (comparison arm; it adds no sub-optical detail and is not part of the delivered map)
            ph = out['pred']['height_auto']
            gp = trend_gp(y - ph, train)
            g, gsd = gp.predict(OPT_POS, return_std=True)
            out['pred']['height_auto+trend'] = ph + g
            out['trend'] = dict(mean=g, sd=gsd, gp=gp)
            out['meta']['trend'] = dict(kernel=str(gp.kernel_))
    out['meta']['fine_models'] = {k: dict(b0=float(v[0]), coef=v[1]) for k, v in fine_models.items()}
    if want_fine:
        out['fine'] = {k: fine_map(C, v[0], v[1], sigma) for k, v in fine_models.items()}
        if 'trend' in out:
            ci, cj = np.mgrid[:plb.CANVAS_SHAPE[0], :plb.CANVAS_SHAPE[1]]
            r, c = plb.afm_to_opt((cj + .5) * plb.PITCH, plb.CANVAS_Y0 + (ci + .5) * plb.PITCH, theta)
            out['fine']['trend'] = out['trend']['gp'].predict(np.column_stack([r.ravel(), c.ravel()]) * plb.PX_OPT).reshape(plb.CANVAS_SHAPE)
    return out

def fine_map(C, b0, coef, sigma_total, psf=None):
    """Fine-grid prediction on the canvas. The part of the fitted blur attributed to the optical PSF is removed;
    the remainder (sigma_total^2 - psf^2) stays in the map as non-optical broadening. psf=None -> CFG value.
    Plane terms (u, v) are optical-frame trends and are returned separately by the caller if needed."""
    psf = CFG['psf_sigma_um'] if psf is None else psf
    rem = np.sqrt(max(sigma_total ** 2 - min(psf, sigma_total) ** 2, 0.0))
    f = np.full(plb.CANVAS_SHAPE, float(b0))
    for k, b in coef.items():
        if k in ('u', 'v'): continue
        f += b * (gaussian_filter(C[k], rem / plb.PITCH, mode='nearest') if rem > 0 else C[k])
    return f

def plane_on_canvas(coef, theta):
    """Optical-frame plane terms evaluated on the canvas (for models that selected them)."""
    ci, cj = np.mgrid[:plb.CANVAS_SHAPE[0], :plb.CANVAS_SHAPE[1]]
    X, Y = (cj + .5) * plb.PITCH, plb.CANVAS_Y0 + (ci + .5) * plb.PITCH
    r, c = plb.afm_to_opt(X, Y, theta)
    return coef.get('u', 0.0) * (c - 19.5) * plb.PX_OPT + coef.get('v', 0.0) * (r - 10.5) * plb.PX_OPT

# ------------------------------------------------------------------ fixed references
def baseline_fixed(topo_flat_nm, y_train, train):
    """Fixed height baseline with no data-dependent geometry: the 22 x 40 crop is stretched over the 64 x 128
    AFM grid (the nominal correspondence), height is plane-flattened and blurred by 2 AFM pixels, and brightness
    is an ordinary least-squares line in that height."""
    from scipy.ndimage import map_coordinates
    hb = gaussian_filter(topo_flat_nm, 2.0)
    x = map_coordinates(hb, [(RR + .5) * 64 / 22 - .5, (CCOL + .5) * 128 / 40 - .5], order=1)
    b0, b = ridge_fit(x[train, None], np.asarray(y_train, float), 0.0)
    return b0 + x * b[0]

def optical_only(y_train, train):
    """Optical-only references: training mean, and Gaussian-process interpolation of training brightness
    (RBF + white noise, hyperparameters by marginal likelihood on the training pixels)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    y = np.asarray(y_train, float)
    P = np.column_stack([RR, CCOL]).astype(float) * plb.PX_OPT
    k = ConstantKernel(y.var(), (1e2, 1e6)) * RBF(2.0, (0.3, 30.0)) + WhiteKernel(y.var() / 4, (1e1, 1e5))
    gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(P[train], y - y.mean())
    return dict(optical_mean=np.full(880, y.mean()), optical_gp=gp.predict(P) + y.mean()), str(gp.kernel_)
