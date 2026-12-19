"""Stages 4-7: frame acceptance, a/c ambiguity resolution, global axis label,
scaling/merging and export.  Input is the stage-3 pickle.

Usage: python -m asprec.pipeline INTEG.pkl OUTDIR [nproc]

Every numerical choice below is listed with its reason in README.md
(section "Choices and their reasons").  Nothing here reads the reference CIF,
atomic positions or a space group."""
import sys, os, json, pickle, hashlib
import numpy as np
from scipy.stats import poisson, norm
from scipy.optimize import least_squares
from multiprocessing import Pool
from . import geometry as G, index as IX, integrate as IN, ambiguity as AM, merging as MG

P_FRAME = 1e-3          # family-wise chance probability for the in-band match count
G_MIN, G_MAX = 0.15, 1.10   # A^-1: below is the direct-beam halo, above I/sigma vanishes
S_BAND, S_ROD = 1.5, 0.003  # accepted excitation error: |s| <= S_BAND*phi*g + S_ROD (measured rocking profile)
P_REF = 0.01            # one-sided significance of frame-vs-reference rank correlation
CERR, REJECT = 0.3, 8.0     # merge error model and high-outlier rejection (half-set hill climb)
OP_SWAP = G.OPS[2]


def frame_table(integ):
    rows = []
    for o in integ:
        r = dict(frame=o['frame'], n_spots=int(o.get('n_spots', 0)), status='', reason='')
        if not o['ok']:
            r.update(status='not_indexed', reason=o.get('reason', ''))
        else:
            p = float(poisson.sf(o['n_inband'] - 3, o['chance_mu']) * max(o['n_cand'], 1))
            r.update(n_inband=int(o['n_inband']), n_posmatch=int(o['n_pos']), rms_px=float(o['rms_px']),
                     chance_mu=float(o['chance_mu']), p_chance=min(p, 1.0), scale=float(o['scale']),
                     strain_e1=float(o['strain'][0]), strain_e2=float(o['strain'][1]),
                     center_dx=float(o['center'][0]), center_dy=float(o['center'][1]))
            if p < P_FRAME:
                r['status'] = 'indexed'
            else:
                r.update(status='not_indexed', reason='in_band_matches_not_above_chance')
        rows.append(r)
    return rows


def observations(integ, rows):
    sel = [i for i, r in enumerate(rows) if r['status'] == 'indexed']
    parts = []
    for n, i in enumerate(sel):
        R = integ[i]['refl']
        parts.append(np.c_[R, np.full(len(R), n)])
    R = np.vstack(parts)
    obs = dict(fidx=R[:, -1].astype(int), H=R[:, :3].astype(int), I=R[:, 3], sig=R[:, 4], x=R[:, 5], y=R[:, 6],
               s=R[:, 9], g=R[:, 10], seam=R[:, 14].astype(bool))
    band = IX.PHI * obs['g']
    obs['sel'] = (obs['g'] > G_MIN) & (obs['g'] < G_MAX) & (~obs['seam']) & (np.abs(obs['s']) <= S_BAND * band + S_ROD)
    return sel, obs


def spectral_signs(obs, nframes, nperm=6, seed=0, nb=12):
    """Stage 5a.  Scale-free statistic y = clip(I/sigma, 0, 30), centred per frame and
    resolution bin; leading eigenvector of the swap-character coupling matrix."""
    m = obs['sel']
    f = obs['fidx'][m]; H = obs['H'][m]; g = obs['g'][m]
    y = np.clip(obs['I'][m] / obs['sig'][m], 0, 30.0)
    edges = np.quantile(g, np.linspace(0, 1, nb + 1)); edges[-1] += 1e-9
    b = np.clip(np.digitize(g, edges) - 1, 0, nb - 1)
    grp = f * nb + b
    cnt = np.bincount(grp, minlength=nframes * nb); sm = np.bincount(grp, y, minlength=nframes * nb)
    y = y - (sm / np.maximum(cnt, 1))[grp]
    C = AM.covariances(f, H, y, nframes)
    out = {}
    rng = np.random.default_rng(seed)
    order = np.lexsort((b, f)); g2 = grp[order]
    starts = np.flatnonzero(np.r_[True, g2[1:] != g2[:-1], True])
    perms = []
    for p in range(nperm):
        yp = y.copy()
        for a, e in zip(starts[:-1], starts[1:]):
            idx = order[a:e]; yp[idx] = y[idx][rng.permutation(e - a)]
        perms.append(AM.covariances(f, H, yp, nframes))
    for name, ch in AM.CHARS.items():
        J, w, v = AM.spectral(C, ch)
        s = AM.polish(J, v)
        if s.sum() < 0:
            s = -s                       # deterministic sign convention (majority +)
        nt = []; nf = []
        for Cp in perms:
            Jp = sum(c * x for c, x in zip(Cp, ch))
            nt.append(float(np.linalg.eigvalsh(Jp)[-1])); nf.append(Jp @ s)
        z = s * (J @ s) / (np.std(nf, axis=0) + 1e-12)
        out[name] = dict(s=s, z=z, eig_top=float(w[-1]), eig_second=float(w[-2]), null_top_mean=float(np.mean(nt)),
                         null_top_max=float(np.max(nt)))
    return out


def reference_signs(obs, sign, nframes, rounds=30):
    """Stage 5b.  Leave-one-out rank correlation of each frame with the merged
    reference under both assignments; frames preferring the exchange are flipped,
    the most decisive half per round, until stable."""
    m = obs['sel']
    f = obs['fidx'][m]; H0 = obs['H'][m]; I = obs['I'][m]; sg = obs['sig'][m]; g = obs['g'][m]
    sign = sign.copy()
    hist = []
    for it in range(rounds):
        H = H0.copy(); sw = sign[f] < 0; H[sw] = H[sw] @ OP_SWAP
        hkl, inv = MG.unique_index(np.vstack([H, H @ OP_SWAP]), '2/m'); n = len(H)
        inv0, inv1 = inv[:n], inv[n:]
        gu = np.zeros(len(hkl)); gu[inv0] = g; gu[inv1] = g
        k = MG.frame_scales(f, I, sg, inv0, nframes, 'sumdet')
        rk, rs = MG.frame_reference_cc(f, inv0, inv1, I, sg, I / k[f], gu, nframes)
        d = rk - rs
        flip = np.isfinite(d) & (d < 0)
        hist.append(int(flip.sum()))
        if not flip.any():
            break
        sign[flip & (d <= np.median(d[flip]))] *= -1
    nobs = np.bincount(f, minlength=nframes)
    return sign, rk, rs, nobs, hist


def _ratio_cost(args):
    U, xy, H, ratios, eg = args
    out = []
    for r in ratios:
        m = np.sqrt(G.CELL[0] * G.CELL[2])
        Bm = G.recip_matrix((m * np.sqrt(r), G.CELL[1], m / np.sqrt(r), 90.0, G.CELL[4], 90.0))
        g = H @ Bm @ U.T

        def res(p):
            cz, sz = np.cos(p[0]), np.sin(p[0])
            q = g[:, :2] @ np.array([[cz, sz], [-sz, cz]])
            return ((q / (G.CAL * np.exp(p[3]))) @ IN.strain_matrix(*eg) + p[1:3] - xy).ravel()

        rr = least_squares(res, np.zeros(4), loss='soft_l1', x_scale=[1e-2, 1, 1, 1e-2])
        out.append(2 * rr.cost)
    return out


def global_label(integ, sel, sign, used, nproc=8, nboot=2000, seed=0):
    """Stage 6.  With relative assignments fixed by intensities, which of the two
    near-equal axes is the longer one?  Profile of the summed robust position
    misfit over the ratio a/c (geometric mean and beta fixed), per-frame rotation,
    centre and scale free, detector strain fixed at its median.  Bootstrap over frames."""
    ratios = np.array([0.990, 0.993, 0.995, 0.997, 0.9985, 1.0, 1.0015, 1.003, 1.005, 1.007, 1.010])
    Rc, _ = IX.swap_rotation(OP_SWAP)
    M = np.linalg.inv(OP_SWAP @ IX.B) @ IX.B
    u, s_, vt = np.linalg.svd(M); Mrot = u @ vt
    fr = [(n, integ[i]) for n, i in enumerate(sel) if used[n] and integ[i]['n_pos'] >= 14]
    eg = tuple(np.median([o['strain'] for _, o in fr], axis=0))
    jobs = []
    for n, o in fr:
        m = o['posmatch']; H = o['H'][m]; U = o['U']
        if sign[n] < 0:
            H = H @ OP_SWAP; U = U @ Mrot.T
        jobs.append((U, o['xy'][m], H, ratios, eg))
    with Pool(nproc) as p:
        Cst = np.array(p.map(_ratio_cost, jobs, chunksize=4))

    def rmin(t):
        k = int(np.clip(np.argmin(t), 1, len(t) - 2))
        pc = np.polyfit(ratios[k - 1:k + 2], t[k - 1:k + 2], 2)
        return float(-pc[1] / (2 * pc[0]))

    r0 = rmin(Cst.sum(0))
    rng = np.random.default_rng(seed)
    bs = np.array([rmin(Cst[rng.integers(0, len(Cst), len(Cst))].sum(0)) for _ in range(nboot)])
    nominal = G.CELL[0] / G.CELL[2]
    return dict(frames=len(jobs), ratio_a_over_c=r0, bootstrap_sd=float(bs.std()),
                bootstrap_ci95=[float(x) for x in np.percentile(bs, [2.5, 97.5])],
                fraction_boot_below_1=float((bs < 1).mean()), nominal_ratio=float(nominal),
                z_vs_unity=float((r0 - 1) / bs.std()), detector_strain=[float(x) for x in eg],
                cost_profile=dict(ratios=ratios.tolist(), cost=(Cst.sum(0) - Cst.sum(0).min()).tolist()),
                decision='keep' if r0 >= 1 else 'swap',
                significant=bool(abs(r0 - 1) / bs.std() >= 3.0))


def run(integ_path, out, nproc=8):
    os.makedirs(out, exist_ok=True)
    integ = pickle.load(open(integ_path, 'rb'))
    rows = frame_table(integ)
    sel, obs = observations(integ, rows)
    N = len(sel)
    rep = dict(frames_total=len(rows), frames_indexed=N)
    # stage 5a
    spec = spectral_signs(obs, N)
    sign0 = spec['A_swap']['s']
    rep['spectral'] = {k: {kk: vv for kk, vv in v.items() if kk not in ('s', 'z')} for k, v in spec.items()}
    # stage 5b
    sign, rk, rs, nobs, hist = reference_signs(obs, sign0, N)
    rep['reference_rounds_flips'] = hist
    zk = rk * np.sqrt(np.maximum(nobs - 1, 1))
    used = np.isfinite(rk) & (zk > norm.isf(P_REF)) & (rk > rs)
    rep['frames_used_in_merge'] = int(used.sum())
    # stage 6
    gl = global_label(integ, sel, sign, used, nproc=nproc)
    rep['global_label'] = gl
    final = sign if gl['decision'] == 'keep' else -sign
    # apply labels
    H = obs['H'].copy(); sw = final[obs['fidx']] < 0; H[sw] = H[sw] @ OP_SWAP
    m = obs['sel'] & used[obs['fidx']]
    hkl, mI, sem, n, k, keep = MG.process(obs['fidx'][m], H[m], obs['I'][m], obs['sig'][m], g=obs['g'][m], nframes=N,
                                          laue='2/m', scale='sumdet', weight='model', cerr=CERR, reject=REJECT)
    ok = n > 0
    hkl, mI, sem, n = hkl[ok], mI[ok], sem[ok], n[ok]
    hc = MG.half_cc(obs['fidx'][m], H[m], obs['I'][m], obs['sig'][m], obs['g'][m], N, scale='sumdet', weight='model',
                    cerr=CERR, reject=REJECT)
    rep['half_set'] = dict(cc=hc['cc'], shell_mean=hc['shell_mean'], shell_sd=hc['shell_sd'],
                           shells=[float(x) for x in hc['shells']], d_edges=[float(1 / x) for x in hc['edges']])
    rep['merged_unique'] = int(len(hkl)); rep['observations_merged'] = int(m.sum())
    # ---- exports
    def w_merged(path, HH):
        o = np.lexsort((HH[:, 2], HH[:, 1], HH[:, 0]))
        with open(path, 'w') as fh:
            fh.write('h,k,l,I,sigma,n\n')
            for i in o:
                fh.write('%d,%d,%d,%.3f,%.3f,%d\n' % (HH[i, 0], HH[i, 1], HH[i, 2], mI[i], sem[i], n[i]))
    w_merged(os.path.join(out, 'reflections_hkl.csv'), hkl)
    alt = AM.laue_canon(hkl @ OP_SWAP, '2/m')
    w_merged(os.path.join(out, 'reflections_hkl_alternate_ac_exchanged.csv'), alt)
    # per-frame record
    kept_full = np.zeros(len(obs['I']), bool); kept_full[np.flatnonzero(m)[keep]] = True
    with open(os.path.join(out, 'frame_reflections.csv'), 'w') as fh:
        fh.write('frame,h,k,l,I,sigma,x_px,y_px,excitation_error_invA,g_invA,in_selection,merged\n')
        for j in range(len(obs['I'])):
            fidx = obs['fidx'][j]
            fh.write('%s,%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%.5f,%.4f,%d,%d\n' % (
                rows[sel[fidx]]['frame'], H[j, 0], H[j, 1], H[j, 2], obs['I'][j], obs['sig'][j], obs['x'][j], obs['y'][j],
                obs['s'][j], obs['g'][j], int(obs['sel'][j]), int(kept_full[j])))
    for nn, i in enumerate(sel):
        r = rows[i]
        r.update(swap_sign_spectral=int(sign0[nn]), spectral_z=float(spec['A_swap']['z'][nn]),
                 r_reference_keep=float(rk[nn]) if np.isfinite(rk[nn]) else '', r_reference_swap=float(rs[nn]) if np.isfinite(rs[nn]) else '',
                 n_obs_selection=int(nobs[nn]), ac_exchanged=int(final[nn] < 0), frame_scale=float(k[nn]))
        if used[nn]:
            r['status'] = 'merged'
        else:
            r['status'] = 'indexed_not_merged'
            r['reason'] = ('too_few_reflections_for_reference_test' if not np.isfinite(rk[nn]) else
                           'no_significant_correlation_with_merged_reference' if not zk[nn] > norm.isf(P_REF) else
                           'assignment_undecided_swap_correlates_better')
    cols = ['frame', 'status', 'reason', 'n_spots', 'n_inband', 'n_posmatch', 'rms_px', 'chance_mu', 'p_chance', 'scale',
            'strain_e1', 'strain_e2', 'center_dx', 'center_dy', 'swap_sign_spectral', 'spectral_z', 'r_reference_keep',
            'r_reference_swap', 'n_obs_selection', 'ac_exchanged', 'frame_scale']
    with open(os.path.join(out, 'frames.csv'), 'w') as fh:
        fh.write(','.join(cols) + '\n')
        for r in rows:
            fh.write(','.join(str(r.get(c, '')) for c in cols) + '\n')
    from collections import Counter
    rep['frame_status'] = dict(Counter(r['status'] for r in rows))
    rep['frame_reasons'] = dict(Counter(r['reason'] for r in rows if r['reason']))
    rep['sha256'] = {f: hashlib.sha256(open(os.path.join(out, f), 'rb').read()).hexdigest()
                     for f in ('reflections_hkl.csv', 'reflections_hkl_alternate_ac_exchanged.csv', 'frame_reflections.csv', 'frames.csv')}
    json.dump(rep, open(os.path.join(out, 'pipeline_report.json'), 'w'), indent=1)
    return rep


if __name__ == '__main__':
    r = run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    print(json.dumps({k: v for k, v in r.items() if k not in ('sha256',)}, indent=1)[:6000])
