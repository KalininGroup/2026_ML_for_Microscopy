"""Shared helpers for blind structure solution from an h,k,l,I table.

Downstream assumptions (structure solution only, never indexing):
  - composition C9 H8 O4, Z from cell volume (about 18 A^3 per non-H atom);
  - electron scattering factors (cctbx 'electron' table), kinematic approximation;
  - space group taken from the merged data (systematic-absence statistics)."""
import numpy as np
from cctbx import crystal, miller, xray, sgtbx, uctbx
from cctbx.array_family import flex


def read_table(path):
    d = np.genfromtxt(path, delimiter=',', names=True)
    H = np.c_[d['h'], d['k'], d['l']].astype(int)
    I = d['I'].astype(float)
    s = d['sigma'].astype(float) if 'sigma' in d.dtype.names else np.ones(len(I))
    return H, I, s


def swap_ac(H):
    """Global relabelling a<->c (proper rotation about a+c): (h,k,l) -> (l,-k,h)."""
    return np.c_[H[:, 2], -H[:, 1], H[:, 0]]


def intensity_array(H, I, sig, cell, sg='P 1'):
    cs = crystal.symmetry(unit_cell=uctbx.unit_cell(cell), space_group_symbol=sg)
    ms = miller.set(cs, flex.miller_index([tuple(int(x) for x in h) for h in H]), anomalous_flag=False)
    a = miller.array(ms, data=flex.double(I.tolist()), sigmas=flex.double(np.maximum(sig, 1e-6).tolist()))
    a.set_observation_type_xray_intensity()
    return a


def merged(a):
    return a.merge_equivalents().array().map_to_asu()


def amplitudes(a):
    """sqrt of non-negative intensities (negative merged values set to zero)."""
    I = a.data().as_numpy_array(); s = a.sigmas().as_numpy_array()
    F = np.sqrt(np.clip(I, 0, None))
    sF = np.where(F > 0, s / (2 * np.maximum(F, 1e-6)), np.sqrt(s))
    f = miller.array(a, data=flex.double(F.tolist()), sigmas=flex.double(sF.tolist()))
    f.set_observation_type_xray_amplitude()
    return f


def absence_table(H, I, sig):
    """Mean I/sigma in monoclinic (b-unique) reflection-condition classes."""
    h, k, l = H.T
    sn = I / np.maximum(sig, 1e-9)
    def st(m):
        return dict(n=int(m.sum()), frac_sig=float((sn[m] > 3).mean()) if m.any() else float('nan'),
                    mean_I=float(I[m].mean()) if m.any() else float('nan'),
                    mean_I_over_sig=float(sn[m].mean()) if m.any() else float('nan'))
    z = k == 0; ax = (h == 0) & (l == 0)
    return {
        'hkl_all': st(np.ones(len(I), bool)),
        'hkl_h+k_odd(C)': st((h + k) % 2 == 1), 'hkl_k+l_odd(A)': st((k + l) % 2 == 1), 'hkl_h+k+l_odd(I)': st((h + k + l) % 2 == 1),
        '0k0_k_even': st(ax & (k % 2 == 0)), '0k0_k_odd': st(ax & (k % 2 == 1)),
        'h0l_l_odd': st(z & (l % 2 == 1)), 'h0l_h_odd': st(z & (h % 2 == 1)), 'h0l_h+l_odd': st(z & ((h + l) % 2 == 1)),
        'h0l_ee': st(z & (h % 2 == 0) & (l % 2 == 0)), 'h0l_oe': st(z & (h % 2 == 1) & (l % 2 == 0)),
        'h0l_eo': st(z & (h % 2 == 0) & (l % 2 == 1)), 'h0l_oo': st(z & (h % 2 == 1) & (l % 2 == 1)),
    }


def choose_space_group(tab, ratio=0.25):
    """Monoclinic b-unique space group from absence statistics of the data.
    A condition is 'obeyed' when the violating class has mean I below `ratio`
    of the general mean.  Centrosymmetric choice is assumed when both a screw
    axis and a glide are present (P2_1/x is then the only group)."""
    gen = tab['hkl_all']['frac_sig']
    def absent(key):
        # class is absent when significant reflections are several times rarer than in general
        return tab[key]['n'] >= 3 and tab[key]['frac_sig'] < ratio * gen
    cent = [n for n, kx in (('C', 'hkl_h+k_odd(C)'), ('A', 'hkl_k+l_odd(A)'), ('I', 'hkl_h+k+l_odd(I)')) if absent(kx)]
    # axial class has very few reflections: compare its mean intensity with the even class
    screw = tab['0k0_k_odd']['n'] >= 2 and tab['0k0_k_odd']['mean_I'] < 0.1 * tab['0k0_k_even']['mean_I']
    glide = None
    if absent('h0l_oe') and absent('h0l_eo') and absent('h0l_oo'):
        glide = 'multiple'
    elif absent('h0l_eo') and absent('h0l_oo'):
        glide = 'c'
    elif absent('h0l_oe') and absent('h0l_oo'):
        glide = 'a'
    elif absent('h0l_oe') and absent('h0l_eo'):
        glide = 'n'
    lat = cent[0] if cent else 'P'
    if glide in ('a', 'c', 'n'):
        sym = f'{lat} 1 21/{glide} 1' if screw else f'{lat} 1 2/{glide} 1'
    else:
        sym = f'{lat} 1 21/m 1' if screw else f'{lat} 1 2/m 1'
    return sym, dict(centering=cent, screw_21=screw, glide=glide)
