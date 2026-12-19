"""Development only: zone-axis amplitudes of the scattering matrix against the reference table, for several beam sets."""
import numpy as np, time
from mlm3 import hrtem_desc as hd
import hkphys as P
from tem_twin3.crystal import sigma_per_VA
from tem_twin3.multiscale import components as C, beams
from tem_twin3 import multiscale as ms
sig = sigma_per_VA(300) * 10; lam = P.wavelength_nm(300)
for mat, zone in (("SrTiO3", (0, 0, 1)), ("Si", (1, 1, 0)), ("Si", (0, 0, 1))):
    m = ms.material(mat); st = m.structure; lut = beams.ZoneLUT(m, zone, kv=300, t_max_nm=120.0)
    B = np.asarray(st.B) * 10; E = np.array(st.zone_frame(list(zone))); L = np.linalg.norm(np.asarray(zone, float) @ st.A) / 10
    R = [int(32 * np.linalg.norm(a) / 10) + 2 for a in st.A]
    h = np.stack(np.meshgrid(*[np.arange(-a, a + 1) for a in R], indexing="ij"), -1).reshape(-1, 3); g = h @ B @ E.T
    kp = np.hypot(g[:, 0], g[:, 1]); lay = np.rint(g[:, 2] * L).astype(int)
    ref = lut.node(4, -6); rg = lut.Gc @ E.T
    print(mat, zone, "L", L, "nslice", lut.cell.nslice, "dz", lut.cell.dz / 10)
    for kmax, nl in ((18, 0), (25, 0), (31, 0), (12, 1), (18, 1), (14, 2)):
        s = (kp < kmax) & (np.abs(lay) <= nl); hh, gg, kk = h[s], g[s], kp[s]
        o = np.lexsort((np.abs(gg[:, 2]), kk.round(6))); hh, gg, kk = hh[o], gg[o], kk[o]
        t0 = time.time(); dh = hh[:, None] - hh[None]; u, iv = np.unique(dh.reshape(-1, 3), axis=0, return_inverse=True)
        V = np.conj(np.concatenate([st.V_g(u[a:a + 20000]) for a in range(0, len(u), 20000)]))[iv.reshape(-1)].reshape(len(hh), -1)
        if np.abs(V[:, 1:]).max() == 0: continue
        th = np.array([4, -6]) * .5e-3; e = -gg[:, 2] - .5 * lam * kk ** 2 + gg[:, :2] @ th
        U = P.expm(1j * (sig * (1 + .08j) * V + np.diag(2 * np.pi * e)) * L); b = np.zeros(len(hh), complex); b[0] = 1; out = []
        for k in range(len(ref)): b = U @ b; out.append(b.copy())
        out = np.array(out); dd = np.abs(rg[:, None, 0] - gg[None, :, 0]) + np.abs(rg[:, None, 1] - gg[None, :, 1])
        acc = np.array([out[:, dd[q] < 1e-4].sum(1) for q in range(len(rg))]).T
        res = ["%3.0f nm %.3f" % ((k + 1) * L, np.sqrt((np.abs(acc[k] - ref[k]) ** 2).sum())) for k in [min(int(t / L), len(ref) - 1) for t in (20, 50, 100)]]
        print("  kmax %2d layers %d N %4d  |dW| at" % (kmax, nl, len(hh)), res, "sum ref %.3f mine %.3f" % ((np.abs(ref[-1])**2).sum(), (np.abs(acc[-1])**2).sum()), "%.1f s" % (time.time() - t0), flush=True)
from tem_twin3.multiscale.wave import reference_spectrum
print("film constants: material  V0  mu(atomic)  mu(meso)  extra absorption from texture beyond 8.79/nm (per nm)")
for nm in ("C", "Si3N4", "CuZr", "Si", "SiO2", "epoxy"):
    a = ms.material({"amorphous": nm}); kc, S = reference_spectrum(a); k = np.fft.fftfreq(1600, .04); K = np.hypot(*np.meshgrid(k, k)); nyq = P.good_size(64 / .0582946) / 128
    kx, ky = np.abs(np.meshgrid(k, k)); out_ = (kx > nyq) | (ky > nyq)
    print("  %-6s" % nm, a.name, round(a.V0, 4), a.mu_per_nm(300, lam * 12.5e3), a.mu_per_nm(300, 120.), sig ** 2 * (np.interp(K, kc, S, right=0) * out_).sum() / 64 ** 2)
