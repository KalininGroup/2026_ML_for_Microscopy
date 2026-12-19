"""Extra known-answer check run after the verdict (does not touch the rule): ring frequency of the simulated loop at 1.1x the stability limit vs Nyquist-analysis frequency. SIMULATED."""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, afm
ds, pad, L = 4.0, 120.0, 800.0; n = int((L+2*pad)/ds)+2
X, Y = np.meshgrid(np.arange(n)*ds-pad, np.arange(n)*ds-pad)
res = []
for (fz, zeta, td, kp) in [(3000, 0.4, 50e-6, 0.0), (2000, 0.3, 80e-6, 3e-5), (4500, 0.5, 30e-6, 0.0), (1600, 0.2, 120e-6, 3e-5)]:
    g = afm.setpoint_info(0.3, 1.0, 20.0, 2.0)['g']; Kc, f180 = afm.ki_crit(g, kp, 2*np.pi*fz, zeta, td, 2e-6)
    npx = 4096; h = np.where(X > 5.0, 0.3, 0.0); dtp = 2e-6
    r = afm.scan(h, ds, pad, L=L, nx=npx, ny=1, v=L/npx/dtp, k=0.3, E=1.0, R=20.0, F0=2.0, Ki=1.1*Kc, kp_ratio=kp, fz=fz, zeta=zeta, tau_d=td, tau_c=2e-6,
                 noise_d=0.0005, noise_z=0.0, dt=0.5e-6, seed=3)
    e = r['e_tr'][0]; seg = e[200:1200]; seg = seg-seg.mean()
    sp = np.abs(np.fft.rfft(seg*np.hanning(len(seg)), n=65536)); fr = np.fft.rfftfreq(65536, dtp); f_sim = float(fr[1:][np.argmax(sp[1:])])
    res.append(dict(fz=fz, zeta=zeta, tau_d=td, f180_nyquist_Hz=float(f180), f_ring_sim_Hz=f_sim, rel_diff=float(abs(f_sim-f180)/f180)))
json.dump(res, open(os.path.join(os.path.dirname(__file__), '..', 'results', 'checks2_ring_freq.json'), 'w'), indent=1); print(json.dumps(res, indent=1))
# dilation check with the pixel-centre convention (step pixels start at index 201, so distance from pixel 200-u to the edge is u+1)
Rt, H = 30.0, 10.0; nn = 400; Xs, Ys = np.meshgrid(np.arange(nn)*1.0, np.arange(nn)*1.0); env = afm.dilate(np.where(Xs > 200, H, 0.0), 1.0, Rt)
u = np.array([2, 5, 8, 12, 16, 20]); pred = np.maximum(H-(Rt-np.sqrt(Rt**2-(u+1.0)**2)), 0); meas = np.array([env[200][int(200-uu)] for uu in u])
d = dict(u_nm=u.tolist(), measured=meas.round(3).tolist(), analytic_pixel_convention=pred.round(3).tolist(), max_abs_err_nm=float(np.max(np.abs(meas-pred))))
json.dump(d, open(os.path.join(os.path.dirname(__file__), '..', 'results', 'checks2_dilation.json'), 'w'), indent=1); print(d)
