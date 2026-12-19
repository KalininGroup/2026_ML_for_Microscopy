"""Known-answer checks of the twin (SIMULATED). Output results/checks.json."""
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import afm
out = {}
nm = 1.0
# ---- 1. Hertz table: force balance and stiff limit
k,E,R,F0=0.3,1.0,20.0,2.0
c_off,dc,dg=afm.hertz_table(k,E,R,0.0)
c=c_off+dc*np.arange(len(dg)); A=4/3*E*np.sqrt(R)
delta=c-dg; res=np.max(np.abs(k*dg-A*np.maximum(delta,0)**1.5)/np.maximum(k*dg,1e-3)[dg>0.05][:1].max())
sel=dg>0.05; rel=np.max(np.abs(k*dg[sel]-A*delta[sel]**1.5)/(k*dg[sel]))
info=afm.setpoint_info(k,E,R,F0)
d_at=np.interp(c,c,dg)[np.argmin(abs(dg-info['d_sp']))]
out['hertz_force_balance_max_rel_err']=float(rel)
out['hertz_setpoint_indentation_nm']=float(info['delta']); out['hertz_contact_stiffness_nN_per_nm']=float(info['kc']); out['g_dd_dc']=float(info['g'])
# numerical slope of table at setpoint vs analytic g
i=np.argmin(abs(dg-info['d_sp'])); g_num=(dg[i+20]-dg[i-20])/(c[i+20]-c[i-20])
out['g_numeric_vs_analytic']=[float(g_num),float(info['g'])]
# ---- common synthetic geometry
ds=4.0; pad=120.0; L=800.0
n=int((L+2*pad)/ds)+2
def flat(h=0.0): return np.full((n,n),h)
nx,ny=64,8
base=dict(L=L,nx=nx,ny=ny,k=0.3,E=1.0,R=20.0,F0=2.0,kp_ratio=0.0,fz=1e6,zeta=0.7,tau_d=0.0,tau_c=2e-6,noise_d=0.0,noise_z=0.0)
# ---- 2. static check: flat surface, tiny noise-free, force stays at setpoint, height flat
r=afm.scan(flat(), ds,pad,v=1000.0,Ki=500.0,**base)
out['static_flat_force_dev_nN']=float(np.max(np.abs(r['f_tr']-2.0))); out['static_flat_height_range_nm']=float(np.ptp(r['z_tr']))
# ---- 3. ramp tracking: steady error e = s v / Ki (stiff contact, g ~ 1, ideal fast piezo). slope s
X,Y=np.meshgrid(np.arange(n)*ds-pad,np.arange(n)*ds-pad)
res=[]
for Ki in (200.,500.,1500.):
  for v in (2000.,8000.):
    s=0.05; surf=s*X   # ramp rising along +x
    b=dict(base); b['E']=50.0  # very stiff -> g close to 1
    info=afm.setpoint_info(b['k'],b['E'],b['R'],b['F0'])
    r=afm.scan(surf,ds,pad,v=v,Ki=Ki,**b)
    e_mid=np.mean(r['e_tr'][:,20:44]); pred=s*v/Ki   # deflection error in nm, g-independent derivation
    e_rt=np.mean(r['e_rt'][:,20:44])
    res.append(dict(Ki=Ki,v=v,g=info['g'],e_trace_nm=float(e_mid),e_retrace_nm=float(e_rt),e_pred_nm=pred,ratio=float(e_mid/pred)))
out['ramp_tracking']=res
# ---- 4. small-step decay rate = Ki (ideal fast piezo, stiff contact). Fit exp to error after a step-down in height (stay in contact)
res=[]
for Ki in (300.,1000.,3000.):
    b=dict(base); b['E']=50.0; b['nx']=256; 
    h=np.where(X>0.0, 0.0, 0.0)+np.where(X>400.0,-0.3,0.0)   # 0.3nm step down at x=400 (small)
    r=afm.scan(h,ds,pad,v=20000.0,Ki=Ki,dt=0.5e-6,**{kk:vv for kk,vv in b.items()})
    e=r['e_tr'][0]; pw=L/256; i0=int(400/pw); seg=e[i0+1:i0+1+60]; t=(np.arange(len(seg))+0.5)*pw/20000.0
    # error is -0.3*g*exp(-Ki g t) ; fit log|e|
    m=np.abs(seg)>0.02*np.abs(seg).max()
    p=np.polyfit(t[m][:20],np.log(np.abs(seg[m][:20])),1)
    g=afm.setpoint_info(b['k'],b['E'],b['R'],b['F0'])['g']
    res.append(dict(Ki=Ki,fitted_rate=float(-p[0]),predicted_rate=Ki*g))
out['step_decay']=res
# ---- 5. stability boundary and ring frequency vs Nyquist analysis
res=[]
for (fz,zeta,td,kp) in [(3000,0.4,50e-6,0.0),(2000,0.3,80e-6,3e-5),(4500,0.5,30e-6,0.0)]:
    g=afm.setpoint_info(0.3,1.0,20.0,2.0)['g']
    Kc,f180=afm.ki_crit(g,kp,2*np.pi*fz,zeta,td,2e-6)
    row=dict(fz=fz,zeta=zeta,tau_d=td,Kp_over_Ki=kp,Ki_crit=float(Kc),f180_Hz=float(f180),runs=[])
    for rho in (0.5,0.9,1.1):
        b=dict(base); b.update(nx=1024,ny=1,fz=fz,zeta=zeta,tau_d=td,kp_ratio=kp,E=1.0,noise_d=0.0005)
        h=np.where(X>5.0,0.3,0.0)   # 0.3 nm kick near the start of the line
        # pixel 0.78 nm, v so that Tpix = 2 us -> sampling every 2us
        r=afm.scan(h,ds,pad,v=L/1024/2e-6,Ki=rho*Kc,dt=0.5e-6,seed=3,**b)
        e=r['e_tr'][0]; t=np.arange(1024)*2e-6
        a1=np.std(e[40:200]); a2=np.std(e[600:1000])
        sp=np.abs(np.fft.rfft((e[100:612]-e[100:612].mean())*np.hanning(512))); fr=np.fft.rfftfreq(512,2e-6); fpk=fr[1:][np.argmax(sp[1:])]
        row['runs'].append(dict(rho=rho,std_early=float(a1),std_late=float(a2),late_over_early=float(a2/a1),peak_freq_Hz=float(fpk)))
    res.append(row)
out['stability']=res
# ---- 6. tip dilation vs analytic sphere over a step
Rt=30.0; H=10.0; dsx=1.0; nn=400
Xs,Ys=np.meshgrid(np.arange(nn)*dsx,np.arange(nn)*dsx)
step=np.where(Xs>200,H,0.0)
env=afm.dilate(step,dsx,Rt)
prof=env[200]; u=np.array([2,5,8,12,16,20]); x_check=200-u+0.5   # points left of the step edge on the low side
pred=np.maximum(H-(Rt-np.sqrt(Rt**2-u**2)),0.0)
meas=np.array([prof[int(200-uu)] for uu in u])
out['dilation_step_sphere']=dict(u_nm=u.tolist(),measured=meas.round(3).tolist(),analytic=pred.round(3).tolist(),max_abs_err_nm=float(np.max(abs(meas-pred))))
# ---- 7. drift: z ramp and lateral shift
b=dict(base); b.update(nx=64,ny=8)
r=afm.scan(flat(),ds,pad,v=1000.0,Ki=500.0,drift=(0,0,0.5),**b)
# frame time of line j: j*line_skip ; expected z = vz*t ; compare mean of trace per line
line_skip=(64/8)*2*L/1000.0; tj=np.arange(8)*line_skip+0.5*(L/1000.0)
zl=np.mean(r['z_tr'],axis=1); zl=zl-zl[0]; pred=0.5*(tj-tj[0])
out['z_drift_ramp']=dict(measured_nm=zl.round(2).tolist(),predicted_nm=pred.round(2).tolist(),max_rel_err=float(np.max(abs(zl[1:]-pred[1:])/pred[1:])),mean_force_dev_nN=float(np.mean(np.abs(r['f_tr']-2.0))))
h=np.where(X>400.0,5.0,0.0)
r0=afm.scan(h,ds,pad,v=1000.0,Ki=500.0,**b); r1=afm.scan(h,ds,pad,v=1000.0,Ki=500.0,drift=(1.0,0,0),**b)
# edge position: first pixel where z > mid, last simulated line vs first
def edge(zrow): 
    m=0.5*(zrow.max()+zrow.min()); i=np.where(zrow>m)[0][0]; return (i+0.5)*L/64
sh0=edge(r1['z_tr'][-1])-edge(r0['z_tr'][-1]); tL=7*line_skip+0.5*L/1000
out['x_drift_edge_shift']=dict(measured_nm=float(sh0),predicted_nm=float(-1.0*tL),pixel_nm=L/64)
# ---- 8. time step convergence on a rough scene
rng=np.random.default_rng(0)
from scipy.ndimage import gaussian_filter
rough=gaussian_filter(rng.normal(size=(n,n)),6)*8; rough+=np.where((X-300)**2+(Y-300)**2<40**2,12.0,0.0)
res=[]
for dt in (4e-6,2e-6,1e-6):
    b=dict(base); b.update(nx=64,ny=6,fz=3000,zeta=0.4,tau_d=50e-6,tau_c=8e-6,E=0.5)
    g=afm.setpoint_info(0.3,0.5,20.0,2.0)['g']; Kc,_=afm.ki_crit(g,0,2*np.pi*3000,0.4,50e-6,8e-6)
    r=afm.scan(rough,ds,pad,v=4000.0,Ki=0.4*Kc,dt=dt,**b)
    ideal=afm.dilate(rough,ds,20.0)
    res.append(dict(dt=dt,e_rms=float(np.std(r['e_tr'])),fmax=float(r['fmax']),z_sum=float(np.sum(r['z_tr']))))
out['dt_convergence']=res
json.dump(out,open(os.path.join(os.path.dirname(__file__),'..','results','checks.json'),'w'),indent=1)
print(json.dumps(out,indent=1))
