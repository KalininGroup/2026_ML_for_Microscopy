#!/usr/bin/env python3
"""ThermoAFM Challenge 2.10: tested, reproducible synthetic reference twin.
All parameters and sensor data are illustrative; this is not an experimentally
calibrated or validated AFM model.
"""
from __future__ import annotations
import argparse, csv, json, platform
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates, gaussian_filter1d

# Lumped thermal network, temperature rises above ambient (K).
C = np.array([18., 42., 9.])
GSH, GHM, GSA, GHA, GMA = .22, .12, .12, .08, .05
H = np.array([[1.,0.,0.],[.75,.25,0.],[0.,1.,0.],[0.,.35,.65]])
OFFSETS = np.array([.025,-.012,.008,-.018])
SIGMA_SENSOR_K = .02
B = np.array([[5.,13.,-4.],[-2.,-7.,3.],[3.,20.,9.]]) # nm/K, rows XYZ, cols stage/holder/mount
MEM_GAIN = np.array([2.,1.,5.]) # nm/K
TAU_MEM_S = 140.
DT = .1

def program(t, peak, ramp, hold, cool):
    if peak < 0 or min(ramp, hold, cool) < 0 or ramp <= 0 or cool <= 0:
        raise ValueError('peak must be >=0; ramp/cool >0; hold >=0')
    u=np.zeros_like(t,dtype=float)
    a=(t>=0)&(t<ramp); u[a]=peak*t[a]/ramp
    b=(t>=ramp)&(t<ramp+hold); u[b]=peak
    c=(t>=ramp+hold)&(t<=ramp+hold+cool)
    u[c]=peak*(1-(t[c]-ramp-hold)/cool)
    return u

def rhs(x,power):
    s,h,m=x
    qsh=GSH*(s-h); qhm=GHM*(h-m)
    return np.array([(power-qsh-GSA*s)/C[0],(qsh-qhm-GHA*h)/C[1],(qhm-GMA*m)/C[2]])

def thermal(t,u):
    x=np.zeros((len(t),3)); integ=0.; kp,ki=.9,.015
    for k in range(1,len(t)):
        dt=t[k]-t[k-1]; e=u[k-1]-x[k-1,0]
        integ=np.clip(integ+e*dt,-30,30); power=np.clip(kp*e+ki*integ,0,.9)
        y=x[k-1]; a=rhs(y,power); b=rhs(y+dt*a/2,power)
        c=rhs(y+dt*b/2,power); d=rhs(y+dt*c,power)
        x[k]=y+dt*(a+2*b+2*c+d)/6
    return x

def memory_state(t, states):
    q=np.zeros(len(t)); grad=states[:,1]-states[:,2]
    for k in range(1,len(t)):
        dt=t[k]-t[k-1]; q[k]=q[k-1]+dt*(grad[k-1]-q[k-1])/TAU_MEM_S
    return q

def drift_from_states(states,q):
    d=states@B.T+q[:,None]*MEM_GAIN[None,:]
    return d-d[0]

def specimen(nx,ny,width_um,height_um):
    x=np.linspace(0,width_um,nx); y=np.linspace(0,height_um,ny); X,Y=np.meshgrid(x,y)
    z=2.0*np.sin(2*np.pi*X/1.7)*np.cos(2*np.pi*Y/2.1)
    features=[(2.2,2.4,30.,.22),(5.1,6.,22.,.35),(7.8,3.5,36.,.28),(8.1,8.,18.,.42)]
    for cx,cy,amp,sig in features:
        z+=amp*np.exp(-((X-cx)**2+(Y-cy)**2)/(2*sig**2))
    return x,y,z,features

def warp_scan(x,y,z,t_scan,d_scan,line_rate_hz):
    """Pull-back warp: sample at (x-dx,y-dy); feature appears at true+(dx,dy).
    Z drift is added to the height channel. Boundary extension is nearest-edge,
    so no NaN/blank strip is introduced.
    """
    ny,nx=z.shape; line_s=1./line_rate_hz
    xx,yy=np.meshgrid(x,y); out=np.empty_like(z)
    for j in range(ny):
        frac=np.linspace(0.,1.,nx,endpoint=False)
        if j%2: frac=frac[::-1]
        ti=j*line_s+frac*line_s
        dx=np.interp(ti,t_scan,d_scan[:,0])/1000.
        dy=np.interp(ti,t_scan,d_scan[:,1])/1000.
        dz=np.interp(ti,t_scan,d_scan[:,2])
        # Map each output pixel back to its specimen coordinate.
        ix=np.interp(x-dx,x,np.arange(nx),left=0.,right=nx-1.)
        iy=np.interp(y[j]-dy,y,np.arange(ny),left=0.,right=ny-1.)
        out[j]=map_coordinates(z,np.vstack([np.full(nx,iy),ix]),order=1,mode='nearest')+dz
    return out

def run(args):
    rng=np.random.default_rng(args.seed)
    total=args.ramp_s+args.hold_s+args.cool_s
    tail=max(3*max(18.,75.,38.,TAU_MEM_S),args.tail_s)
    duration=total+tail
    t=np.arange(0,duration+DT/2,DT)
    u=program(t,args.peak_K,args.ramp_s,args.hold_s,args.cool_s)
    states=thermal(t,u)
    sensors=H@states.T+OFFSETS[:,None]+rng.normal(0,SIGMA_SENSOR_K*args.noise_scale,(4,len(t)))
    raw_est=(np.linalg.pinv(H)@(sensors-OFFSETS[:,None])).T
    # A transparent low-pass display estimate; raw channels remain available.
    est=gaussian_filter1d(raw_est,sigma=max(1.,args.filter_s/DT),axis=0,mode='nearest')
    q_true=memory_state(t,states); q_est=memory_state(t,est)
    truth=drift_from_states(states,q_true); estimate=drift_from_states(est,q_est)
    # First-order uncertainty propagation for instantaneous LS state estimate.
    cov=SIGMA_SENSOR_K**2*(np.linalg.pinv(H)@np.linalg.pinv(H).T)*(args.noise_scale**2)
    state_sd=np.sqrt(np.diag(cov)); drift_sd=np.sqrt(np.diag(B@cov@B.T))
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    nx,ny=args.pixels_per_line,args.scan_lines
    x,y,z,features=specimen(nx,ny,args.width_um,args.height_um)
    scan_dur=ny/args.line_rate_hz
    ts=np.arange(0,scan_dur+DT/2,DT)
    # The scenario is long enough for scan interpolation; clamp explicitly if not.
    dscan=np.column_stack([np.interp(ts,t,truth[:,j]) for j in range(3)])
    warped=warp_scan(x,y,z,ts,dscan,args.line_rate_hz)

    # Figure 1: full programme + relaxation.
    fig,ax=plt.subplots(figsize=(10,5)); ax.plot(t,u,'--',label='Stage command')
    for j,n in enumerate(['Stage','Holder','Mount']): ax.plot(t,states[:,j],label=f'{n} state')
    ax.axvline(total,color='k',ls=':',lw=1,label='Heating programme ends')
    ax.set(xlabel='Time (s)',ylabel='Temperature rise (K)',title='SIMULATED thermal states with post-programme relaxation')
    ax.grid(alpha=.25);ax.legend(ncol=2);fig.tight_layout();fig.savefig(out/'01_thermal_states.png',dpi=180);plt.close(fig)

    # Figure 2: raw four-channel observations.
    fig,ax=plt.subplots(figsize=(10,5))
    for i in range(4): ax.plot(t[::10],sensors[i,::10],lw=1,label=f'Sensor {i+1} (σ={SIGMA_SENSOR_K*args.noise_scale:.3f} K)')
    ax.set(xlabel='Time (s)',ylabel='Sensor reading (K rise)',title='SIMULATED raw four-channel temperature observations')
    ax.grid(alpha=.25);ax.legend(ncol=2);fig.tight_layout();fig.savefig(out/'02_sensor_channels.png',dpi=180);plt.close(fig)

    # Figure 3: truth vs noisy-observation-driven estimate, with analytical band.
    fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for j,n in enumerate('XYZ'):
        axs[j].plot(t,truth[:,j],label='Noise-free plant truth',lw=1.8)
        axs[j].plot(t,estimate[:,j],label='Filtered sensor-based estimate',alpha=.8,lw=1)
        axs[j].fill_between(t,estimate[:,j]-2*drift_sd[j],estimate[:,j]+2*drift_sd[j],alpha=.18,label='Approx. ±2σ sensor-noise band')
        axs[j].set_ylabel(f'{n} (nm)');axs[j].grid(alpha=.2)
    axs[0].set_title('SIMULATED relative tip–sample drift: truth vs sensor estimate')
    axs[-1].set_xlabel('Time (s)');axs[0].legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(out/'03_xyz_truth_estimate.png',dpi=180);plt.close(fig)

    # Figure 4: image pair, common physical axes, explicit Z height channel.
    fig,axs=plt.subplots(1,2,figsize=(10,4.5))
    im0=axs[0].imshow(z,origin='lower',extent=[x.min(),x.max(),y.min(),y.max()],aspect='equal')
    axs[0].set(title='Undistorted synthetic specimen',xlabel='X (µm)',ylabel='Y (µm)')
    im1=axs[1].imshow(warped,origin='lower',extent=[x.min(),x.max(),y.min(),y.max()],aspect='equal')
    axs[1].set(title='SIMULATED scan with XYZ drift',xlabel='X (µm)',ylabel='Y (µm)')
    fig.colorbar(im1,ax=axs[1],label='Height (nm; specimen + Z drift)')
    fig.suptitle(f'FOV {args.width_um:g} × {args.height_um:g} µm; {nx} × {ny} px; line time {1/args.line_rate_hz:.3g} s')
    fig.tight_layout();fig.savefig(out/'04_scan_distortion.png',dpi=180);plt.close(fig)

    # Figure 5: programme dependence at fixed parameters.
    scenarios=[('Slow ramp',args.peak_K,args.ramp_s*2,args.hold_s,args.cool_s),('Default',args.peak_K,args.ramp_s,args.hold_s,args.cool_s),('Higher peak',args.peak_K*1.5,args.ramp_s,args.hold_s,args.cool_s)]
    fig,ax=plt.subplots(figsize=(9,4.5))
    for name,pk,ra,ho,co in scenarios:
        tt=np.arange(0,ra+ho+co+tail+DT/2,DT); uu=program(tt,pk,ra,ho,co); ss=thermal(tt,uu); qq=memory_state(tt,ss); dd=drift_from_states(ss,qq)
        ax.plot(tt,dd[:,2],label=f'{name}: peak |Z|={np.max(np.abs(dd[:,2])):.1f} nm')
    ax.set(xlabel='Time (s)',ylabel='Z drift (nm)',title='Fixed-parameter response to different heating programmes (simulation)')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'05_programme_dependence.png',dpi=180);plt.close(fig)

    # Feature position table: approximate apparent shift at each feature's scan visit time.
    rows=[]; line_s=1/args.line_rate_hz
    for k,(fx,fy,amp,sig) in enumerate(features,1):
        row=int(np.clip(round(fy/args.height_um*(ny-1)),0,ny-1)); col=int(np.clip(round(fx/args.width_um*(nx-1)),0,nx-1))
        frac=(col/max(nx,1)) if row%2==0 else ((nx-1-col)/max(nx,1)); visit=row*line_s+frac*line_s
        dd=np.array([np.interp(visit,ts,dscan[:,j]) for j in range(3)])
        rows.append({'feature':k,'true_x_um':fx,'true_y_um':fy,'visit_time_s':float(visit),'apparent_shift_x_nm':float(dd[0]),'apparent_shift_y_nm':float(dd[1]),'height_channel_z_nm':float(dd[2]),'shift_x_px':float(dd[0]/1000/(args.width_um/nx)),'shift_y_px':float(dd[1]/1000/(args.height_um/ny))})
    with (out/'feature_shifts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

    with (out/'timeseries.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['time_s','command_K','truth_stage_K','truth_holder_K','truth_mount_K','sensor1_K','sensor2_K','sensor3_K','sensor4_K','estimate_stage_K','estimate_holder_K','estimate_mount_K','truth_x_nm','truth_y_nm','truth_z_nm','estimate_x_nm','estimate_y_nm','estimate_z_nm'])
        for i in range(len(t)): w.writerow([t[i],u[i],*states[i],*sensors[:,i],*est[i],*truth[i],*estimate[i]])
    metrics={'status':'synthetic simulation; not experimentally calibrated or validated','seed':args.seed,'dt_s':DT,'programme_s':total,'relaxation_tail_s':tail,'final_state_K':states[-1].tolist(),'final_abs_drift_nm':np.abs(truth[-1]).tolist(),'sensor_channels':4,'sensor_sigma_K':SIGMA_SENSOR_K*args.noise_scale,'sensor_matrix_rank':int(np.linalg.matrix_rank(H)),'sensor_matrix_condition_number':float(np.linalg.cond(H)),'state_noise_sd_K':state_sd.tolist(),'approx_drift_noise_sd_nm':drift_sd.tolist(),'scan_duration_s':scan_dur,'line_time_s':1/args.line_rate_hz,'feature_shifts':rows,'parameters':{'C_J_per_K':C.tolist(),'G_W_per_K':[GSH,GHM,GSA,GHA,GMA],'B_nm_per_K':B.tolist(),'tau_memory_s':TAU_MEM_S,'controller':'PI: kp=0.9, ki=0.015; integral clipped to ±30; heater power clipped to [0, 0.9] W'},'versions':{'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__},'limitations':['All plant parameters, sensors, and specimen are illustrative synthetic values.','The filtered estimate is an illustrative low-pass least-squares reconstruction, not a calibrated observer.','Noise band propagates instantaneous sensor noise through the linear observation and displacement maps; it excludes parameter uncertainty.','Three-node lumped thermal model and one linear relaxation state; no rate-independent hysteresis.','Z drift is added to the synthetic height channel; real AFM feedback response is not modelled.']}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    (out/'CONFIG.json').write_text(json.dumps(vars(args),indent=2))
    print(json.dumps({'status':metrics['status'],'final_state_K':metrics['final_state_K'],'sensor_condition_number':metrics['sensor_matrix_condition_number'],'metrics':str(out/'metrics.json')},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--peak-K',type=float,default=2.);p.add_argument('--ramp-s',type=float,default=120.)
    p.add_argument('--hold-s',type=float,default=140.);p.add_argument('--cool-s',type=float,default=190.)
    p.add_argument('--tail-s',type=float,default=800.);p.add_argument('--line-rate-hz',type=float,default=.4)
    p.add_argument('--scan-lines',type=int,default=128);p.add_argument('--pixels-per-line',type=int,default=256)
    p.add_argument('--width-um',type=float,default=10.);p.add_argument('--height-um',type=float,default=10.)
    p.add_argument('--noise-scale',type=float,default=1.);p.add_argument('--filter-s',type=float,default=2.)
    p.add_argument('--seed',type=int,default=7);p.add_argument('--output',default='results')
    a=p.parse_args()
    if a.peak_K<0 or min(a.ramp_s,a.cool_s,a.line_rate_hz,a.scan_lines,a.pixels_per_line,a.width_um,a.height_um)<=0 or a.hold_s<0 or a.noise_scale<0 or a.filter_s<=0:
        p.error('peak/noise/hold must be non-negative; ramp, cool, rate, dimensions, counts and filter must be positive')
    run(a)
if __name__=='__main__': main()
