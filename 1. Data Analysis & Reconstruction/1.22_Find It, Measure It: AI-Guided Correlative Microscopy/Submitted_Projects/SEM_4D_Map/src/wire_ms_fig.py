import glob,json,numpy as np,tifffile,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':17,'axes.titlesize':19,'axes.labelsize':18,'xtick.labelsize':15,'ytick.labelsize':15,'legend.fontsize':14})
W=glob.glob('datasets/**/data/Superconducting_Wire/AFM_SEM_EDS/',recursive=True)[0]
t=lambda f: np.nan_to_num(tifffile.imread(W+f).astype(np.float32))
J=json.load(open('wire_multiscale.json')); L=np.load('wire_ms_loc.npz'); A=np.load('wire_ms_arrays.npz'); pk=np.load('wire_peaks60.npy')
nb7,cu7,nb6=t('eds_Nb_700um_1000px.tif'),t('eds_Cu_700um_1000px.tif'),t('eds_Nb_60um_1000px.tif')
fig,ax=plt.subplots(2,3,figsize=(22,14.5))
# a overview
a=ax[0,0]; rgb=np.dstack([np.clip(ndi.gaussian_filter(cu7,1)/np.percentile(cu7,99.5),0,1),np.clip(ndi.gaussian_filter(nb7,1)/np.percentile(nb7,99.5),0,1),np.zeros_like(nb7)])
a.imshow(rgb,extent=[0,700,674,0]); a.contour(L['core'],levels=[0.5],colors='w',linewidths=1.5,extent=[0,700,0,674],origin='upper')
a.plot([40,140],[640,640],'w',lw=5); a.text(90,615,'100 µm',color='w',ha='center',fontsize=16,bbox=dict(fc='k',ec='none',alpha=0.7))
a.set_title('a  700 µm overview (EDS 0.7 µm/px)\nred = Cu, green = Nb, white line = core'); a.axis('off')
# b zoom
a=ax[0,1]; a.imshow(ndi.gaussian_filter(nb6,1),cmap='gray',extent=[0,60,60,0]); a.plot(pk[:,1]*0.06,pk[:,0]*0.06,'.',color='orange',ms=5)
a.plot([4,14],[56,56],'w',lw=5); a.text(9,53.5,'10 µm',color='w',ha='center',fontsize=16,bbox=dict(fc='k',ec='none',alpha=0.7))
a.set_title(f'b  60 µm zoom (EDS Nb, 0.06 µm/px)\n{J["filaments_60"]["n_detected"]} filaments, spacing {J["filaments_60"]["nn_spacing_median_um"]} µm'); a.axis('off')
# c AFM difference
a=ax[0,2]; D=A['A']-A['B']; v=np.percentile(np.abs(D),99)
im=a.imshow(D,cmap='RdBu_r',vmin=-v,vmax=v,extent=[0,20,20,0]); cb=plt.colorbar(im,ax=a,fraction=0.046); cb.set_label('scan 1 − scan 2 (nm)')
s=J['afm_two_scans']; a.set_title(f'c  Two AFM scans of the same 20 µm area\nr = {s["r_after_quadratic_level"]:.2f}; {100*s["diff_variance_from_row_offsets"]:.0f}% of the difference is line offsets\nafter row leveling r = {s["after_row_leveling"]["r"]:.2f}, rms diff {s["after_row_leveling"]["rms_diff_nm"]:.0f} nm',fontsize=17); a.set_xlabel('x (µm)'); a.set_ylabel('y (µm)')
# d scale ladder
a=ax[1,0]
feat=[('Wire diameter',640),('Core diameter',450),('Sub-element pitch',15.1),('Filament spacing',2.5),('Electron range (KO, 15 kV)',1.0),('EDS blur FWHM (60 µm map)',0.6)]
pix=[('Overview EDS px',0.7),('Zoom EDS px',0.06),('AFM px',0.04),('Zoom SE px',0.015)]
for i,(n,v) in enumerate(feat): a.plot(v,i,'o',color='C0',ms=13); a.text(v*1.6,i,n,va='center',fontsize=15,bbox=dict(fc='w',ec='none',pad=1))
for j,(n,v) in enumerate(pix): y=len(feat)+j; a.plot(v,y,'s',color='C3',ms=12); a.text(v*1.6,y,n,va='center',fontsize=15,bbox=dict(fc='w',ec='none',pad=1))
a.set_xscale('log'); a.set_xlim(0.01,8000); a.set_ylim(-0.8,len(feat)+len(pix)-0.2); a.invert_yaxis(); a.set_yticks([]); a.set_xlabel('length (µm, log scale)')
a.axvline(2*0.7,color='C3',ls='--',lw=1.5); a.text(1.6,-0.55,'2 overview px',color='C3',fontsize=14)
a.set_title('d  Feature sizes (blue) vs pixel sizes (red)')
# e overview SNR vs averaging
a=ax[1,1]; ws=[0.7,1.4,2.8,5.6]
for el,c in [('Nb','C2'),('Cu','C3')]:
    o=J['overview_snr'][el]; y=[o['SNR_1px'],o['SNR_1.4um_window'],o['SNR_2.8um_window'],o['SNR_5.6um_window']]
    a.plot(ws,y,'o-',color=c,lw=3,ms=10,label=f'{el} map')
a.axhline(1,color='k',ls=':',lw=2); a.text(0.72,1.06,'signal = noise',fontsize=14)
a.axvline(2.5,color='gray',ls='--'); a.text(2.6,0.25,'filament\nspacing',color='gray',fontsize=14)
a.set_xscale('log'); a.set_xticks(ws); a.set_xticklabels([str(w) for w in ws]); a.minorticks_off(); a.set_xlabel('averaging window (µm)'); a.set_ylabel('signal / noise inside core'); a.set_title('e  Overview EDS: when is composition trustworthy?'); a.legend(loc='upper left')
# f localisation ambiguity
a=ax[1,2]; pkv=np.load('wire_loc_peaks.npy')[:40]
a.bar(np.arange(1,len(pkv)+1),pkv,color=['C3']+['C7']*(len(pkv)-1))
p=J['locate_60_in_700']; a.set_xlabel('candidate position (ranked)'); a.set_ylabel('match r (zoom vs overview)'); a.set_ylim(0,0.55)
a.set_title(f'f  Where is the 60 µm field in the overview?\n{p["n_peaks_within_0.1_of_best"]} positions within 0.1 of the best: not unique')
plt.tight_layout(); plt.savefig('wire_multiscale.png',dpi=110)
