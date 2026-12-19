"""Same Sites · where does the cutoff land after smoothing?  A retrospective audit tool.
Run:   streamlit run app.py          Check without Streamlit:   python -E -B app.py --selftest
Offline. Uses the starter finder unchanged. The optional ensemble tab needs PyTorch and runs on the CPU or a GPU. See ../rule-118/README.md for the evidence and its limits."""
import sys,io,json,csv,os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;INP=ROOT/'identity'/'inputs'/'experimental'
sys.path[:0]=[str(ROOT/'trust-118'),str(ROOT/'pairs'/'evidence'/'Learned'),str(ROOT/'benchmark'/'study')]
import trust118 as T
import tool118 as TOOL
import starter_fast as S
import matching
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager as fm
GRID=(0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40);BLUE,ORANGE,AQUA,INK,SUB='#5aa9ff','#ff8552','#3fe0b5','#f3f5f1','#b0c7d1';BG,PANEL,EDGE='#09151f','#0e1f2b','#34505e'      # the dark instrument palette of .streamlit/config.toml
STATE={'kept':'Kept at this cutoff','cutoff':'Depends on the cutoff','lost':'Lost at every cutoff tried'};SCOL={'kept':'#b8b8b8','cutoff':BLUE,'lost':ORANGE}
def font():
    for d in(Path(os.environ.get('LOCALAPPDATA',''))/'Microsoft'/'Windows'/'Fonts',Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'):
        fs=sorted(d.glob('FAUSansOffice-*.ttf')) if d.exists() else []
        if fs:
            for f in fs:fm.fontManager.addfont(str(f))
            return 'FAUSans Office'
    return 'DejaVu Sans'
plt.rcParams.update({'font.family':font(),'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':EDGE,'figure.facecolor':BG,'savefig.facecolor':BG,'axes.facecolor':PANEL,'text.color':INK,'legend.facecolor':PANEL,'legend.edgecolor':EDGE,'legend.labelcolor':INK,'axes.labelcolor':SUB,'xtick.color':SUB,'ytick.color':SUB,'axes.grid':True,'grid.color':'#1c3442','font.size':10})
# ---------- analysis, no Streamlit below this line until main() ----------
def equivalent_cutoff(x,sigma,cut):
    """the starter cutoff that gives the same detections as filtering first and then using `cut`. Needs no labels."""
    lo,hi=np.percentile(x,[1,99]);g=gaussian_filter(x,sigma);lo2,hi2=np.percentile(g,[1,99]);return float((lo2+cut*(hi2-lo2)-lo)/max(hi-lo,1e-12))
def find(x,sigma,cut):return S.predict(x,float(sigma),4,float(cut))['xy']
def sweep(x,sigma):return {'raw':{t:find(x,0.,t) for t in GRID},'smoothed':{t:find(x,sigma,t) for t in GRID}}
def spacings(sw,cut):
    """one record per raw nearest-neighbour spacing at `cut`, with the highest smoothed cutoff at which both ends are still found"""
    raw=sw['raw'][cut];e,_=T.pairs_of(raw);link={t:T.links(raw,sw['smoothed'][t]) for t in GRID};out=[]
    for i,j in e:
        L=float(np.hypot(*(raw[i]-raw[j])))
        if L<=T.LINK:continue
        ok=[t for t in GRID if link[t][i]>=0 and link[t][j]>=0];top=max(ok) if ok else None
        state='kept' if top is not None and top>=cut else 'cutoff' if top is not None else 'lost'
        a,b=(link[top][i],link[top][j]) if top is not None else (-1,-1);v=float(np.hypot(*(sw['smoothed'][top][a]-sw['smoothed'][top][b]))) if top is not None else None
        out.append(dict(i=int(i),j=int(j),raw_px=L,state=state,highest_cutoff=top,smoothed_px=v))
    return raw,out
def curve(sw,cut):
    """label-free: detections per cutoff, and the share of raw spacings at `cut` whose two ends are both found after smoothing"""
    raw=sw['raw'][cut];e,_=T.pairs_of(raw);e=e[[np.hypot(*(raw[i]-raw[j]))>T.LINK for i,j in e]] if len(e) else e;rows=[]
    for t in GRID:
        lk=T.links(raw,sw['smoothed'][t]);rows.append(dict(cutoff=t,raw_sites=len(sw['raw'][t]),smoothed_sites=len(sw['smoothed'][t]),raw_spacings_found=float(np.mean((lk[e]>=0).all(1))) if len(e) else float('nan')))
    return rows
def edges(xy):
    from scipy.spatial import cKDTree
    if len(xy)<2:return []
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return sorted(out)
def against_reference(sw,xy):
    """needs fitted reference positions. Agreement is with those references, not absolute accuracy."""
    E=edges(xy);rows=[]
    for arm in('raw','smoothed'):
        for t in GRID:
            p=sw[arm][t];ix,_=matching.match(p,xy,2.);a=np.full(len(xy),-1);a[ix[:,1]]=ix[:,0]
            err=[abs(np.hypot(*(p[a[u]]-p[a[v]]))-np.hypot(*(xy[u]-xy[v]))) for u,v in E if a[u]>=0 and a[v]>=0]
            rows.append(dict(arm=arm,cutoff=t,measurable=len(err),reference_spacings=len(E),share=len(err)/max(1,len(E)),extra=len(p)-len(ix),missing=len(xy)-len(ix),agreement_px=float(np.mean(err)) if err else float('nan')))
    return rows
def has_torch():
    try:
        import torch;_=(torch.nn.Conv2d,torch.cuda.is_available(),torch.zeros(1))
    except Exception:return False
    return True
def ensemble(x,wide=False):
    """the voting ensemble of ../ensemble-118 on one image: (x, y), mean peak height and the weakest member's height. Needs PyTorch."""
    p=str(ROOT/'ensemble-118')
    if p not in sys.path:sys.path.insert(0,p)
    import detect as DET
    xy,hm,low=DET.detect(x,weights=ROOT/'wide-118'/'weights-wide.pt' if wide else None);return np.asarray(xy,float).reshape(-1,2),np.asarray(hm,float),np.asarray(low,float)
def measurable(p,xy):
    """reference spacings with both ends matched within 2 px, counted as in against_reference: (measurable, reference spacings, extra detections)"""
    E=edges(xy);p=np.asarray(p,float).reshape(-1,2)
    if not len(p):return 0,len(E),0
    ix,_=matching.match(p,xy,2.);a=np.full(len(xy),-1);a[ix[:,1]]=ix[:,0];return sum(a[u]>=0 and a[v]>=0 for u,v in E),len(E),len(p)-len(ix)
def fig_ensemble(x,sigma,cut,starter,ens):
    g=gaussian_filter(x,sigma);fig,ax=plt.subplots(1,2,figsize=(8.8,4.6))
    for a,im,p,ttl,c in((ax[0],g,starter,"Starter's smoothing, cutoff %.2f · %d sites"%(cut,len(starter)),'#f5c400'),(ax[1],x,ens,'Ensemble with member vote · %d sites'%len(ens),AQUA)):
        a.imshow(im,cmap='gray',vmin=np.percentile(im,1),vmax=np.percentile(im,99.7));a.set_title(ttl,loc='left',fontsize=10.5,fontweight='bold',color=INK);a.set_xticks([]);a.set_yticks([]);a.grid(False)
        if len(p):a.scatter(p[:,0],p[:,1],s=16,facecolors='none',edgecolors=c,linewidths=1.2)
    fig.tight_layout();return fig
def summary(sw,cut):
    """label-free numbers for one image: spacings by state, and the highest cutoff that keeps every cutoff-dependent spacing"""
    raw,sp=spacings(sw,cut);n={k:sum(r['state']==k for r in sp) for k in STATE};dep=[r['highest_cutoff'] for r in sp if r['state']=='cutoff']
    return dict(raw=raw,spacings=sp,n=n,total=len(sp),needed=min(dep) if dep else None)
def with_units(sp,pixel_pm):
    out=[]
    for r in sp:
        q=dict(first_site=r['i'],second_site=r['j'],state=STATE[r['state']],highest_cutoff_with_both_ends=r['highest_cutoff'],raw_px=round(r['raw_px'],4),smoothed_px=None if r['smoothed_px'] is None else round(r['smoothed_px'],4))
        if pixel_pm:q['raw_pm']=round(r['raw_px']*pixel_pm,2);q['smoothed_pm']=None if r['smoothed_px'] is None else round(r['smoothed_px']*pixel_pm,2)
        out.append(q)
    return out
def png(fig):
    b=io.BytesIO();fig.savefig(b,format='png',dpi=200,bbox_inches='tight');return b.getvalue()
OXYGEN=('unknown','stays','follows','moves opposite');FOCUS=TOOL.FOCUS
FOCUS_LABEL={'zero':'At zero defocus','within 4 nm':'Within ±4 nm of it','unknown':'Unknown or further out'}
def bound(apparent_pm,th,oxygen,focus='zero'):
    """tool118.bias_bound, the function the trust app uses, so both apps give one answer. Returns its dict: status 'calibrated' or 'uncalibrated' with a reason."""
    if not np.isfinite(apparent_pm):raise ValueError('The apparent shift must be a finite number of picometres')
    if oxygen not in OXYGEN:raise ValueError('Oxygen must be one of: '+', '.join(OXYGEN))
    if focus not in FOCUS:raise ValueError('Focus must be one of: '+', '.join(FOCUS))
    return TOOL.bias_bound(apparent_pm,th,oxygen='opposite' if oxygen=='moves opposite' else oxygen,focus=focus)
def load_json(p):return json.loads(Path(p).read_text()) if Path(p).exists() else None
def fig_three(x,sigma,cut,sw,raw,sp):
    """raw, the starter's defaults, and the chosen settings, on one scale"""
    lo,hi=np.percentile(x,[1,99]);sc=(x-lo)/max(hi-lo,1e-12);sm=gaussian_filter(sc,sigma);fig,ax=plt.subplots(1,3,figsize=(15,5.5));Y='#f0c800'
    ax[0].imshow(sc,cmap='gray',vmin=0,vmax=1);ax[0].scatter(raw[:,0],raw[:,1],s=12,facecolors='none',edgecolors=Y,lw=.9);ax[0].set_title('Raw · %d sites'%len(raw),loc='left',fontsize=12,fontweight='bold',color=INK)
    for a,c,ttl in((ax[1],0.25,'Smoothed at 0.25 (starter default)'),(ax[2],cut,'Smoothed at %.2f (chosen)'%cut)):
        e=sw['smoothed'][c];lk=T.links(raw,e);a.imshow(sm,cmap='gray',vmin=0,vmax=1)
        for r in sp:
            ok=lk[r['i']]>=0 and lk[r['j']]>=0;col='#d0d0d0' if ok else (ORANGE if r['highest_cutoff'] is None else BLUE);a.plot(raw[[r['i'],r['j']],0],raw[[r['i'],r['j']],1],color=col,lw=1.0 if ok else 2.6,solid_capstyle='round')
        a.scatter(e[:,0],e[:,1],s=12,facecolors='none',edgecolors=Y,lw=.9);a.set_title('%s · %d sites'%(ttl,len(e)),loc='left',fontsize=12,fontweight='bold',color=INK)
    for k,col in(('both ends found','#d0d0d0'),('depends on the cutoff: found at a lower one',BLUE),('lost at every cutoff tried',ORANGE)):ax[1].plot([],[],color=col,lw=2.6,label=k)
    for a in ax:a.set_xticks([]);a.set_yticks([]);a.grid(False)
    fig.legend(*ax[1].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=11);fig.tight_layout(rect=(0,.07,1,.98));return fig
def fig_pooled(P):
    fig,ax=plt.subplots(1,3,figsize=(11,3.4))
    for arm,c,m in(('raw',BLUE,'o'),('smoothed',ORANGE,'s')):
        r=[q for q in P if q['arm']==arm];t=[q['cutoff'] for q in r]
        ax[0].plot(t,[100*q['measurable'] for q in r],color=c,lw=2,marker=m,label=arm);ax[1].plot(t,[q['extra'] for q in r],color=c,lw=2,marker=m);ax[2].plot(t,[q['agreement_own'] for q in r],color=c,lw=2,marker=m)
    for a,ttl in zip(ax,('Reference spacings measurable (%)','Extra detections','Agreement with fitted references (px)')):a.axvline(0.25,color=INK,lw=1,ls='--');a.set_xlabel('cutoff');a.set_title(ttl,loc='left',fontsize=10.5,fontweight='bold',color=INK)
    ax[0].legend(frameon=False);fig.tight_layout();return fig
def fig_sim(Sim,k):
    fig,ax=plt.subplots(figsize=(5.6,4.6));d=Sim['imposed_pm'];ax.plot([0,22],[0,22],color=INK,lw=1,ls='--',label='ideal agreement')
    for key,c,m,lab in(('joint',BLUE,'o','Ti and O together'),('Ti',ORANGE,'s','Ti only, O fixed')):
        v=[Sim['thermal'][key][str(q)] for q in d];y=np.array([q['recovered_pm'][k] for q in v]);lo=np.array([q['lo_pm'][k] for q in v]);hi=np.array([q['hi_pm'][k] for q in v])
        ax.errorbar(d,y,yerr=[y-lo,hi-y],color=c,lw=2,marker=m,ms=7,capsize=3,label=lab)
    ax.set_xlim(0,22);ax.set_ylim(0,22);ax.set_xticks([0,5,10,20]);ax.set_xlabel('Imposed displacement (pm)');ax.set_ylabel('Recovered displacement (pm)');ax.legend(frameon=False,loc='upper left')
    ax.set_title('%.1f nm'%Sim['nm'][k],loc='left',fontsize=11,fontweight='bold',color=INK);fig.tight_layout();return fig
def saved_frames():
    with np.load(INP/'images.npz',allow_pickle=False) as v:im={k:v[k] for k in v.files}
    with np.load(INP/'reference.npz',allow_pickle=False) as v:ref={k:v[k] for k in v.files}
    idx=json.loads((INP/'index.json').read_text())
    return [(idx[i]['image_id'],im['values'][im['cut'][i]:im['cut'][i+1]].reshape(s).astype(float),ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float)) for i,s in enumerate(im['shape'])]
def read_upload(name,data):
    try:
        if name.lower().endswith('.npy'):a=np.load(io.BytesIO(data),allow_pickle=False)
        else:
            from PIL import Image
            a=np.asarray(Image.open(io.BytesIO(data)).convert('F'))
    except Exception:raise ValueError('This file could not be read as an image. Save one frame as PNG, TIFF or a 2D NumPy array (.npy).') from None
    a=np.asarray(a,float)
    if a.ndim==3:
        if a.shape[-1] not in(3,4):raise ValueError('Expected one 2D image. This file holds a stack of shape %s; save a single frame'%(a.shape,))
        a=a[...,:3].mean(-1)
    if a.ndim!=2 or not np.isfinite(a).all() or min(a.shape)<16:raise ValueError('Expected one finite 2D image at least 16 pixels wide')
    return a
def to_csv(rows):
    b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(rows[0]) if rows else ['i']);w.writeheader();w.writerows(rows);return b.getvalue()
def fig_image(x,sigma,cut,sw,raw,sp):
    fig,ax=plt.subplots(1,2,figsize=(11,5.6));lo,hi=np.percentile(x,[1,99]);sc=(x-lo)/max(hi-lo,1e-12)
    ax[0].imshow(sc,cmap='gray',vmin=0,vmax=1);ax[0].scatter(raw[:,0],raw[:,1],s=10,facecolors='none',edgecolors='#f0c800',lw=.8);ax[0].set_title('Raw · %d sites at cutoff %.2f'%(len(raw),cut),loc='left',fontsize=11,fontweight='bold',color=INK)
    ax[1].imshow(gaussian_filter(sc,sigma),cmap='gray',vmin=0,vmax=1);n={k:0 for k in STATE}
    for r in sp:
        n[r['state']]+=1;ax[1].plot(raw[[r['i'],r['j']],0],raw[[r['i'],r['j']],1],color=SCOL[r['state']],lw=1.0 if r['state']=='kept' else 2.4,solid_capstyle='round')
    e=sw['smoothed'][cut];ax[1].scatter(e[:,0],e[:,1],s=10,facecolors='none',edgecolors='#f0c800',lw=.8);ax[1].set_title('Smoothed · %d sites at cutoff %.2f'%(len(e),cut),loc='left',fontsize=11,fontweight='bold',color=INK)
    for k in STATE:ax[1].plot([],[],color=SCOL[k],lw=2.4,label='%s (%d)'%(STATE[k],n[k]))
    ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.02),ncol=3,frameon=False,fontsize=9)
    for a in ax:a.set_xticks([]);a.set_yticks([]);a.grid(False)
    fig.tight_layout();return fig
def fig_curve(rows,cut,teq):
    fig,ax=plt.subplots(1,2,figsize=(11,3.6));t=[r['cutoff'] for r in rows]
    ax[0].plot(t,[r['raw_sites'] for r in rows],color=BLUE,lw=2,marker='o',label='raw');ax[0].plot(t,[r['smoothed_sites'] for r in rows],color=ORANGE,lw=2,marker='s',label='smoothed');ax[0].set_ylabel('sites found');ax[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True));ax[0].legend(frameon=False)
    ax[1].plot(t,[100*r['raw_spacings_found'] for r in rows],color=ORANGE,lw=2,marker='s');ax[1].set_ylabel('% of raw spacings with both ends found')
    for a in ax:
        a.axvline(cut,color=INK,lw=1,ls='--');a.set_xlabel('cutoff applied after smoothing')
        if GRID[0]<=teq<=GRID[-1]:a.axvline(teq,color=AQUA,lw=1.5,ls=':')
    ax[0].set_title('Sites against cutoff',loc='left',fontsize=11,fontweight='bold',color=INK);ax[1].set_title('Raw spacings that survive smoothing',loc='left',fontsize=11,fontweight='bold',color=INK)
    fig.tight_layout();return fig
def fig_reference(rows,cut):
    fig,ax=plt.subplots(1,3,figsize=(11,3.4))
    for arm,c,m in(('raw',BLUE,'o'),('smoothed',ORANGE,'s')):
        r=[q for q in rows if q['arm']==arm];t=[q['cutoff'] for q in r]
        ax[0].plot(t,[100*q['share'] for q in r],color=c,lw=2,marker=m,label=arm);ax[1].plot(t,[q['extra'] for q in r],color=c,lw=2,marker=m);ax[2].plot(t,[q['agreement_px'] for q in r],color=c,lw=2,marker=m)
    for a,ttl in zip(ax,('Reference spacings measurable (%)','Extra detections','Agreement with fitted references (px)')):a.axvline(cut,color=INK,lw=1,ls='--');a.set_xlabel('cutoff');a.set_title(ttl,loc='left',fontsize=10.5,fontweight='bold',color=INK)
    ax[0].legend(frameon=False);fig.tight_layout();return fig
# ---------- Streamlit ----------
def main():
    import streamlit as st
    st.set_page_config(page_title='Same Sites · cutoff audit',page_icon=':material/blur_on:',layout='wide')
    frames=st.cache_data(saved_frames)();cached_sweep=st.cache_data(sweep,max_entries=24);cached_ref=st.cache_data(against_reference,max_entries=24);cached_ens=st.cache_data(ensemble,max_entries=24);torch_ok=st.cache_resource(has_torch)()
    def reset():st.session_state.update(sigma=1.0,cut=0.25)
    N=st.column_config.NumberColumn;COLS=dict(first_site=N('First site'),second_site=N('Second site'),state=st.column_config.TextColumn('State'),highest_cutoff_with_both_ends=N('Highest cutoff with both ends',format='%.2f',help='The highest cutoff tried at which both ends are still found after smoothing.'),raw_px=N('Raw (px)',format='%.2f'),smoothed_px=N('Smoothed (px)',format='%.2f'),raw_pm=N('Raw (pm)',format='%.1f'),smoothed_pm=N('Smoothed (pm)',format='%.1f'))
    with st.sidebar:
        st.header('Image');src=st.segmented_control('Source',('Saved frame','Upload'),default='Saved frame',required=True,key='source');xy=None
        if src=='Upload':
            up=st.file_uploader('One 2D image',type=['png','tif','tiff','npy'],help='PNG, TIFF or NumPy .npy. Colour images are averaged to grey. Large images take longer: about 10 s at 1024 × 1024 px and 40 s at 2048 × 2048 px.')
            if not up:st.info('Upload an image to begin, or switch back to a saved frame.');st.stop()
            try:x=read_upload(up.name,up.getvalue());name=up.name
            except Exception as err:st.error(str(err),title='Could not read this file');st.stop()
        else:
            k=st.selectbox('Experimental frame',range(len(frames)),format_func=lambda i:'Frame %d of %d'%(i+1,len(frames)),index=3,key='frame',help='ParticleLocSeg experimental images, CC BY 4.0, with fitted reference positions.');name,x,xy=frames[k]
        pix=st.number_input('Pixel size (pm per pixel)',0.0,1000.0,0.0,1.0,key='pixel',help='Optional. Adds picometre columns to the table and the download. Leave at 0 to stay in pixels.') or None
        st.header('Finder settings');sigma=st.slider('Gaussian width (px)',0.5,2.0,1.0,0.25,key='sigma');cut=st.select_slider('Peak cutoff',GRID,value=0.25,key='cut',format_func=lambda v:'%.2f'%v)
        st.button('Starter defaults',icon=':material/restart_alt:',on_click=reset,help='Width 1.0 px and cutoff 0.25.')
        st.caption('The starter scales the raw image to its 1st and 99th percentiles, filters it and keeps peaks above the cutoff.')
    st.title('Where does the cutoff land after smoothing?')
    st.caption('A retrospective audit tool for atomic-column spacings · %s · %d × %d px. It shows how sensitive a measurement is to the peak cutoff. It does not choose a cutoff, it does not certify a spacing and it does not test whether the image shows atomic columns.'%(name,x.shape[1],x.shape[0]))
    with st.spinner('Finding columns at %d cutoffs'%len(GRID)):sw=cached_sweep(x,sigma)
    teq=equivalent_cutoff(x,sigma,cut);S0=summary(sw,cut);raw,sp,n=S0['raw'],S0['spacings'],S0['n'];base=summary(sw,0.25)
    if not S0['total']:st.warning('No column spacings were found in this image at cutoff %.2f. Try a lower cutoff, or check that the image shows bright atomic columns on a dark background.'%cut,icon=':material/search_off:')
    tabs=st.tabs([':material/visibility: This image',':material/tune: Cutoff sweep',':material/table_rows: Spacings',':material/science: Displacement bias',':material/fact_check: Evidence and limits',':material/hub: Ensemble detector'])
    with tabs[0]:
        a,b,c,d=st.columns(4);a.metric('Nominal cutoff','%.2f'%cut,border=True)
        b.metric('On filtered scale','%.3f'%teq,delta='%+.3f'%(teq-cut),delta_color='off',border=True,help='Filtering first and then applying the nominal cutoff gives the same detections as the starter run at this cutoff. Computed from the image alone.')
        c.metric('Raw spacings kept','%d of %d'%(n['kept'],S0['total']),delta='%+d vs 0.25'%(n['kept']-base['n']['kept']) if cut!=0.25 else None,border=True)
        d.metric('Cutoff-dependent',n['cutoff'],border=True,help='Both ends reappear at a lower cutoff. A prompt to look, not a recovered measurement.')
        f=fig_three(x,sigma,cut,sw,raw,sp);st.pyplot(f,alt='The image raw, smoothed at the starter cutoff and smoothed at the chosen cutoff, with spacings coloured by whether both ends are found')
        if 0<=teq<=1 and abs(teq-cut)>=0.005:msg='Smoothing changes the peak heights while the cutoff stays on the unfiltered scale. On this image a cutoff of **%.2f** applied after filtering first corresponds to **%.3f** in the starter, so the starter as shipped is the **%s** of the two.'%(cut,teq,'stricter' if teq<cut else 'more lenient')
        else:msg='On this image the two orders of operation land on nearly the same cutoff (%.3f).'%teq
        st.markdown(msg)
        if n['cutoff']:st.info('%d raw spacing%s missing at cutoff %.2f and found again at %.2f or lower. Whether to trust them is not something this tool can decide.'%(n['cutoff'],' is' if n['cutoff']==1 else 's are',cut,S0['needed']),title='Sensitive to the cutoff',icon=':material/info:')
        st.download_button('Download this figure (PNG)',png(f),file_name='cutoff-%s.png'%Path(name).stem,mime='image/png',icon=':material/download:');plt.close(f)
    with tabs[1]:
        st.subheader('No labels needed');f=fig_curve(curve(sw,cut),cut,teq);st.pyplot(f,alt='Sites found, and share of raw spacings surviving smoothing, against the cutoff');plt.close(f)
        st.caption('Dashed line: chosen cutoff. Dotted line: the same cutoff on the filtered scale. The right panel counts raw spacings found at cutoff %.2f whose two ends are both found after smoothing.'%cut)
        if xy is not None:
            st.subheader('This frame against its fitted references');R=cached_ref(sw,xy);f=fig_reference(R,cut);st.pyplot(f,alt='Measurable reference spacings, extra detections and agreement for raw and smoothed images against the cutoff');plt.close(f)
            st.caption('Uses reference labels, so this is an audit after the fact. The references are fitted positions: the last panel shows agreement with them, not absolute accuracy. Extra detections may include real columns the references omit.')
            with st.expander('Numbers for this frame'):st.dataframe([dict(arm=r['arm'],cutoff=r['cutoff'],measurable='%d of %d'%(r['measurable'],r['reference_spacings']),extra=r['extra'],missing=r['missing'],agreement_px=round(r['agreement_px'],3)) for r in R],hide_index=True)
        P=load_json(ROOT/'rule-118'/'posthoc.json')
        if P:
            st.subheader('All ten experimental frames, starter width 1.0');f=fig_pooled(P['experimental']['sweep']);st.pyplot(f,alt='Pooled over ten frames, smoothed images measure fewer reference spacings than raw only at cutoff 0.25 and above');plt.close(f)
            g={(q['arm'],q['cutoff']):q for q in P['experimental']['sweep']};r25,s25,s20=g[('raw',0.25)],g[('smoothed',0.25)],g[('smoothed',0.2)]
            st.markdown('Saved result, 514 reference spacings. At 0.25 the smoothed pipeline measures **%.1f%%** against **%.1f%%** raw. At 0.20 it measures **%.1f%%** with %d extra detections, against %d for raw at 0.25. This sweep was added after the first results were read and rests on ten frames from one dataset.'%(100*s25['measurable'],100*r25['measurable'],100*s20['measurable'],s20['extra'],r25['extra']))
    with tabs[2]:
        pick=st.pills('Show',list(STATE),selection_mode='multi',default=list(STATE),key='show',format_func=lambda k:'%s (%d)'%(STATE[k],n[k]))
        rows=with_units([r for r in sp if r['state'] in pick],pix)
        if rows:st.dataframe(rows,hide_index=True,height=420,column_config=COLS)
        else:st.info('No spacing in the selected classes.')
        st.caption('Spacings are raw nearest-neighbour pairs at cutoff %.2f. An end counts as found when a smoothed site is its mutual nearest neighbour within 1 px. That shows a peak is still there. It does not show the peak has not moved.'%cut)
        st.download_button('Download all %d spacings (CSV)'%len(sp),to_csv(with_units(sp,pix)),file_name='spacings-%s.csv'%Path(name).stem,mime='text/csv',icon=':material/download:')
    with tabs[3]:
        Sim=load_json(ROOT/'evidence-118'/'simulation.json')
        st.warning('This tab is a simulation of one material and one set of optics: SrTiO₃ along [001], 200 keV, 22 mrad, HAADF 60–110 mrad, frozen phonons, no aberrations, no source size, no noise, no filter. It is independent of the image loaded on the left.',title='Scope',icon=':material/science:')
        L,Rr=st.columns([5,6])
        with L:
            if Sim:
                valid=[Sim['nm'][i] for i in Sim['panel_index']];nm=st.select_slider('Thickness (nm)',Sim['nm'],value=Sim['nm'][0],key='plane',help='Planes that passed every registered check: %s nm.'%', '.join('%.1f'%v for v in valid));ki=Sim['nm'].index(nm)
                f=fig_sim(Sim,ki);st.pyplot(f,alt='Recovered against imposed displacement: whole-column shifts follow the ideal line and Ti-only shifts fall below it');plt.close(f)
                if nm not in valid:st.caption('This thickness did not pass every registered check. Read it as context.')
            else:st.info('Saved simulation results not found.')
        with Rr:
            st.subheader('The peak follows the column, not the atom');st.markdown('When Ti and O move together the readout returns the imposed shift within 1.3%. When Ti moves and the oxygen in its column stays, it returns 0.61 to 0.84 of the shift at the validated thicknesses. When O moves against Ti it returns less still, 0.32 to 0.68. The bias is there before any enhancement.')
            c1,c2=st.columns(2);app=c1.number_input('Apparent column shift (pm)',-100.0,100.0,10.0,1.0,key='apparent',help='Signed. A negative shift gives a negative range of the same size.');oxy=c2.selectbox('Oxygen in the column',OXYGEN,index=1,key='oxygen',help='With oxygen unknown no bound is given: an oxygen-only shift of 10 pm reads as 2 to 4 pm with no Ti shift. Moves opposite was added after the results were read and rests on one simulated case, O moved 10 pm against a 10 pm Ti shift, so it answers only when the range contains 10 pm.')
            c3,c4=st.columns(2);th=c3.slider('Thickness range (nm)',3.1,25.0,(3.1,6.2),0.1,key='range',help='Every simulated plane inside the range must have passed its checks: 3.1, 6.2 and 18.7 nm did.');foc=c4.selectbox('Focus',FOCUS,key='focus',format_func=FOCUS_LABEL.get,help='The gains were simulated with the probe focused on the entrance surface. A defocus series at 3.1 nm, added afterwards, shows the Ti-only gain changing from 0.58 at −4 nm to 0.89 at +4 nm and 1.18 at +8 nm.')
            bb=bound(app,th,oxy,foc)
            if bb['status']!='calibrated':st.info('No bound: %s.'%bb['reason'],title='Not calibrated here',icon=':material/block:')
            else:
                m1,m2=st.columns(2);m1.metric('Gain interval','%.2f – %.2f'%tuple(bb['gain']),border=True);m2.metric('True Ti shift (pm)','%+.1f to %+.1f'%tuple(bb['true_pm_signed']),border=True)
                if bb.get('partly_outside_simulated'):st.warning('Part of this range lies outside the simulated Ti shifts of 5 to 20 pm. The gain was not measured there, so read it as an extrapolation.',title='Outside the simulated range',icon=':material/warning:')
                st.caption('From planes at %s nm. Focus: %s. A bound under this model, not a correction to apply to an experiment.'%(', '.join('%.1f'%v for v in bb['planes_nm']),bb['focus']))
                if bb.get('assumes'):st.caption('Assumes '+bb['assumes']+'.')
    with tabs[4]:
        st.subheader('What the studies behind this tool found')
        st.markdown("""- **The cutoff equivalence holds.** Filtering first is the starter at another cutoff: about 0.22 on the ten experimental frames, 0.20 on synthetic images and 0.30 on the Wei images. One nominal cutoff means a different operating point on each dataset.
- **A rule built on it did not hold.** Spacings missing at 0.25 that return when filtering first were reference spacings 36% of the time on synthetic images and 15 times in 18 on the ten frames, below the 90% set in advance. So this tool marks them and does not recover them.
- **Coverage loss depends on the fixed cutoff.** On the ten frames, at the same cutoff, the smoothed pipeline measures 0.0 to 0.8 points fewer reference spacings than raw up to 0.20, then 5.3 points fewer at 0.25 and 9.1 at 0.30. The archived count, 32 of 482 lost, stands for the starter as shipped.
- **The learned warning score is left out.** It caught 94% of synthetic failures with 69% false alarms and warned on every candidate on the ten frames.""")
        st.subheader('What this tool does not do')
        st.markdown("""- It does not say which cutoff is right. The label-based sweep covers ten frames from one dataset and was added after the first results were read.
- It does not detect a spacing that is kept but displaced.
- Its displacement bound comes from simulation of one material and one set of optics, and it depends on focus. Away from zero defocus it answers at 3.1 nm only, and with focus unknown it gives none.
- It does not test whether an image shows atomic columns. The finder returns peaks and spacings for pure noise too, so load only frames you already believe are lattice images.
- On experimental images it reports agreement with fitted references, not absolute accuracy.
- Outside the ensemble tab it uses the starter finder only, unchanged.""")
        st.caption('Evidence: rule-118, evidence-118 and physics-118 in the Same Sites repository. Experimental frames adapt ParticleLocSeg images, CC BY 4.0.')
    with tabs[5]:
        st.subheader('A voting ensemble of denoising networks')
        st.caption('Five small networks denoise the image, the starter finder runs on the mean of their outputs, and a column is kept only if every network shows a peak there. The finder settings in the sidebar apply to the starter panel only.')
        if not np.ptp(x)>0:st.warning('This image is constant, so there is nothing for the networks to detect.',icon=':material/search_off:')
        elif not torch_ok:st.info('This tab needs PyTorch, which is not installed in this environment. Install it with `pip install torch` and restart the app. The other tabs do not need it.',title='PyTorch not found',icon=':material/extension_off:')
        else:
            which=st.segmented_control('Weights',('First ensemble','Retrained'),default='First ensemble',required=True,key='weights',help='First ensemble: trained on synthetic images with columns 8 to 14 px apart. Retrained: the same scenes resampled over a wider range of column spacings.')
            try:
                with st.spinner('Running five networks'):exy,ehm,elow=cached_ens(x,which=='Retrained')
            except Exception as err:st.error(str(err),title='The ensemble could not run on this image')
            else:
                start=sw['smoothed'][cut];a,b,c,d=st.columns(4);a.metric('Starter sites',len(start),border=True,help='Gaussian width and cutoff from the sidebar.');b.metric('Ensemble sites',len(exy),delta='%+d vs starter'%(len(exy)-len(start)),delta_color='off',border=True)
                if xy is not None:
                    ms,ne,xs=measurable(start,xy);me,_,xe=measurable(exy,xy);c.metric('Starter spacings','%d of %d'%(ms,ne),border=True,help='Reference spacings with both ends matched to a fitted reference position within 2 px. %d extra detections.'%xs);d.metric('Ensemble spacings','%d of %d'%(me,ne),delta='%+d vs starter'%(me-ms),border=True,help='Reference spacings with both ends matched. Agreement with fitted references, not absolute accuracy. %d extra detections.'%xe)
                f=fig_ensemble(x,sigma,cut,start,exy);st.pyplot(f,alt='The image after the starter smoothing with its detections, and the raw image with the detections of the ensemble');plt.close(f)
                bb=io.StringIO();w=csv.writer(bb);_=w.writerow(['x_px','y_px','mean_height','weakest_member_height']+(['x_pm','y_pm'] if pix else []));
                for p,h,l in zip(exy,ehm,elow):_=w.writerow(['%.4f'%v for v in (p[0],p[1],h,l)]+(['%.2f'%(p[0]*pix),'%.2f'%(p[1]*pix)] if pix else []))
                st.download_button('Download the %d ensemble columns (CSV)'%len(exy),bb.getvalue(),file_name='ensemble-%s.csv'%Path(name).stem,mime='text/csv',icon=':material/download:')
                st.caption('Limits. On 85 held-out repeated-scan frames both sets of weights measured more lattice spacings than the starter. On a third data set with wider column spacings the first ensemble measured fewer than the starter, and on closely spaced synthetic columns the retrained one did. Neither is best everywhere and no rule for choosing between them has been tested. The networks were trained on synthetic images, so check the detections against your image. Evidence: ensemble-118 and wide-118 in the Same Sites repository.')
def selftest():
    F=saved_frames();tot=dict(raw=0,sm=0,m25=0,m20=0,E=0);teq=[]
    for name,x,xy in F:
        sw=sweep(x,1.0);tot['raw']+=len(sw['raw'][0.25]);tot['sm']+=len(sw['smoothed'][0.25]);R=against_reference(sw,xy);g={(r['arm'],r['cutoff']):r for r in R}
        tot['m25']+=g[('smoothed',0.25)]['measurable'];tot['m20']+=g[('smoothed',0.20)]['measurable'];tot['E']+=g[('raw',0.25)]['reference_spacings'];teq.append(equivalent_cutoff(x,1.0,0.25))
        f=find(gaussian_filter(x,1.0),0.,0.25);p=find(x,1.0,teq[-1]);assert p.shape==f.shape and np.abs(p-f).max()<1e-9,name
        raw,sp=spacings(sw,0.25);assert len(curve(sw,0.25))==len(GRID) and all(r['state'] in STATE for r in sp);to_csv(sp)
    assert (tot['raw'],tot['sm'],tot['m25'],tot['E'])==(733,702,455,514),tot;assert tot['m20']==489,tot;assert abs(np.median(teq)-0.222)<0.002,np.median(teq)
    x=F[3][1];sw=sweep(x,1.0);raw,sp=spacings(sw,0.25);plt.close(fig_image(x,1.0,0.25,sw,raw,sp));plt.close(fig_curve(curve(sw,0.25),0.25,teq[3]));plt.close(fig_reference(against_reference(sw,F[3][2]),0.25))
    cal=lambda *a:bound(*a)['status']=='calibrated'
    assert cal(8.,(3.1,6.2),'stays') and cal(8.,(18.7,18.8),'stays') and not cal(8.,(3.1,18.7),'stays') and 'failed a gate' in bound(8.,(3.1,18.7),'stays')['reason']
    assert all(bound(8.,(3.1,6.2),'stays')[k]==TOOL.bias_bound(8.,(3.1,6.2),oxygen='stays')[k] for k in('gain','true_pm','planes_nm'))
    assert not cal(8.,(3.1,6.2),'unknown') and not cal(8.,(9.,16.),'stays') and not cal(500.,(3.1,6.2),'stays') and cal(3.5,(6.2,6.3),'moves opposite')
    assert bound(3.5,(3.1,6.2),'stays')['partly_outside_simulated'] and not bound(10.,(3.1,3.2),'follows')['partly_outside_simulated']
    n=bound(-8.,(3.1,6.2),'stays');p=bound(8.,(3.1,6.2),'stays');assert n['sign']==-1 and n['true_pm']==p['true_pm'] and n['true_pm_signed']==(-p['true_pm'][1],-p['true_pm'][0]),n
    z=bound(8.,(3.1,3.2),'stays');w=bound(8.,(3.1,3.2),'stays','within 4 nm');assert w['gain'][0]<z['gain'][0] and z['gain'][1]<=w['gain'][1]<1 and 'zero defocus' in z['focus'],(z,w)
    assert not cal(8.,(3.1,3.2),'stays','unknown') and not cal(8.,(3.1,6.2),'stays','within 4 nm') and not cal(3.5,(3.1,3.2),'moves opposite','within 4 nm')
    for bad in((float('nan'),'stays','zero'),(float('inf'),'stays','zero'),(10.,'opposed','zero'),(10.,'stays','sharp')):
        try:bound(bad[0],(3.1,6.2),bad[1],bad[2]);raise AssertionError(bad)
        except ValueError:pass
    for shape in((20,128,128),(128,128,7)):
        try:read_upload('s.npy',(lambda b:(np.save(b,np.zeros(shape)),b.getvalue())[1])(io.BytesIO()));raise AssertionError(shape)
        except ValueError:pass
    assert read_upload('c.npy',(lambda b:(np.save(b,np.dstack([x,x,x,x])),b.getvalue())[1])(io.BytesIO())).shape==x.shape
    from PIL import Image
    for ext,mode in(('png','L'),('tif','F'),('png','RGB')):
        bb=io.BytesIO();im=Image.fromarray((255*(x-x.min())/np.ptp(x)).astype(np.uint8)).convert(mode);im.save(bb,format='PNG' if ext=='png' else 'TIFF');y=read_upload('a.'+ext,bb.getvalue());assert y.shape==x.shape and y.ndim==2,(ext,mode,y.shape)
    S0=summary(sw,0.25);assert S0['total']==len(sp) and sum(S0['n'].values())==len(sp) and (S0['needed'] is None or S0['needed']<0.25);u=with_units(sp,15.0);assert 'raw_pm' in u[0] and 'raw_pm' not in with_units(sp,None)[0]
    f=fig_three(x,1.0,0.25,sw,raw,sp);assert png(f)[:4]==b'\x89PNG';plt.close(f);P=load_json(ROOT/'rule-118'/'posthoc.json');plt.close(fig_pooled(P['experimental']['sweep']));Sim=load_json(ROOT/'evidence-118'/'simulation.json');[plt.close(fig_sim(Sim,k)) for k in range(len(Sim['nm']))]
    z=np.zeros((64,64));sz=sweep(z,1.0);assert summary(sz,0.25)['total']==0 and len(curve(sz,0.25))==len(GRID);read_upload('a.npy',(lambda b:(np.save(b,x),b.getvalue())[1])(io.BytesIO()))
    assert sum(measurable(find(x,1.,0.25),xy)[0] for _,x,xy in F)==455
    ens=''
    if has_torch():
        tot=[sum(measurable(ensemble(x,w)[0],xy)[0] for _,x,xy in F) for w in(False,True)];assert tot==[508,506],tot;ens=', ensemble %d and %d of 514'%tuple(tot)
    print('selftest passed: 733 raw and 702 smoothed sites, 455 of 514 measurable at 0.25 and 489 at 0.20, median equivalent cutoff %.3f, frame 4 states %s'%(np.median(teq),{k:sum(r['state']==k for r in sp) for k in STATE})+ens)
if __name__=='__main__':
    if '--selftest' in sys.argv:selftest()
    else:main()
