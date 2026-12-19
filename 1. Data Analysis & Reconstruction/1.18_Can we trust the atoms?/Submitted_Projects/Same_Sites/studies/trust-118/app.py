"""Same Sites · which spacings survive enhancement? A retrospective audit tool.
Run:   streamlit run app.py          Check without Streamlit:   python -E -B app.py --selftest
Offline and CPU only. Reads saved frames, saved simulations and saved results from this repository."""
import sys,json,io
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;PHYS=ROOT/'physics-118';INP=ROOT/'identity'/'inputs'/'experimental'
sys.path[:0]=[str(HERE),str(PHYS)]
import trust118 as T
import tool118 as TOOL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COL={'Trust measurement':'#1a7f37','Re-acquire / adjust denoising':'#d98200','Reject column pair':'#c62828'}
SEEDS=(118001,118002,118003,118004);NM=[round(3.124*k,1) for k in range(1,9)]
SCENES={'No displacement':'null','Ti moves 10 pm, O stays':'Ti+10','Ti moves 20 pm, O stays':'Ti+20','Ti moves 5 pm, O stays':'Ti+5','O moves 10 pm, Ti stays':'O+10',
        'Ti and O move 10 pm together':'joint+10','Ti and O move 10 pm in opposite directions':'opp+10'}
TRUE={'null':0,'Ti+10':10,'Ti+20':20,'Ti+5':5,'O+10':0,'joint+10':10,'opp+10':10}   # imposed Ti shift, pm
OXY={'null':'unknown','Ti+10':'stays','Ti+20':'stays','Ti+5':'stays','O+10':'unknown','joint+10':'follows','opp+10':'unknown'}
def get(p):return json.loads(Path(p).read_text()) if Path(p).exists() else None
def saved_frames():
    with np.load(INP/'images.npz',allow_pickle=False) as v:im={k:v[k] for k in v.files}
    idx=get(INP/'index.json');out=[]
    for i,shape in enumerate(im['shape']):
        nm=idx[i].get('nm');out.append((idx[i]['image_id'],im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float),float(nm)*1000 if nm not in(None,'') else None))
    return out
def sim_tile(scene,plane,thermal):
    if not thermal:return np.load(PHYS/'static'/(scene+'.npz'))['planes'][plane]
    fs=[PHYS/'thermal'/('%s-%d-4.npz'%(scene,s)) for s in SEEDS]
    return np.mean([np.load(f)['planes'][plane] for f in fs],0) if all(f.exists() for f in fs) else None
def sim_image(tile):
    """the 160 x 160 image at 15.625 pm per pixel that the archived readout sees"""
    import analyze118 as an
    y,x=np.indices((160,160));u,v=(x-79.5)*an.PIX/an.a,(y-79.5)*an.PIX/an.a;im=an.fourier(tile,u,v);return np.maximum(0.,im)/im.max()
def sim_shift(tile):
    import analyze118 as an
    return float(an.disp(tile,0)[:,0].mean())
def read_upload(name,data):
    if name.lower().endswith('.npy'):a=np.load(io.BytesIO(data),allow_pickle=False)
    else:
        from PIL import Image
        a=np.asarray(Image.open(io.BytesIO(data)).convert('F'))
    a=np.asarray(a,float);a=a.mean(-1) if a.ndim==3 else a
    if a.ndim!=2 or not np.isfinite(a).all() or min(a.shape)<16:raise ValueError('Expected one finite 2D image at least 16 pixels wide')
    return a
FOCUS_LABEL={'zero':'At zero defocus','within 4 nm':'Within ±4 nm of it','unknown':'Unknown or further out'}
def analyse(image,pixel_pm,threshold,physics=None):return TOOL.decide(image,pixel_pm=pixel_pm,threshold=threshold,physics=physics)
def fig_images(image,res,enhance):
    det=T.detect(image);fig,ax=plt.subplots(1,2 if enhance else 1,figsize=(11 if enhance else 5.5,5.5),squeeze=False);ax=ax[0]
    ax[0].imshow(image,cmap='gray');raw=np.array(res['raw']).reshape(-1,2);ax[0].scatter(raw[:,0],raw[:,1],s=6,c='#4aa3ff');ax[0].set_title('Original · %d sites'%len(raw))
    if enhance:
        ax[1].imshow(det['enh_map'],cmap='gray');enh=np.array(res['enhanced']).reshape(-1,2)
        for p in res['pairs']:
            i,j=p['pair'];ax[1].plot(raw[[i,j],0],raw[[i,j],1],color=COL[p['decision']],lw=1.1 if p['source']=='enhanced' else 2.2)
        ax[1].scatter(enh[:,0],enh[:,1],s=5,c='white',alpha=.6);ax[1].set_title('Enhanced · %d sites · spacings coloured by decision'%len(enh))
        for d,c in COL.items():ax[1].plot([],[],color=c,lw=2,label='%s (%d)'%(TOOL.LABELS[d],res['counts'][d]))
        ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.02),frameon=False,fontsize=8)
    for a_ in ax:a_.set_xticks([]);a_.set_yticks([])
    fig.tight_layout();return fig
def fig_gain(R,lo_t=None,hi_t=None):
    fig,ax=plt.subplots(figsize=(7.5,3.8));g=R['gains'];nm=np.array(R['nm'])
    for k,c,lab in(('Ti10','#c62828','Ti only, 10 pm'),('joint10','#1a7f37','Ti and O together, 10 pm'),('O10','#4a6fa5','O only, 10 pm')):
        m,lo,hi=(np.array(g[k][x]) for x in('mean','lo','hi'));ax.fill_between(nm,lo,hi,color=c,alpha=.25,lw=0);ax.plot(nm,m,'o-',color=c,ms=4,label=lab+' · thermal')
        ax.plot(nm,g[k]['static'],':',color=c,lw=1.2,label=lab+' · static')
    for t,v in zip(nm,(get(PHYS/'calibration.json') or {}).get('valid',R['valid_as_registered'])):
        if not v:ax.axvspan(t-1.56,t+1.56,color='0.85',lw=0,zorder=0)
    if lo_t is not None:ax.axvline(lo_t,color='k',lw=.8,ls='--');ax.axvline(hi_t,color='k',lw=.8,ls='--')
    ax.axhline(1,color='0.4',lw=.8);ax.axhline(.9,color='0.6',lw=.6,ls=':');ax.set_xlabel('Thickness (nm)');ax.set_ylabel('Recovered / imposed shift');ax.set_ylim(0,1.25)
    ax.legend(fontsize=7,ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.0));fig.tight_layout();return fig
def pair_rows(res):
    return [dict(pair='%d–%d'%tuple(p['pair']),decision=TOOL.LABELS[p['decision']],spacing_px=None if p['value_px'] is None else round(p['value_px'],3),
                 spacing_pm=None if p.get('value_pm') is None else round(p['value_pm'],1),source=p['source'] or '',reason=p['reason'],score=round(p['score'],2),
                 confidence=round(p['signals']['confidence'],3),cutoff_margin=round(p['signals']['margin'],3),neighbour_disagreement=round(p['signals']['disagreement'],3)) for p in res['pairs']]
def baseline_rows():
    R=get(HERE/'results.json');P=get(HERE/'posthoc.json');out=[]
    if not R:return out,None
    for tag,key in(('Held-out simulated parents (primary)','synthetic (primary, held out)'),('Wei, experimental labels','wei (transfer)'),('Sm-BFO','bfo (transfer)')):
        rows=R['cohorts'][key]['rows']
        for n in('method','confidence','count difference','neighbour disagreement','cutoff margin','shuffle'):
            r=rows[n];fair=P.get(key.split(' ')[0],{}).get(n) if P and n not in('method','shuffle') else None
            out.append({'cohort':tag,'ranking':n,'real per 100 calls':'%.2f'%r['per_parent'],'method minus':'' if n=='method' else '%+.2f [%+.2f, %+.2f]'%(r['method_minus'],r['lo'],r['hi']),
                        'passes rule':'' if n in('method','shuffle') else ('yes' if r['method_better'] and (not fair or fair['method_better']) else 'no'),'best sign (post hoc)':'' if not fair else '%.2f'%fair['score']})
    return out,R['superior_to_all_four']
def main():
    import streamlit as st
    st.set_page_config(page_title='Same Sites · trust check',layout='wide')
    st.title('Which spacings survive enhancement?')
    st.caption('A retrospective audit tool. Reference-blind decisions per column pair, and a model bound for Ti–O column shifts in SrTiO₃. Research prototype on saved data. It does not control a microscope.')
    st.warning(TOOL.CAVEAT)
    sb=st.sidebar;src=sb.radio('Image',['Saved experimental frame','Simulated SrTiO₃ scene','Upload'])
    m=TOOL.model();sim=None;pixel_pm=None;image=None
    if src=='Saved experimental frame':
        fr=saved_frames();k=sb.selectbox('Frame',range(len(fr)),format_func=lambda i:fr[i][0]);_,image,pixel_pm=fr[k]
    elif src=='Simulated SrTiO₃ scene':
        lab=sb.selectbox('Scene',list(SCENES));thermal=sb.toggle('Thermal motion (frozen phonons)',True);plane=sb.select_slider('Simulated thickness (nm)',options=list(range(8)),value=0,format_func=lambda i:'%.1f'%NM[i])
        tile=sim_tile(SCENES[lab],plane,thermal);has=tile is not None
        if not has:st.warning('Thermal render not on disk for this scene. Showing the static one.');tile=sim_tile(SCENES[lab],plane,False)
        image=sim_image(tile);pixel_pm=15.625;sim=dict(scene=SCENES[lab],nm=NM[plane],shift=sim_shift(tile),thermal=thermal and has)
    else:
        up=sb.file_uploader('HAADF-STEM image (.npy, .png, .tif)',type=['npy','png','tif','tiff','jpg']);px=sb.number_input('Pixel size (pm), 0 if unknown',0.0,1000.0,0.0);pixel_pm=px or None
        if up is None:st.info('Upload an image, or pick a saved frame.');return
        try:image=read_upload(up.name,up.getvalue())
        except Exception as e:st.error(str(e));return
    enhance=sb.toggle('Enhancement (Gaussian, σ = 1 px)',True)
    thr=sb.slider('Score threshold',-6.0,4.0,float(round(m['threshold'],2)),0.05,help='A dropped column is called real when its score is at or above this value. The default is the median score of the fitting set.')
    sb.divider();phys=None;t=(NM[0],NM[-1])
    if sb.toggle('I measured a Ti–O column shift',bool(sim and sim['thermal']),help='SrTiO₃-type column down [001], 200 kV, 22 mrad, 60–110 mrad, read with the archived Gaussian fit at 15.625 pm per pixel. The bound applies to that shift. The spacings above are not corrected.'):
        t=sb.select_slider('Thickness range (nm)',options=NM,value=(sim['nm'],sim['nm']) if sim else (NM[0],NM[1]))
        keys=['unknown','stays','follows','opposite'];ox=sb.selectbox('What does oxygen do?',keys,index=keys.index(OXY[sim['scene']]) if sim else 0,format_func=dict(unknown='Unknown',stays='Stays in place',follows='Moves with the cation',opposite='Moves against the cation').get)
        app=sb.number_input('Apparent shift (pm)',-100.0,100.0,float(round(sim['shift'],2)) if sim else 5.0,0.5)
        fo=sb.selectbox('Focus',list(TOOL.FOCUS),index=0 if sim else 2,format_func=FOCUS_LABEL.get,help='The gains were simulated with the probe focused on the entrance surface. A defocus series at 3.1 nm shows the Ti-only gain changing from 0.58 at −4 nm to 0.89 at +4 nm and 1.18 at +8 nm.')
        phys=dict(thickness_nm=t,oxygen=ox,apparent_pm=app,focus=fo)
    res=analyse(image,pixel_pm,thr,phys);st.pyplot(fig_images(image,res,enhance),width='stretch')
    if enhance:
        c=st.columns(3)
        for col,(d,n) in zip(c,res['counts'].items()):col.metric(TOOL.LABELS[d],n)
        rows=pair_rows(res);only=st.toggle('Show only spacings that enhancement changed',True)
        st.dataframe([r for r in rows if r['source']!='enhanced'] if only else rows,width='stretch',hide_index=True)
    else:st.write('Enhancement is off. %d raw nearest-neighbour spacings, none checked.'%len(res['pairs']))
    st.header('How far can a Ti–O column shift be trusted?')
    R=get(PHYS/'results.json')
    if R is None:st.info('The thermal study has no results file yet.')
    else:
        bb=res['bias_bound']
        if bb is None:st.info('Switch on “I measured a Ti–O column shift” in the sidebar to get a bound.')
        elif bb['status']!='calibrated':st.warning('Uncalibrated: %s.'%bb['reason'])
        else:
            st.success('Apply bias bound. Gain %.2f to %.2f at %s nm. An apparent %+.1f pm corresponds to a true Ti shift of %+.1f to %+.1f pm in this model.'%(*bb['gain'],', '.join(map(str,bb['planes_nm'])),phys['apparent_pm'],*bb['true_pm_signed']))
            st.caption('Focus: '+bb['focus']+'.')
            if bb.get('assumes'):st.caption('Assumes '+bb['assumes']+'.')
            if bb.get('partly_outside_simulated'):st.warning('Part of this range lies outside the simulated 5 to 20 pm and is an extrapolation.')
        if sim:st.write('This scene: imposed Ti shift %d pm, read %.2f pm at %.1f nm%s'%(TRUE[sim['scene']],sim['shift'],sim['nm'],'.' if sim['thermal'] else '. A static lattice is not the calibrated model.'))
        st.pyplot(fig_gain(R,*t),width='stretch');st.caption('Multislice with thermal motion, four seed blocks. Bands are 95% intervals across blocks. Dotted lines are the static lattice. Grey thicknesses failed a gate and give no bound. A model bound, not a measured correction.')
    st.header('Does the ranking beat simple checks?')
    rows,sup=baseline_rows()
    if rows:
        st.write('**%s**'%('The method passed the registered rule against all four baselines.' if sup else 'No. The method did not beat every baseline by the registered margin, so no superiority is claimed.'))
        st.dataframe(rows,width='stretch',hide_index=True)
        st.caption('Real spacings per 100 calls at a fixed budget, averaged over parents. Rule: at least 3 points better with the 95% interval above zero. Exploratory: every cohort had been scored in earlier studies. The table scores the registered model; the app runs the post hoc refit.')
def selftest():
    fr=saved_frames();assert len(fr)==10;m=TOOL.model();tot=0
    for name,im,px in fr[:3]:
        r=analyse(im,px,m['threshold']);tot+=len(r['pairs']);assert sum(r['counts'].values())==len(r['pairs']);rows=pair_rows(r);assert len(rows)==len(r['pairs'])
        for e in(True,False):f=fig_images(im,r,e);b=io.BytesIO();f.savefig(b,format='png');plt.close(f);assert b.tell()>10000
    assert analyse(fr[0][1],None,99.)['counts']['Re-acquire / adjust denoising']==0
    t=sim_tile('Ti+10',0,False);im=sim_image(t);assert im.shape==(160,160);s=sim_shift(t);r=analyse(im,15.625,m['threshold'])
    print('static Ti+10 at 3.1 nm reads %.2f pm; tool decisions %s'%(s,r['counts']))
    assert read_upload('x.npy',(lambda b:(np.save(b,fr[0][1]),b.getvalue())[1])(io.BytesIO())).shape==fr[0][1].shape
    R=get(PHYS/'results.json')
    if R:
        f=fig_gain(R,3.1,6.2);f.savefig(io.BytesIO(),format='png');plt.close(f);print('bound for 6 pm at 3.1 nm, oxygen stays:',TOOL.bias_bound(6,3.1,oxygen='stays'))
        z=TOOL.bias_bound(6,3.1,oxygen='stays');w=TOOL.bias_bound(6,3.1,oxygen='stays',focus='within 4 nm');assert w['gain'][0]<=z['gain'][0] and w['gain'][1]>=z['gain'][1] and w['gain'][1]<1,(z,w)
        assert TOOL.bias_bound(6,3.1,oxygen='stays',focus='unknown')['status']=='uncalibrated' and TOOL.bias_bound(6,6.2,oxygen='stays',focus='within 4 nm')['status']=='uncalibrated'
        assert analyse(im,15.625,m['threshold'],dict(thickness_nm=(3.1,3.1),oxygen='stays',apparent_pm=6.,focus='unknown'))['shift_decision']=='Uncalibrated';print('focus guards behave as documented:',w['gain'])
    rows,sup=baseline_rows();assert rows and sup in(True,False);print('selftest passed: %d pairs over three frames; superiority claimed: %s'%(tot,sup))
if __name__=='__main__':
    if '--selftest' in sys.argv:selftest()
    else:main()
