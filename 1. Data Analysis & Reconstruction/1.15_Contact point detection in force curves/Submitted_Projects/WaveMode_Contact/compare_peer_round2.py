"""Compare the two frozen Round 2 pipelines using matching original waveform samples.
Run from the AFM workspace with the files under upload/, output/, Step35_results/.
No new detector parameters are fitted or selected.
"""
from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
OUT=Path('output');OUT.mkdir(exist_ok=True)
p=pd.read_csv('upload/peer_round2_predictions.csv')
m=pd.read_csv(OUT/'round2_private_selection_manifest.csv')
ann=pd.read_csv('upload/contact_annotations_round2_reviewed.csv')
hy=pd.read_csv(OUT/'Step36_hybrid_predictions.csv')
sg=pd.read_csv('Step35_results/Step35_curve_comparison.csv')
sg=sg[sg.Method=='SG21 maximum slope']
txt=Path('upload/AFM_contact_annotator_round2.html').read_text()
start=txt.index('const D=')+len('const D=')
D=json.loads(txt[start:txt.index(';\nconst $=',start)])
Z=dict(zip([r[0] for r in D['rows']],np.array(D['z'],float)))
F=dict(zip([r[0] for r in D['rows']],np.array(D['raw'],float)))
native=np.load('upload/peer_round2_native_approach.npz',allow_pickle=False)
prov=json.loads(Path('upload/model_provenance.json').read_text())
assert len(p)==len(m)==len(ann)==40 and p['Curve ID'].is_unique and set(p['Curve ID'])==set(ann['Curve ID'])==set(Z)
assert ann['Review set ID'].eq(D['key']).all() and ann['Annotation status'].eq('confident').all()
assert prov['model_sha256']=='2ef6f070f42626b5edf8f5db3fc573a80939376bfac1c89a80d60eaaf4c82e16'
r=p.merge(m,left_on='Curve ID',right_on='blind_id',validate='one_to_one').merge(ann,on='Curve ID',validate='one_to_one')
assert ((r['NHF filename']==r.filename)&(r.row==r.y_pixel)&(r.col==r.x_pixel)).all()
r['Available source']=r.source_state.eq('evaluated')
r['Peer scan role']=np.where(r.filename.isin(prov['training_filenames']),'Training measurement',np.where(r['Available source'],'Development measurement','Unavailable'))
assert r['Available source'].sum()==35
assert r.loc[r['Available source'],'native_topography_nm'].sub(r.loc[r['Available source'],'topography_nm']).abs().max()<1e-5
E,C,L='Earliest contact index','Most likely contact index','Latest contact index'
for k,field in [('Hans earliest nm',E),('Hans likely nm',C),('Hans latest nm',L)]:
    r[k]=[Z[rid][int(j)] for rid,j in zip(r['Curve ID'],r[field])]
records=[]
for _,row in r.iterrows():
    rid=row['Curve ID'];z=Z[rid];f=F[rid]
    result={'Curve ID':rid,'Native origin shift nm':np.nan,'Max aligned z discrepancy nm':np.nan,
            'Native-to-reconstructed force offset nN':np.nan,'Max aligned force discrepancy nN':np.nan,
            'Peer continuous index':np.nan,'Peer nearest index':np.nan,'Peer aligned nominal nm':np.nan}
    if row['Available source']:
        zn=native[rid+'_native_z_nm'];fn=native[rid+'_native_F_nN']
        assert len(zn)==len(fn)==row.native_points==306
        assert np.isfinite(zn).all() and np.isfinite(fn).all()
        direction=1 if zn[-1]>zn[0] else -1
        x=direction*(zn-zn[0]);shift=z[0]
        dz=np.max(np.abs(z[:len(zn)]-x-shift))
        delta=f[:len(fn)]-fn;fo=delta.mean();df=np.max(abs(delta-fo))
        assert dz<1e-5 and df<1e-5,(rid,dz,df)
        result.update({'Native origin shift nm':shift,'Max aligned z discrepancy nm':dz,
          'Native-to-reconstructed force offset nN':fo,'Max aligned force discrepancy nN':df})
        if row.status=='Accepted':
            v=row.contact_final_nm+shift
            # Invert the native-index displacement path, only if exactly one
            # crossing of the prediction exists among acquired approach samples.
            candidates=np.flatnonzero((z[:305]<=v)&(z[1:306]>v))
            assert len(candidates)==1,(rid,v,candidates)
            j=int(candidates[0]); i=j+(v-z[j])/(z[j+1]-z[j])
            result.update({'Peer continuous index':i,'Peer nearest index':int(np.rint(i)),'Peer aligned nominal nm':v})
        else:
            assert not np.isfinite(row.contact_final_nm)
    records.append(result)
r=r.merge(pd.DataFrame(records),on='Curve ID',validate='one_to_one')
r['Peer accepted']=r['Peer continuous index'].notna()
r['Peer continuous within']=r['Peer continuous index'].between(r[E],r[L])
r['Peer nearest within']=r['Peer nearest index'].between(r[E],r[L])
r['Peer signed error nm']=r['Peer aligned nominal nm']-r['Hans likely nm']
r['Peer absolute error nm']=r['Peer signed error nm'].abs()
for prefix,data in [('Hybrid',hy),('SG21',sg)]:
    fields={'Prediction continuous index':'continuous index','Prediction nearest index':'nearest index','Prediction continuous nm':'aligned nominal nm',
            'Within interval continuous':'continuous within','Within interval nearest':'nearest within','Signed error continuous nm':'signed error nm','Absolute error continuous nm':'absolute error nm'}
    r=r.merge(data[['Curve ID']+list(fields)].rename(columns={k:f'{prefix} {v}' for k,v in fields.items()}),on='Curve ID',validate='one_to_one')
r['Hybrid accepted']=r['Hybrid continuous index'].notna()
r['SG21 accepted']=r['SG21 continuous index'].notna()
r['Peer-Hybrid difference nm']=r['Peer aligned nominal nm']-r['Hybrid aligned nominal nm']
cols=['Curve ID','filename','row','col','subset','Peer scan role','Available source','source_state','source_error','native_points',
 'native_topography_nm','topography_nm','Native origin shift nm','Max aligned z discrepancy nm','Native-to-reconstructed force offset nN',
 'Max aligned force discrepancy nN',E,C,L,'Hans earliest nm','Hans likely nm','Hans latest nm','method','status','contact_final_nm']
for method in ['Peer','Hybrid','SG21']:
 cols += [method+' '+a for a in ['accepted','continuous index','nearest index','aligned nominal nm','continuous within','nearest within','signed error nm','absolute error nm']]
cols+=['Peer-Hybrid difference nm']
r[cols].to_csv(OUT/'peer_round2_aligned_comparison.csv',index=False,float_format='%.10g')

common=r[r['Available source']].copy();paired=common[common['Peer accepted']].copy()
assert len(common)==35 and len(paired)==34
groups=[('Common 35',common),('Random 24',common[common.subset=='Random validation']),('Challenge 11',common[common.subset!='Random validation']),('Paired 34',paired),('Peer training scans (29)',common[common['Peer scan role']=='Training measurement']),('Peer development scan (6)',common[common['Peer scan role']=='Development measurement'])]
rows=[]
for label,data in groups:
 for method in ['SG21','Peer','Hybrid']:
    error=data[f'{method} absolute error nm'];n=len(data)
    rows.append({'Group':label,'Method':method,'N available':n,'N accepted':int(data[f'{method} accepted'].sum()),
        'Continuous within':int(data[f'{method} continuous within'].sum()),'Nearest within':int(data[f'{method} nearest within'].sum()),
        'Continuous agreement %':100*data[f'{method} continuous within'].mean(),
        'Nearest agreement %':100*data[f'{method} nearest within'].mean(),
        'MAE on accepted predictions nm':error.mean(),'Median absolute error nm':error.median(),'Max absolute error nm':error.max()})
summary=pd.DataFrame(rows)
summary.to_csv(OUT/'peer_round2_head_to_head_summary.csv',index=False,float_format='%.9g')
print(summary.round(3).to_string(index=False))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
methods=['SG21','Peer','Hybrid'];names=['SG21 benchmark','Three-stage RF-assisted','Bounded-intersection hybrid']
colors=['#617f97','#c27a40','#167c71']
fig,axes=plt.subplots(2,2,figsize=(13.5,8.9),layout='constrained')
for ax,metric,title in [(axes[0,0],'Continuous within','A  Strict continuous-index agreement'),(axes[0,1],'Nearest within','B  Nearest-sample agreement')]:
 x=np.arange(3)
 for k,(method,co) in enumerate(zip(methods,colors)):
    tmp=summary[(summary.Method==method)&(summary.Group.isin(['Common 35','Random 24','Challenge 11']))]
    bars=ax.bar(x+(k-1)*.25,100*tmp[metric]/tmp['N available'],width=.23,color=co)
    for bar,num,den in zip(bars,tmp[metric],tmp['N available']):
       ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.6,f'{num}/{den}',ha='center',fontsize=8.5)
 ax.set(xticks=x,xticklabels=['Common 35','Random 24','Challenge 11'],ylim=(0,116),ylabel='Agreement with expert interval (%)',title=title)
 ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',alpha=.18)
axes[0,0].legend(handles=[Patch(fc=c,label=n) for c,n in zip(colors,names)],loc='upper center',frameon=False,ncol=2,fontsize=8.5)
ax=axes[1,0]
t=summary[summary.Group=='Paired 34'].set_index('Method').loc[methods];y=np.arange(3)
ax.barh(y,t['MAE on accepted predictions nm'],height=.50,color=colors)
ax.scatter(t['Max absolute error nm'],y,c='#343d4a',marker='D',s=35,zorder=3)
for k,(a,b) in enumerate(zip(t['MAE on accepted predictions nm'],t['Max absolute error nm'])):
    ax.text(a+.15,k,f'{a:.2f}',va='center',fontsize=9);ax.text(b+.18,k,f'{b:.2f}',va='center',fontsize=9)
ax.set(yticks=y,yticklabels=names,xlim=(0,12.2),xlabel='Absolute nominal displacement error (nm)',title='C  Error on the 34 paired numerical predictions')
ax.invert_yaxis();ax.grid(axis='x',alpha=.18)
ax.legend(handles=[Patch(fc='#617f97',label='Mean absolute error'),Line2D([0],[0],marker='D',color='#343d4a',lw=0,label='Maximum absolute error')],loc='upper center',bbox_to_anchor=(.55,-.12),frameon=False,ncol=2,fontsize=8.5)
ax=axes[1,1]
for group,marker,co in [('Random validation','o','#617f97'),('Challenge','^','#b07144')]:
    g=paired[paired.subset.eq(group) if group=='Random validation' else ~paired.subset.eq('Random validation')]
    ax.scatter(g['Peer absolute error nm'],g['Hybrid absolute error nm'],s=42,marker=marker,color=co,alpha=.83,edgecolor='white',linewidth=.4,label='Random' if group=='Random validation' else 'Challenge')
ax.plot([0,11],[0,11],ls='--',lw=1,color='#345766')
for rid in ['R2-009','R2-018','R2-025','R2-010']:
 row=paired[paired['Curve ID']==rid].iloc[0]
 dx,dy={'R2-009':(-45,7),'R2-018':(-42,-19),'R2-025':(-34,8),'R2-010':(-32,8)}[rid]
 ax.annotate(rid,(row['Peer absolute error nm'],row['Hybrid absolute error nm']),xytext=(dx,dy),textcoords='offset points',fontsize=8,arrowprops={'arrowstyle':'-','color':'#7c8b91','lw':.7})
ax.set(xlim=(-.3,11),ylim=(-.3,11),xlabel='Three-stage RF-assisted absolute error (nm)',ylabel='Bounded-intersection hybrid absolute error (nm)',title='D  Per-curve paired errors')
ax.grid(alpha=.15);ax.legend(frameon=False,loc='upper left')
fig.suptitle('Head-to-head contact detection | identical waveforms and expert annotations\n35 available curves; one unresolved three-stage result counts as an interval miss',fontsize=15,fontweight='bold')
fig.savefig(OUT/'peer_round2_head_to_head.png',dpi=185,bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(12.5,7.8),layout='constrained')
for ax,rid,title in zip(axs.flat,['R2-002','R2-018','R2-005','R2-009'],
      ['Three-stage strict hit; hybrid marginal miss','Hybrid strict hit; three-stage early miss','Three-stage unresolved; hybrid fallback at interval edge','Both methods predict too early']):
 row=common[common['Curve ID']==rid].iloc[0]
 f=F[rid];sf=savgol_filter(f,21,3);z=Z[rid]
 pred=[row['Hybrid continuous index'],row['Peer continuous index'],row[E],row[L]]
 lo=max(0,int(np.nanmin(pred))-16);hi=min(306,int(np.nanmax(pred))+17);x=np.arange(lo,hi+1)
 ax.plot(x,f[lo:hi+1],color='#acb6bb',lw=1,label='Original interaction')
 ax.plot(x,sf[lo:hi+1],color='#345b7b',lw=1.7,label='SG21 signal')
 ax.axvspan(row[E],row[L],color='#7eaaac',alpha=.24,label='Hans interval')
 ax.axvline(row[C],color='#435e62',ls='--',lw=1.4,label='Hans most likely')
 ax.axvline(row['Hybrid continuous index'],color='#167c71',lw=1.8,label='Bounded-intersection hybrid')
 if row['Peer accepted']:
    ax.axvline(row['Peer continuous index'],color='#c27a40',lw=1.8,label='Three-stage RF-assisted')
 else:ax.text(.02,.95,'Three-stage: unresolved',transform=ax.transAxes,va='top',color='#aa6541',fontsize=9,fontweight='bold')
 ax.set(xlabel='Original approach sample index',ylabel='Candidate interaction force (nN)',xlim=(lo,hi),title=f'{rid} | {title}')
 ax.title.set_fontsize(10.5);ax.grid(alpha=.17)
fig.suptitle('Complementary behavior on representative expert-annotated curves',fontweight='bold',fontsize=14)
fig.legend(handles=[Line2D([0],[0],color='#acb6bb',label='Original'),Line2D([0],[0],color='#345b7b',label='SG21 signal'),
 Patch(fc='#7eaaac',alpha=.24,label='Hans interval'),Line2D([0],[0],color='#435e62',ls='--',label='Hans most likely'),
 Line2D([0],[0],color='#167c71',label='Bounded-intersection hybrid'),Line2D([0],[0],color='#c27a40',label='Three-stage RF-assisted')],loc='outside lower center',ncol=3,frameon=False,fontsize=9)
fig.savefig(OUT/'peer_round2_representative_curves.png',dpi=185,bbox_inches='tight');plt.close(fig)
