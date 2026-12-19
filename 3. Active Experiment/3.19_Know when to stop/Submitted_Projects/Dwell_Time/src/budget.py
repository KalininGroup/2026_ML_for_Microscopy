"""Phase-resolved error budget + phase separability, cheap BSE image, 1024 centre crop.
Prediction: Otsu dark class after 0.45 um Gaussian blur (the dominant fold choice). Labels are used only for analysis."""
import numpy as np, pandas as pd, cv2
from PIL import Image
from skimage.filters import threshold_otsu
R='../michack3-reliable-sem/data/raw'; D='extra/dev'
meta=pd.read_excel(f'{R}/Metadata_All_Samples.xlsx')
PAL={(0,0,255):'austenite',(0,255,255):'fresh_martensite',(255,0,255):'CARBIDE',(135,100,65):'temp_mart+SC',(0,255,0):'sec_carbide',(255,255,0):'temp_mart',(247,148,29):'retained_austenite'}
PX={'Detail':0.0192308,'Overview':0.104167}
m=meta[(meta.Detector=='BSE')&(~meta.SEM.str.startswith('Helios G4'))]
rows=[]
for _,r in m.iterrows():
    fid=int(r['File Name']); base=R if (r.SEM=='Helios NanoLab' and r.Voltage==10000) else D
    try:
        im=np.asarray(Image.open(f'{base}/Images/{fid}.png').convert('L')).astype(np.float32)
        mk=np.asarray(Image.open(f'{base}/Masks/{fid}_Mask.png').convert('RGB'))
    except FileNotFoundError: continue
    h,w=im.shape; s=min(1024,h,w); t,l=(h-s)//2,(w-s)//2; im=im[t:t+s,l:l+s]; mk=mk[t:t+s,l:l+s]
    lo,hi=np.percentile(im,[1,99]); im=np.clip((im-lo)/(hi-lo+1e-6),0,1)
    sm=cv2.GaussianBlur(im,(0,0),0.45/PX[r.Kind]); pred=sm<threshold_otsu(sm)
    packed=(mk[...,0].astype(int)<<16)|(mk[...,1].astype(int)<<8)|mk[...,2]
    N=pred.size; rec=dict(sem=r.SEM.split()[0],kV=r.Voltage//1000,dwell=r['Dwell Time cat'],sample=r.Sample,region=f"{r.Sample}_{r.Kind}_{r.Etching}")
    carb=packed==((255<<16)|255)
    rec['FN_carbide']=100*(carb&~pred).sum()/N
    for c,n in PAL.items():
        if n=='CARBIDE': continue
        sel=packed==((c[0]<<16)|(c[1]<<8)|c[2])
        rec[f'FP_{n}']=100*(sel&pred).sum()/N
    rec['signed']=100*(pred.sum()-carb.sum())/N; rec['Eseg']=100*((pred&~carb).sum()+(carb&~pred).sum())/N
    # separability carbide vs retained austenite (and vs all non-carbide) on the blurred image
    ra=packed==((247<<16)|(148<<8)|29)
    def sep(a,b):
        if a.sum()<500 or b.sum()<500: return np.nan,np.nan
        x,y=sm[a],sm[b]; d=abs(x.mean()-y.mean())/np.sqrt((x.var()+y.var())/2)
        bins=np.linspace(0,1,101); p,_=np.histogram(x,bins,density=True); q,_=np.histogram(y,bins,density=True)
        return d, float(np.minimum(p,q).sum()*0.01)
    rec['D_C_RA'],rec['O_C_RA']=sep(carb,ra); rec['D_C_rest'],rec['O_C_rest']=sep(carb,~carb)
    rows.append(rec)
df=pd.DataFrame(rows); df.to_csv('budget.csv',index=False)
fp=[c for c in df.columns if c.startswith('FP_')]
pd.set_option('display.width',250)
print("Mean phase-resolved error budget (percent of image area), cheap image only:")
g=df[df.dwell=='low'].groupby(['sample','kV'])[['signed','Eseg','FN_carbide']+fp].mean().round(1)
print(g.loc[:, (g!=0).any()].to_string())
print("\nSeparability, carbide vs retained austenite (quenched 0h specimen), low dwell:")
print(df[(df.sample=='Q980_0h_WC')&(df.dwell=='low')].groupby('kV')[['D_C_RA','O_C_RA']].agg(['median','min','max']).round(2).to_string())
print("\nSeparability, carbide vs everything else, by kV and dwell (all specimens):")
print(df.groupby(['kV','dwell'])[['D_C_rest','O_C_rest']].median().round(2).to_string())
print("\nPaired dwell effect (same instrument/region/kV): median |signed| low vs high")
p=df.pivot_table(index=['sem','region','kV'],columns='dwell',values='signed').dropna()
for v in (5,10,20):
    q=p.xs(v,level='kV'); print(f"  {v} kV: low {q['low'].abs().median():.1f}  high {q['high'].abs().median():.1f}  (n={len(q)})")
p2=df[df.dwell=='low'].pivot_table(index=['sem','region'],columns='kV',values='signed').dropna()
print("Paired voltage effect (same instrument/region, low dwell): median |signed| 5/10/20 kV =",
      [round(p2[v].abs().median(),1) for v in (5,10,20)], f"(n={len(p2)})")
