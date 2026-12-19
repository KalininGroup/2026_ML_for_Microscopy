"""Two-page challenge summary, typeset directly from the numerical evidence."""
from .art import *
import argparse,textwrap
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
W,H=A4
L=33; R=W-L; M=R-L
for name,filename in FONT.items():
    pdfmetrics.registerFont(TTFont(name,str(TYPE/filename)))
def width(s,f,z):
    return pdfmetrics.stringWidth(s,f,z)
def txt(x,top,s,z=10,f='regular',color='text',side='l',mw=None,link=None):
    s=str(s)
    w=width(s,f,z)
    a=x-({'l':0,'r':1,'c':.5}[side])*w
    if a<L-1 or a+w>R+1 or (mw is not None and w>mw+.01):raise ValueError((s,w,mw,a,a+w))
    cv.setFillColor(HexColor(C(color)));cv.setFont(f,z)
    y=H-top-z*.81
    cv.drawString(a,y,s)
    if link:
        cv.linkURL(link,(a,y-z*.24,a+w,y+z*.87),relative=0,thickness=0)
        cv.setLineWidth(.36); cv.setStrokeColor(HexColor(C(color)));cv.line(a,y-1.6,a+w,y-1.6)
def wrap(s,z,f,w):
    out=[]
    for block in s.split('\n'):
        p=''
        for word in block.split(' '):
            q=(p+' '+word).strip()
            if p and width(q,f,z)>w:
                out.append(p);p=word
            else:p=q
        if p:out.append(p)
    return out
def para(x,t,w,s,z=10.4,ld=13.0,f='regular',c='text',n=10):
    ls=wrap(s,z,f,w)
    if len(ls)>n:raise ValueError((f'{len(ls)}/{n}',ls))
    for k,row in enumerate(ls):txt(x,t+k*ld,row,z,f,c,mw=w)
    return t+len(ls)*ld
def box(x,t,w,h,c):
    cv.setFillColor(HexColor(C(c)))
    cv.rect(x,H-t-h,w,h,fill=1,stroke=0)
def rule(t,x=L,w=M,c='line',h=.62):box(x,t,w,h,c)
def plate(name,x,t,w):
    cv.drawImage(str(FIG/(name+'.png')),x,H-t-w,w,w,mask='auto')
def tag(x,y,text,color='teal',side='l'):
    txt(x,y,text,8.05,'mono',color,side)
def heading(y,text):
    txt(L,y,text,17.4,'display','ink',mw=M);return y+23
def common(n,section):
    box(0,0,W,H,'white')
    box(0,0,W,5,'teal')
    tag(L,22,'ML FOR MICROSCOPY 3    /    CHALLENGE 1.18')
    tag(R,22,section,'teal','r');rule(39,c='teal',h=1.05)
    rule(804,c='ink',h=.7)
    txt(L,812,AUTHOR,9.3,'bold','ink',link='https://orcid.org/'+ORCID)
    txt(177,812,'Agnuxo1Lab',9.3,'regular','ink')
    txt(R,813,'17 DEC 2026     /     STUDY  '+HASH[:8]+'     /     '+str(n)+' OF 2',7.9,'mono','mute','r')
def metrics(t,ana):
    cols=[L+9,L+197,L+276,L+355,L+436,R-10]
    labels=['Ranking','Failures','False alerts','Pooled F1','Error (px)','CPU (ms)']
    box(L,t,M,20,'deep')
    for j,k in enumerate(labels):
        txt(cols[j],t+4.4,k,9.9,'bold','white','r' if j else 'l')
    for i,a in enumerate(ARMS):
        m=ana['methods'][a];r=m['at_50']
        v=t+20+19*i
        if i>=3:box(L,v,M,19,'wash')
        elif i%2:box(L,v,M,19,'paper')
        row=[['Starter confidence','Stability, 8 repeats','Fitted confidence','Plain patches','Patches + PixelFlow'][i],
             f'{r["failures"]:,}',f'{r["false_warnings"]:,}',f'{r["f1"]:.4f}',f'{r["mean_error_px"]:.3f}',f'{m["timing_ms"]["median"]:.1f}']
        for j,k in enumerate(row):
            txt(cols[j],v+4.0,k,10 if not j else 9.6,'bold' if not j else 'mono','teal' if i>=3 and j<2 else 'ink','r' if j else 'l')
    rule(t+115,c='teal')
def page1(ana,diag):
    common(1,'01     /     IMAGE REVIEW')
    txt(L,49,'Can we trust the atoms?',31.2,'display','ink')
    txt(L,91,'A confidence score can overlook an entire region of missing atomic columns.',13.1,'medium','teal',mw=M)
    plate('s170-raw',L,121,144);plate('s170-all',L+151,121,144)
    tag(L,271,'A   /   INPUT');tag(L+151,271,'B   /   OVERLAY')
    x=L+310; w=R-x
    tag(x,121,'SYNTHETIC    /    170  ·  00')
    txt(x,139,'31 found. 28 missed.',18.5,'display','ink',mw=w)
    para(x,168,w,'Every detection matches a reference. Yet the detector misses the smaller lattice, which drives F1 down to 0.689. A mean PixelFlow score of 0.9989 still admits this view at 50% coverage.',10.6,13,n=5)
    para(x,239,w,'Scores rank detected peaks. They cannot directly flag a peak the detector never found.',10.0,12.4,'bold','teal',n=3)
    para(L,289,M,'White plus signs mark detections. Teal circles mark matched references and coral crosses mark misses. Each miss has a 3 × 3 local maximum within 2 px. None has a 9 × 9 maximum that meets the detector rule.',9.35,11.3,'regular','mute',n=2)
    rule(321)
    heading(331,'Which rankings keep failed images out?')
    para(L,357,M,'We split 470 synthetic scenes into 45 for fitting, 42 for the pilot and 383 for testing. All 12 views of a scene stay together. The same raw detector and one-to-one matcher (2 px) score every arm. At full coverage, 1,261 of 4,596 test views fail (F1 < 0.8). Pooled F1 is 0.8280. Mean matched error is 0.739 px.',10.55,13.2,n=3)
    tag(L,405,'PRIMARY TEST     /     TOP 2,298 OF 4,596 VIEWS     /     50% COVERAGE')
    metrics(421,ana)
    para(L,544,M,'Failures are retained views below F1 0.8. False alerts are rejected views at or above 0.8. F1 and mean matched error use retained views. Time is median inference per test view on one CPU thread, including detection.',9.1,11.2,'regular','mute',n=2)
    x2=L+M/2+9; cw=M/2-9
    txt(L,580,'How we scored a view',14,'display','ink')
    para(L,603,cw,'We fitted a weighted logistic model to matched and unmatched detections. It uses two confidence values and statistics of five square rings on each 9 × 9 patch. PixelFlow adds 12 features from one cellular update at each of three thresholds. We rank by mean score. It is uncalibrated.',10.15,12.35,n=6)
    txt(x2,580,'What changed',14,'display','ink')
    para(x2,603,cw,'PixelFlow retained 475 fewer failures than starter confidence (paired 95% interval, 434 to 509 fewer). Both patch models kept the same four failures, with 108 misses and no extra peaks. Their failure gap was 0 [0, 0] in 4,000 paired scene resamples. This fixed-fit interval cannot establish equivalence.',10.15,12.35,n=6)
    box(L,688,M,77,'wash')
    txt(L+12,696,'PixelFlow tied plain patches. The adoption rule keeps the starter.',12.5,'strong','teal')
    para(L+12,716,M-24,'PixelFlow had to beat plain patches twice. Both kept 0 failures in 252 pilot views and 4 in 2,298 test views. Keeping 192 of 383 views at each noise index gave 444, 443 and 707 failures for PixelFlow, patches and starter. Plain patches merit a fresh test at similar cost to the starter.',10.05,12.5,'regular','text',n=3)
    para(L,775,M,'Figures A–B adapt H. Eliasson’s ParticleLocSeg data (CC BY 4.0). Both pages show normalized intensities with display gamma 0.78. Synthetic tests use procedural peaks. The split excludes the first 30 scenes used by the starter.',8.8,10.6,'regular','mute',n=2)
    cv.showPage()
def page2(p,q,wei):
    common(2,'02     /     COLUMN REVIEW')
    txt(L,49,'What smoothing hides',28.4,'display','ink')
    txt(L,88,'On ten experimental STEM images, closer common matches came at a cost in recall.',11.95,'medium','teal',mw=M)
    plate('detail-all',L,117,141);plate('detail-g-all',L+148,117,141)
    tag(L,264,'C   /   RAW    0.311');tag(L+148,264,'D   /   SMOOTHED    0.225')
    x=L+305; w=R-x
    tag(x,118,'PARTICLELOCSEG    /    00000')
    txt(x,135,'A lost weak peak',17.6,'display','ink')
    para(x,162,w,'The gold ring marks reference 0 in the same 56 × 56 px crop. Gaussian smoothing (σ = 1 px) lowers the highest normalized intensity within 2 px from 0.311 to 0.225. It falls below the fixed 0.25 threshold.',10.4,12.6,n=5)
    para(x,232,w,'This happened at 27 of the 28 references matched only in the raw images.',10.1,12.7,'bold','teal',n=3)
    para(L,281,M,'Same overlays as on page 1. Each reference is an approximate position of a projected column. A lost peak alone cannot establish that an atom is physically absent. These ten images were inspected before the study and serve as a descriptive check.',9.25,11.3,'regular','mute',n=2)
    rule(313)
    heading(323,'Track the same 702 reference positions')
    box(L,349,M,45,'deep')
    for j,(n,s) in enumerate([(p['both'],'Matched both'),(p['raw_only'],'Raw only'),(p['gaussian_only'],'Smoothed only'),(p['neither'],'Neither')]):
        a=L+(j+.5)*M/4
        txt(a,352,n,18,'display','light' if j==0 else ('gold' if j==1 else 'paper'),'c')
        txt(a,378,s,9.6,'bold','paper','c')
        if j:rule(355,L+j*M/4,.7,'#40646b',33)
    para(L,405,M,'Of 649 common matches, 494 moved closer and 155 moved farther from the reference. Mean error fell from 0.403 to 0.258 px. Over all matches it fell from 0.410 to 0.261 px, but pooled F1 fell from 0.9436 to 0.9274. Neither method produced an image below F1 0.8. Only 13 of 73 PixelFlow alerts were unmatched here.',10.35,13.05,n=3)
    rule(455)
    heading(465,'Which detections should a scientist inspect first?')
    para(L,490,M,'We separately flagged the lowest-scoring 34,673 of 346,733 synthetic test detections, keeping the original assignments. PixelFlow flagged 33,920 unmatched peaks and 753 matches. Plain patches flagged 33,655 unmatched peaks and 1,018 matches. Starter confidence flagged 22,570 unmatched peaks and 12,103 matches.',10.4,13,n=3)
    para(L,537,M,'PixelFlow found 265 more unmatched peaks than patches (exploratory 95% interval 171 to 331, 4,000 scene resamples). It caught 39.11% of 86,737 false positives, near the 39.97% budget limit. Missed columns never enter this queue.',10.25,12.5,'bold','teal',n=2)
    box(L,574,M,95,'paper')
    txt(L+12,583,'Transfer to 94 raw Wei views',13.7,'display','ink')
    if wei is not None:
        m=wei['methods']
        failed=[m[k]['at_50']['failures'] for k in ('confidence','stability','patch','pixelflow')]
        full=wei['all']
        e=data_json(EXTRA/'wei/enhancement/summary.json')
        te=data_json(EXTRA/'test/enhancement/summary.json')
        assert len(set(failed))==1 and failed[0]==28 and e['gaussian']['failures']==53
        assert e['parity'] and te['parity'] and te['lower_F1_among_lower_error']==846
        line=(f'The raw detector failed on {wei["failed_images"]} views (pooled F1 {full["f1"]:.3f}, mean matched error {full["mean_error_px"]:.3f} px). '
              f'Of 47 kept, at least {failed[0]} must fail. Starter, stability and both patch models hit that floor. Fitted confidence kept {m["confidence_fit"]["at_50"]["failures"]}. '
              f'In a separate check, smoothing raised F1 to {e["gaussian"]["f1"]:.3f}, yet {e["gaussian"]["failures"]} views still failed. '
              'Scales vary. Labels may be incomplete. The 64 label sets may share specimens. We used the starter’s exclusions.')
    else:line='DRAFT. Awaiting all five frozen transfer scores and the reference assignment audit. Do not distribute.'
    para(L+12,605,M-24,line,10.05,12.7,n=4)
    txt(L,680,'Check the raw field before interpreting a gap as a defect.',12.4,'strong','teal')
    para(L,699,M,'Smoothing raised synthetic F1 from 0.828 to 0.955. Yet in 846 of the 4,422 views with lower mean error on shared references, F1 fell. Use the offline viewer to inspect both images and search for missing regions.',10.2,12.7,n=2)
    rule(736)
    txt(L,745,'Study & code',9.2,'strong','teal',link='https://github.com/Agnuxo/Trustworthy-Atoms')
    links=[('DL4EM starter · MIT','https://github.com/DL4EM/michack3-trustworthy-atoms/tree/cd3a2869c19a840492ccdd50ed6e9e414465baf3'),
           ('PixelFlow · Apache 2.0','https://gitlab.com/lareliquia.angulo/pixelflow/-/tree/59b9b903f5df13ba21d2c5b44560da8f15b024b6'),
           ('Eliasson data','https://doi.org/10.5281/zenodo.10887716'),
           ('paper','https://doi.org/10.1038/s41524-024-01360-0'),
           ('Wei data','https://doi.org/10.18126/E73H-3W6N'),('paper','https://doi.org/10.1093/micmic/ozac043'),
           ('CC BY 4.0','https://creativecommons.org/licenses/by/4.0/')]
    ax=L+85
    for lab,url in links:
        txt(ax,745,lab,8.75,'bold','teal',link=url)
        ax+=width(lab,'bold',8.75)+11.65
    para(L,763,M,'Figures C–D adapt H. Eliasson’s data. Data credits and transformations appear in NOTICE.txt. PixelFlow predates the event. The patch model, splits, failure analysis and viewer were built during the hackathon. OpenAI tools assisted with code and writing. Claude reviewed the design, counts and draft. Scoring and fitting ran locally on CPU.',8.8,10.55,'regular','mute',n=3)
    cv.showPage()
def main():
    global cv
    ap=argparse.ArgumentParser()
    ap.add_argument('--draft',action='store_true')
    ap.add_argument('--out',type=Path,default=Path('Summary.pdf'))
    opt=ap.parse_args()
    ana=data_json(RES/'test/analysis.json')
    diag=data_json(EXTRA/'test/diagnostics.json')
    p=data_json(RES/'pairs/summary.json')
    q=data_json(EXTRA/'test/point_uncertainty.json')
    wei=None if opt.draft else data_json(RES/'wei/analysis.json')
    assert [ana['methods'][j]['at_50']['failures'] for j in ARMS]==[479,10,383,4,4]
    assert p['both']==649 and p['gaussian_only']==2
    assert q['delta_pixelflow_minus']['patch']['ci95']==[171.,331.]
    assert diag['total_missed_in_retained_failures']==108
    if wei is not None:assert wei['images']==94 and wei['csv_parity']
    assert round(100*34673/86737,2)==39.97 and round(100*33920/86737,2)==39.11
    if wei is not None:
        assert data_json(RES/'experimental/analysis.json')['methods']['pixelflow']['points_90']['flagged_unmatched']==13
        assert data_json(EXTRA/'test/enhancement/summary.json')['lower_common_error']==4422
    cv=canvas.Canvas(str(opt.out),pagesize=A4,pageCompression=1,invariant=1)
    cv.setTitle('Can we trust the atoms? | A paired audit of atomic-column reliability')
    cv.setAuthor(AUTHOR+' / '+LAB)
    cv.setSubject('Challenge 1.18, ML for Microscopy Hackathon 3. STEM peak localization, PixelFlow and selective review.')
    cv.setKeywords('STEM, microscopy, detection, localization, confidence, PixelFlow, Agnuxo1Lab')
    page1(ana,diag)
    page2(p,q,wei)
    cv.save()
    print(opt.out,opt.out.stat().st_size)
if __name__=='__main__':main()
