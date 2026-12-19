"""Deterministic scientific graphics. All surfaces use Cartesian page coordinates in inches."""
from __future__ import annotations
from math import pi
import matplotlib as mpl
mpl.use('Agg')
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

W,H=16,9
INK='#152D3E'
SOFT='#41596B'
NEUTRAL='#657B8B'
LIGHT='#B4C3C9'
GRID='#D6E0E4'
FAINT='#EBF1F3'
TEAL='#006B63'
DARK='#00564E'
INDIGO='#41529D'
BRICK='#AC431E'
PALE='#DFEFEC'
PAPER='#FCFCFA'
LEFT=.59
RIGHT=W-LEFT
FONT='DejaVu Sans'
mpl.rcParams.update({'font.family':FONT,'svg.hashsalt':'holography-science-v1',
                     'svg.fonttype':'path','text.usetex':False,'text.parse_math':False,
                     'savefig.facecolor':PAPER,'axes.unicode_minus':True})


def frac(v,n=1):
    return f'{100*v:.{n}f}%'


def selector(rows,**filters):
    matches=[r for r in rows if all(r[k]==v for k,v in filters.items())]
    assert len(matches)==1,filters
    return matches[0]


class Page:
    """Primitives in a top-left coordinate system. All labels are printed text."""
    def __init__(self,number,topic,kind,title,subtitle):
        self.fig=Figure(figsize=(W,H),dpi=120,facecolor=PAPER)
        FigureCanvasAgg(self.fig)
        self.fig.set_layout_engine('none')
        self.text(LEFT,.39,f'ELECTRON HOLOGRAPHY    /    {number:02d}     {topic.upper()}',11,TEAL,True)
        self.text(RIGHT,.39,kind.upper(),11,SOFT,True,'right')
        self.line(LEFT,.65,RIGHT,.65,INK,1.06)
        self.text(LEFT,1.045,title,25.8,INK,True)
        self.text(LEFT,1.525,subtitle,14,SOFT)

    def text(self,x,y,s,size=13,color=INK,bold=False,align='left',**extra):
        return self.fig.text(x/W,1-y/H,s,fontsize=size,va='center',ha=align,
                             color=color,weight='bold' if bold else 'normal',
                             linespacing=1.38,**extra)

    def line(self,x,y,xx,yy,color=GRID,lw=.8,style='-',level=1):
        self.fig.add_artist(Line2D([x/W,xx/W],[1-y/H,1-yy/H],
            transform=self.fig.transFigure,color=color,linewidth=lw,
            solid_capstyle='butt',ls=style,zorder=level))

    def rect(self,x,y,w,h,color=TEAL,level=2):
        self.fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,
            transform=self.fig.transFigure,facecolor=color,edgecolor='none',zorder=level))

    def mark(self,x,y,marker='o',color=TEAL,size=10,outline=PAPER):
        self.fig.add_artist(Line2D([x/W],[1-y/H],marker=marker,linestyle='none',
            markeredgecolor=outline,markeredgewidth=1.25,markersize=size,
            markerfacecolor=color,transform=self.fig.transFigure,zorder=4))

    def footer(self,a,b):
        self.line(LEFT,7.85,RIGHT,7.85,INK)
        self.text(LEFT,8.16,a,12.2,INK,True)
        self.text(LEFT,8.55,b,11.5,SOFT)

    def export(self,d,name,caption):
        # Check all labels in the actual raster renderer to catch clipping and accidental collisions.
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        boxes=[(t.get_text(),t.get_window_extent(renderer=renderer)) for t in self.fig.texts]
        for i,(s,box) in enumerate(boxes):
            assert box.x0>12 and box.y0>12 and box.x1<W*120-12 and box.y1<H*120-12,(name,'edge',s)
            for v,f in boxes[:i]:
                dx=min(box.x1,f.x1)-max(box.x0,f.x0)
                dy=min(box.y1,f.y1)-max(box.y0,f.y0)
                assert dx<=.1 or dy<=.1,(name,'collision',s,v,dx,dy)
        self.fig.savefig(d/(name+'.png'),format='png',dpi=120,
                         metadata={'Title':name,'Description':caption,'Software':'Matplotlib'})
        self.fig.savefig(d/(name+'.svg'),format='svg',
                         metadata={'Date':None,'Title':name,'Description':caption,'Creator':'Matplotlib'})
        self.fig.clear()
        return len(boxes)


def phase(d,tables):
    data=tables['phase']
    p=Page(1,'Initial-state recovery','Simulation  /  16 object + 16 reference frames',
           'The learned correction helped on changing specimens',
           'Each bar shows the fraction of complete maps within tolerance. Three fresh samples used the same fitted correction.')
    p.text(LEFT,2.04,'A    TWO CHANGING POPULATIONS',12.3,INK,True)
    p.text(11.0,2.04,'B    STATIONARY CONTROL',12.3,INK,True)
    p.line(10.69,1.93,10.69,7.57,LIGHT)
    p.text(LEFT,2.46,'Assessment',10.6,SOFT,True)
    p.text(2.42,2.46,'Estimator',10.6,SOFT,True)
    p.text(10.33,2.46,'Valid',10.6,SOFT,True,'right')
    p.text(11.0,2.46,'Weighted → adaptive, valid / attempted',11,SOFT)
    x0=4.35
    x1=9.13
    for tick in (0,20,40,60):
        x=x0+(x1-x0)*tick/60
        p.line(x,2.67,x,7.52,LIGHT if tick==0 else GRID)
        p.text(x,2.46,f'{tick}%',10.2,SOFT,False,'center')
    panels=('phase','repeat','display')
    names=('Initial test','Repeat','Display test')
    methods=(('weighted','Weighted',NEUTRAL),('physical3','Physical fit',NEUTRAL),
             ('linear','Linear',INDIGO),('adaptive','Adaptive',TEAL))
    for j,(panel,title) in enumerate(zip(panels,names)):
        y=2.88+1.67*j
        moving = lambda arm: selector(data,panel=panel,population='changing',method=arm)
        static = lambda arm: selector(data,panel=panel,population='stationary',method=arm)
        n=moving('linear')['paid_fields']
        n0=static('linear')['paid_fields']
        p.text(LEFT,y+.14,title,13,INK,True)
        p.text(LEFT,y+.53,f'{n:,} attempts',11,SOFT)
        gain=moving('adaptive')['valid']-moving('linear')['valid']
        p.text(LEFT,y+.93,f'+{gain:,} vs linear',11,TEAL,True)
        for i,(arm,label,col) in enumerate(methods):
            q=moving(arm)
            assert q['paid_fields']==n
            r=q['valid_fraction']
            yy=y+.315*i
            p.text(2.42,yy,label,12,TEAL if i==3 else INK,i==3)
            width=(x1-x0)*r/.6
            p.rect(x0,yy-.096,width,.192,col)
            p.text(x0+width+.10,yy,frac(r),10.7,TEAL if i==3 else SOFT,i==3,bbox={'facecolor':PAPER,'edgecolor':'none','pad':.7})
            p.text(10.33,yy,f'{q["valid"]:,}',12.6,col if i>1 else INK,True,'right')
        wa,aa=static('weighted')['valid'],static('adaptive')['valid']
        p.text(11.0,y+.21,f'{wa} → {aa}',23.5,INK,True)
        p.text(RIGHT,y+.21,f'of {n0}',14,SOFT,False,'right')
        p.text(11.0,y+.75,f'{wa-aa} fewer complete maps',12.7,BRICK,True)
        if j<2:
            p.line(LEFT,y+1.32,10.39,y+1.32,GRID)
            p.line(11.0,y+1.32,RIGHT,y+1.32,GRID)
    p.footer('One pixel beyond 80 mrad in phase or 16 mrad/pixel in either derivative invalidates the full 112 × 112 interior.',
           'The test assumes an external ±10 mrad horizontal tilt bound per 64 pixels. Simulated truth is needed to count these successes.')
    return p.export(d,'phase','Adaptive correction recovers more changing maps than linear correction, but loses complete stationary maps to weighting in all three evaluations.')


def reporting(d,tables):
    data=tables['reporting']
    p=Page(2,'Selective reporting','Simulation  /  480 paid fields per condition',
           'Larger displays failed most often under abrupt change',
           'No calibrated policy issued a display. These diagnostics force the adaptive estimate to show 4 or 13 tiles at information ≥48.')
    p.text(LEFT,2.06,'A    FAILED DISPLAYS WHEN FORCED',12.3,INK,True)
    p.text(10.64,2.06,'B    USEFUL AREA PER PAID FIELD',12.3,INK,True)
    p.line(10.26,1.90,10.26,7.54,LIGHT)
    for x,k,col,marker in ((.70,4,TEAL,'o'),(2.22,13,BRICK,'D')):
        p.mark(x,2.52,marker,col,10)
        p.text(x+.18,2.52,f'{k} tiles',11.4,col,True)
    p.text(3.66,2.52,'Point estimate to one-sided 95% upper limit',11.2,SOFT)
    x0,x1=3.19,9.10
    scale=lambda v:x0+(x1-x0)*v/.15
    for q in (0,.025,.05,.075,.10,.125,.15):
        x=scale(q)
        p.line(x,2.88,x,7.06,INK if q==.05 else GRID,1.1 if q==.05 else .78,'--' if q==.05 else '-')
        p.text(x,7.31,frac(q,0 if q in (0,.05,.1,.15) else 1),10.5,SOFT,q==.05,'center')
    for j,(law,name) in enumerate([('starter','Starter'),('static','Stationary'),('fast','Abrupt'),('sharp','Narrow abrupt')]):
        y=3.40+1.026*j
        p.text(LEFT,y,name,12.7,INK,True)
        for k,dy,col,mark in [(4,-.15,TEAL,'o'),(13,.15,BRICK,'D')]:
            r=selector(data,population=law,forced_tiles=k)
            xx=scale(r['failure_fraction'])
            hi=scale(r['one_sided_upper95'])
            p.line(xx,y+dy,hi,y+dy,col,1.8,'-',2)
            p.line(hi,y+dy-.064,hi,y+dy+.064,col,1.25,'-',2)
            p.mark(xx,y+dy,mark,col,9.5)
            p.text(9.92,y+dy,f'{r["failed"]} / {r["eligible"]}',11.4,col,k==13,'right')
        if j<3:p.line(LEFT,y+.513,9.93,y+.513,FAINT)
    p.text(10.64,2.52,'All 1,920 attempts, including refusals',11.2,SOFT)
    x2,x3=10.64,15.35
    for j,(k,col) in enumerate(((4,TEAL),(13,BRICK))):
        r=selector(data,population='mix',forced_tiles=k)
        v=r['useful_area_fraction']
        y=3.12+1.41*j
        p.text(x2,y,f'{k} tiles forced',12,INK,True)
        p.text(x3,y,frac(v,2),15,col,True,'right')
        p.rect(x2,y+.25,x3-x2,.23,FAINT)
        p.rect(x2,y+.25,(x3-x2)*v/.3,.23,col)
        xg=x2+(x3-x2)*2/3
        p.line(xg,y+.17,xg,y+.56,INK,1.65,'-',3)
        p.text(x2,y+.75,f'{r["failed"]} spoiled displays  /  {r["paid_fields"]:,}',11,SOFT)
    p.line(x2,5.71,x3,5.71,GRID)
    p.text(x2,6.06,'Both requirements must hold',12.3,INK,True)
    p.text(x2,6.50,'≤5% failure in every condition',12,SOFT)
    p.text(x2,6.90,'≥20% useful area across attempts',12,SOFT)
    p.footer('All 24 policies failed the calibration screen. Actual output was zero useful area. Conditional error was undefined.',
           'A single error above 80 mrad in phase or 16 mrad/pixel in either derivative invalidates all shown tiles. Every attempt costs 32 frames.')
    return p.export(d,'reporting','The 13-tile forced diagnostic exceeds 5% observed error in the abrupt and narrow abrupt conditions, even though its pooled error is lower.')


def acquisition(d,tables):
    data=tables['acquisition']
    source=lambda a,setting='eight':selector(data,scope=setting,arm=a)
    p=Page(3,'Scalar acquisition','Simulation  /  19,200 paired attempts',
           'Which improvement came from the learned forecast?',
           'Eight equally weighted conditions. The target is a right-minus-left phase difference. Wrong means absolute error above 30 mrad.')
    p.line(7.87,1.95,7.87,5.18,LIGHT)
    p.text(LEFT,2.10,'A    CHANGE ONLY THE RECONSTRUCTION',12,INK,True)
    p.text(8.22,2.10,'B    CHANGE ONLY THE FORECAST',12,INK,True)
    p.text(LEFT,2.54,'Use the same 8,002 reports at the same stopping times.',12.5,SOFT)
    p.text(8.22,2.54,'Keep the weighted estimate and information gate fixed.',12.5,SOFT)
    p.text(LEFT,2.97,'Wrong reports',10.7,SOFT,True)
    p.text(8.22,2.97,'Object and reference frames, including refusals',10.7,SOFT,True)
    for j,(a,label,col) in enumerate([('pair_compact','Arithmetic',BRICK),('compact','Weighted',TEAL)]):
        y=3.38+.5*j
        v=int(source(a)['wrong'])
        p.text(LEFT,y,label,13,INK)
        p.rect(2.20,y-.125,4.35,.25,FAINT)
        p.rect(2.20,y-.125,4.35*v/525,.25,col)
        p.text(7.48,y,f'{v:,}',15,col,True,'right')
    for j,(a,label,col) in enumerate([('quadratic','Logistic',INDIGO),('compact','Boosted',TEAL)]):
        y=3.38+.5*j
        v=int(source(a)['frames'])
        p.text(8.22,y,label,13,INK)
        p.rect(9.70,y-.125,4.32,.25,FAINT)
        p.rect(9.70,y-.125,4.32*v/480000,.25,col)
        p.text(RIGHT,y,f'{v:,}',14,col,True,'right')
    c=source('compact')
    q=source('quadratic')
    delta=int(source('pair_compact')['wrong'])-int(c['wrong'])
    fs=1-int(c['frames'])/int(q['frames'])
    p.text(LEFT,4.48,f'{delta:,} fewer wrong readings',16.8,TEAL,True)
    p.text(LEFT,4.93,'Both estimates cost exactly 398,944 frames.',12.4,SOFT)
    p.text(8.22,4.48,f'{frac(fs,2)} fewer frames',16.8,TEAL,True)
    p.text(8.22,4.93,'Boosting gave 14 fewer reports. Each method was wrong twice.',12.2,SOFT)
    p.line(LEFT,5.30,RIGHT,5.30,LIGHT)
    p.text(LEFT,5.65,'C    COMPLETE WORKFLOWS',12,INK,True)
    headings=[(6.12,'Issued'),(7.64,'Refused'),(9.03,'Wrong'),(10.64,'Frames'),(12.72,'Frames / report'),(RIGHT,'Reports in tolerance')]
    for x,t in headings:p.text(x,5.65,t,10.8,SOFT,True,'right')
    for j,(a,label) in enumerate((('starter','Starter'),('matched','Starter with adjusted threshold'),('compact','Weighted + boosted forecast'))):
        y=6.12+.48*j
        r=source(a)
        vals=[f'{int(r[k]):,}' for k in ('issued','refused','wrong','frames')]+[f'{float(r["frames_per_issue"]):.2f}',frac(1-int(r['wrong'])/int(r['issued']),2)]
        p.text(LEFT,y,label,12.5,TEAL if j==2 else INK,j==2)
        for (x,_),v in zip(headings,vals):p.text(x,y,v,12.5,TEAL if j==2 else INK,j==2,'right')
        if j<2:p.line(LEFT,y+.24,RIGHT,y+.24,FAINT)
    f=source('projection','official');comp=source('compact','official')
    save=1-int(f['frames'])/int(comp['frames'])
    p.footer(f'On the variable-count starter subset, simple power projection gave the same {int(f["issued"]):,} reports for {frac(save)} fewer frames than boosting.',
             'The adjusted starter used separate calibration. Reporting rates varied by condition. The paired estimator test differs from running the starter.')
    return p.export(d,'acquisition','Same-stop estimator and same-estimator forecasting comparisons. Across all 19,200 attempts the unchanged starter still costs slightly less per report than the boosted workflow.')


def reference(d,tables):
    data=tables['reference']
    p=Page(4,'Reference checks','Measured data  /  processing sensitivity only',
           'Changing one Fourier origin reversed the contrast',
           'These three analyses use the same magnetite session. Check the signed origin and aperture before interpreting the sign.')
    p.text(LEFT,2.06,'A    ONE SESSION  /  30 OBJECT + 30 VACUUM FRAMES',12,INK,True)
    p.text(10.17,2.06,'B    SEPARATE REFERENCE CHECK',12,INK,True)
    p.line(9.85,1.94,9.85,7.57,LIGHT)
    p.text(LEFT,2.54,'Right-minus-left phase difference at a 64-bin aperture  (rad)',12.4,SOFT)
    x0=3.91
    unit=1.11
    center=x0+2*unit
    for tick in (-2,-1,0,1,2):
        x=center+unit*tick
        p.line(x,2.98,x,5.43,INK if not tick else GRID,1.0 if not tick else .9)
        p.text(x,5.66,str(tick).replace('-','−'),11.2,SOFT,False,'center')
    for j,(key,label,col) in enumerate([('reference','Shared origin',TEAL),('separate_peaks','Separate peaks',BRICK),('origin_restored','Differential ramp removed',TEAL)]):
        v=selector(data,analysis=key)['pooled_contrast_rad']
        x=center+unit*v
        y=3.33+.845*j
        p.text(LEFT,y,label,12.8,INK)
        p.line(center,y,x,y,col,4)
        p.mark(x,y,'o' if j!=1 else 'D',col,12)
        p.text(9.54,y,f'{v:+.3f}'.replace('-','−'),14.3,col,True,'right')
    p.text(LEFT,6.17,f'A one-bin shift predicts  2π × 232 / 463 = {2*pi*232/463:.3f} rad.',14.4,INK,True)
    v0=selector(data,analysis='separate_peaks')['shift_from_shared_rad']
    v1=selector(data,analysis='origin_restored')['shift_from_shared_rad']
    p.text(LEFT,6.73,f'Measured disagreement fell from {abs(v0):.3f} rad to {1000*abs(v1):.3f} mrad',13.1,TEAL,True)
    p.text(LEFT,7.15,'after removing the differential ramp. No extra exposure was needed.',11.8,SOFT)
    p.text(10.17,2.54,'38 paired vacuum records from Luo Ye.',12.2,SOFT)
    p.text(10.17,3.00,'Maximum changes after spatial reassignment',11.2,INK,True)
    for x,t,al in [(10.17,'Radius','left'),(13.19,'Contrast','right'),(RIGHT,'Derivative','right')]:
        p.text(x,3.47,t,11,SOFT,True,al)
    for x,t,al in [(10.17,'pixels','left'),(13.19,'mrad','right'),(RIGHT,'mrad/pixel','right')]:
        p.text(x,3.75,t,10.5,SOFT,False,al)
    for j,r in enumerate(tables['spatial']):
        y=4.24+.48*j
        p.text(10.17,y,str(r['radius_pixels']),13.2,INK)
        p.text(13.19,y,f'{r["max_contrast_shift_mrad"]:.2f}',13.2,INK,False,'right')
        p.text(RIGHT,y,f'{r["max_derivative_change_mrad_per_pixel"]:.2f}',13.2,BRICK if j==3 else INK,j==3,'right')
        if j<3:p.line(10.17,y+.24,RIGHT,y+.24,GRID)
    p.line(10.17,6.08,RIGHT,6.08,LIGHT)
    p.text(10.17,6.48,'All 38 remained withheld.',14.1,BRICK,True)
    p.text(10.17,7.02,'Extremes can occur on different pairs.\nThey describe sensitivity to pixel shifts.',11.8,SOFT)
    p.footer('A spatial pixel shift and a frequency-bin shift test different assumptions. Neither gives the true sign or a magnetic field.',
             'Public data, processed offline. Clausen & Khelfallah, Zenodo 21108532. Luo Ye, Zenodo 22226804. Both CC BY 4.0.')
    return p.export(d,'reference','A measured sign reversal from separate Fourier centering on one session, and a distinct sensitivity test reassigning real-space vacuum reference coordinates.')


def scalar(d,tables):
    data=tables['scalar']
    info=tables['information']
    p=Page(5,'Starter settings','Recovered simulation  /  600 attempts per setting',
           'An information threshold can silence the default example',
           'At visibility 0.35, the default generator uses 30 counts per pixel. The brighter demonstration uses 50. Both use the same optics.')
    p.text(LEFT,2.05,'A    INFORMATION AT EACH DECISION',12,INK,True)
    p.text(8.47,2.05,'B    OUTCOMES ON ALL PAID ATTEMPTS',12,INK,True)
    p.line(8.10,1.90,8.10,7.58,LIGHT)
    p.text(LEFT,2.51,'Mean information across complete simulated trajectories',12.1,SOFT)
    plot_left,plot_right,top,base=1.26,7.55,3.14,6.84
    px=lambda v:plot_left+(v-3)/14*(plot_right-plot_left)
    py=lambda v:base-v/108*(base-top)
    for y in (0,24,48,64,80,100):
        highlight=y in (48,64)
        p.line(plot_left,py(y),plot_right,py(y),INK if highlight else GRID,1.05 if highlight else .75,'--' if highlight else '-')
        p.text(plot_left-.14,py(y),str(y),11,INK if highlight else SOFT,highlight,'right')
    for i,(label,key,col,marker) in enumerate([('30 counts','default',TEAL,'o'),('50 counts','high50',INDIGO,'s')]):
        x=LEFT+.1+2.00*i
        p.mark(x,2.94,marker,col,10)
        p.text(x+.17,2.94,label,11.5,col,True)
        trail=[]
        for look in (4,8,16):
            r=selector(info,setting=key,look=look)
            v=r['mean']
            x=px(look);y=py(v)
            if trail:p.line(trail[-1][0],trail[-1][1],x,y,col,2.35)
            trail.append((x,y))
            p.mark(x,y,marker,col,11)
            yoff=-.24 if i==1 else .22
            xoff=0
            if key=='default' and look==16:xoff=.32;yoff=.20
            if key=='default' and look==8:xoff=-.21;yoff=.36
            if key=='high50' and look==8:xoff=-.20;yoff=-.26
            p.text(x+xoff,y+yoff,f'{v:.1f}',11.3,col,True,'center')
    for look in (4,8,16):p.text(px(look),7.06,str(look),11.5,SOFT,True,'center')
    p.text((plot_left+plot_right)/2,7.42,'Object–reference pairs acquired',11.7,INK,False,'center')
    p.text(8.47,2.51,'Both approaches use weighted reconstruction.',12.1,SOFT)
    for j,(setting,label) in enumerate([('default','Default  /  30 counts'),('high50','Demonstration  /  50 counts')]):
        y=2.98+j*1.90
        p.text(8.47,y,label,13.1,INK,True)
        headers=[(8.47,'Rule','left'),(10.79,'Issued','right'),(11.92,'Wrong','right'),(13.48,'Vulnerable','right'),(RIGHT,'Frames','right')]
        for x,t,al in headers:p.text(x,y+.38,t,10.5,SOFT,True,al)
        for i,(method,name) in enumerate([('wait','Wait 64'),('projection48','Projection 48')]):
            q=selector(data,setting=setting,method=method)
            vals=[name,str(q['issued']),str(q['wrong']) if q['issued'] else '—',str(q['vulnerable']) if q['issued'] else '—',f'{q["frames"]:,}']
            for (x,_,al),t in zip(headers,vals):
                col=TEAL if i==1 and j==0 else BRICK if i==1 and j==1 else INK
                p.text(x,y+.79+.43*i,t,12,col,i==1,al)
        p.line(8.47,y+1.54,RIGHT,y+1.54,GRID)
    p.text(8.47,6.90,'50 counts, earlier reports',13.0,BRICK,True)
    p.text(8.47,7.31,'The 95% upper bound on vulnerability was 6.72%, above 5%.',12.1,SOFT)
    p.footer('At 30 counts the 48 threshold restored reporting. Three fixed 16-pair estimates tied its report counts, errors and frame cost.',
             'Errors over 30 mrad are wrong and over 20 mrad are vulnerable. The retained grades were hashed as a set after the interruption.')
    return p.export(d,'scalar','Lowering the information gate admits the default starter; in the brighter example the earlier report exceeds the vulnerability limit. No universal switch is justified.')


def ambiguity(d,tables):
    data=tables['ambiguity']
    p=Page(0,'Identifiability','Analytic construction  /  detector plane',
           'Opposite specimen contrasts can give identical counts',
           'A phase ramp from the specimen can be exactly canceled by an opposite ramp in the object path. The reference is unchanged.')
    cmap=mpl.colors.LinearSegmentedColormap.from_list('contrast', ['#304881','#F0F3F6','#B64C1F'],N=256)
    p.text(LEFT,2.02,'A    PHASE ADDED TO THE SAME BASE IMAGE',12,INK,True)
    p.line(8.82,1.95,8.82,7.56,LIGHT)
    p.text(9.14,2.02,'B    WHICH REPORTED VALUES COULD PASS?',12,INK,True)
    p.text(9.14,2.48,'Each true contrast permits ±30 mrad error.',12.2,SOFT)
    side=1.85
    xx=[1.62,4.12,6.62]
    for x,label in zip(xx,('Specimen','Path error','Observed sum')):
        p.text(x+side/2,2.48,label,11.4,SOFT,True,'center')
    for j,w in enumerate(('A','B')):
        y=2.82+j*2.18
        keys=('specimen_'+w+'_mrad','path_'+w+'_mrad','combined_mrad')
        p.text(LEFT,y+side/2-.13,'Case '+w,12,INK,True)
        p.text(LEFT,y+side/2+.17,'−40' if j==0 else '+40',13,INDIGO if j==0 else BRICK,True)
        for a,key in enumerate(keys):
            x=xx[a]
            for r in data:
                v=r[key]
                p.rect(x+side*r['column']/128,y,side/128+.0009,side,cmap(.5+v/80))
            for x0 in (16,80):
                l=x+side*x0/128
                u=y+side*42/128
                q=Rectangle((l/W,1-(u+side*43/128)/H),side*32/(128*W),side*43/(128*H),
                            transform=p.fig.transFigure,facecolor='none',edgecolor=INK,linewidth=.95,zorder=4)
                p.fig.add_artist(q)
            for x0,x1,y0,y1 in ((x,x+side,y,y),(x,x+side,y+side,y+side),(x,x,y,y+side),(x+side,x+side,y,y+side)):
                p.line(x0,y0,x1,y1,LIGHT,.5,level=4)
        for a,symbol in enumerate(('+','=')):
            p.text((xx[a]+xx[a+1]+side)/2,y+side/2,symbol,19,INK,False,'center')
    p.text(LEFT,7.28,'mrad',11.5,INK,True)
    for i in range(160):
        p.rect(1.63+i*.017,7.19,.018,.18,cmap(i/159))
    p.text(1.51,7.28,'−40',10,SOFT,False,'right')
    p.text(4.48,7.28,'+40',10,SOFT)
    p.text(5.08,7.28,'Boxes mark the contrast regions.',11.6,SOFT)
    left,right=9.46,15.15
    pos=lambda v:left+(v+80)*(right-left)/160
    for t in (-80,-40,0,40,80):
        x=pos(t)
        p.line(x,2.99,x,4.96,INK if t==0 else GRID,1.0 if t==0 else .8,'--' if t==0 else '-')
        p.text(x,5.20,str(t).replace('-','−'),11,SOFT,False,'center')
    for j,(center,col,txt) in enumerate([(-40,INDIGO,'A   −70 to −10'),(40,BRICK,'B   +10 to +70')]):
        y=3.45+j*1.08
        p.line(pos(center-30),y,pos(center+30),y,col,7)
        p.mark(pos(center),y,'o',col,13)
        p.text(pos(center),y-.25,txt,12,col,True,'center',bbox={'facecolor':PAPER,'edgecolor':'none','pad':.1})
    p.text((left+right)/2,5.58,'Contrast relative to baseline (mrad)',11.7,SOFT,False,'center')
    p.text(9.14,6.20,'No number fits both intervals.',17.5,INK,True)
    p.text(9.14,6.73,'The true contrasts differ by 80 mrad. Any shared',12.5,SOFT)
    p.text(9.14,7.06,'answer misses at least one by 40 mrad or more.',12.5,SOFT)
    p.footer('This construction illustrates a failure outside the assumed ±10 mrad bound. It is an analytic example with no measured images.',
             'The two phase factors multiply to one at each detector coordinate. More observations on the same paths cannot resolve this ambiguity.')
    return p.export(d,'ambiguity','Two detector-plane specimen ramps are offset by opposite path errors. The unchanged single-pixel count law is compatible with target contrasts 80 mrad apart.')
