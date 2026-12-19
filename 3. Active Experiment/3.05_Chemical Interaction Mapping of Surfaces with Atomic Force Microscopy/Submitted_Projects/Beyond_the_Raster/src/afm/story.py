"""Plotly panels shared by the submission, README and voice-ready cut."""
import numpy as np
import plotly.graph_objects as go

from .figures import Panel, VIOLET, read, export, save_movie, theme_name


def spectroscopy(s, dark):
    p = Panel(710,dark)
    p.header("From constant-height images to site-resolved spectra",
             "CoPc on Au(111)   /   Three individual pixels, not regional means   /   Coordinates in Å")
    colors = [p.blue,p.gold,p.pink]
    for i,(name,(x,y)) in enumerate(s["sites"].items()):
        left = 136+i*431
        p.line(left-42,120,left-6,120,colors[i],4)
        p.label(left,120,f"{name} site  ({x}, {y})",21,colors[i],bold=True)
    labels = [("df","Frequency shift Δf  ·  Hz",[-7,0]),
              ("current","Tunneling current I  ·  pA",[-3,100]),
              ("force","Normal force Fz  ·  pN",[-355,-60]),
              ("energy","Interaction potential U  ·  meV",[-990,-255])]
    z = np.array(s["z"])
    for j,(key,label,bounds) in enumerate(labels):
        x,y = 101+685*(j%2),195+246*(j//2)
        p.label(x,y-29,label,22,bold=True)
        p.label(x+550,y-29,"HDF5" if j<2 else "INVERTED",16,p.dim,"right",True)
        p.axes(x,y,555,159,[0,5],bounds,"Relative height z (Å)" if j>=2 else "")
        for i,curve in enumerate(s["dense"][key]):
            p.curve(z[z<=5], np.array(curve)[z<=5],colors[i],3.5,("solid","dash","dot")[i])
    p.label(31,684,"The inversion uses the full Δf profile through 30 Å. Negative Fz is attractive. Current is shown for context only.",20,p.dim)
    return p


def sensitivity(audit,dark):
    p = Panel(637,dark)
    p.header("What sets the sign of the center–annulus energy difference?",
             "CoPc on Au(111)   /   Closest plane   /   Disk: r ≤ 1 Å    ·    Annulus: 1 < r ≤ 3 Å   /   Dense inversion only")
    p.label(81,140,"Frequency-shift contrast",24,bold=True)
    p.label(765,140,"Contribution to ΔU at the closest plane",24,bold=True)
    p.axes(97,181,545,253,[-.05,5.05],[-.45,.36],"Relative height z (Å)","Δf center − Δf annulus (Hz)")
    df = audit["score"]["delta_Hz"]
    p.curve([0,5],[0,0],p.dim,1.5,"dot")
    p.curve(np.arange(len(df))/100,df,p.blue,4)
    p.points([0,1],[df[0],df[100]],p.blue,12,edge=p.fg)
    p.label(345,217,"0.3 Å scoring grid",19,p.blue,bold=True)
    p.axes(788,181,550,253,[-.4,30.6],[-1,3.95],"Upper limit of the Sader–Jarvis integral (Å)","Accumulated ΔU (meV)")
    p.curve([0,30],[0,0],p.dim,1.5,"dot")
    p.curve([5,5],[-1,3.95],p.dim,1.5,"dash")
    for key,c,y,name in [("score",p.blue,349,"Scoring grid (0.3 Å)"),("file",p.gold,391,"Stored grid (0.1 Å)")]:
        acc = audit[key]["integral"]
        p.curve(audit["upper_A"],acc,c,3.5)
        p.points([30],[acc[-1]],c,11,edge=p.fg)
        p.label(1007,y,f"{name}   {acc[-1]:+.2f} meV",18,c,bold=True)
    p.line(34,513,1364,513)
    p.label(35,546,"The two grids agree on the sign, not the magnitude.",24,bold=True)
    acc = audit["score"]["integral"]
    extra = acc[-1]-acc[audit["upper_A"].index(5)]
    p.label(35,581,f"On the scoring grid, heights above 5 Å contribute {extra:+.2f} meV. The right panel integrates toward 30 Å; it is not a U(z) curve.",20,p.dim)
    p.label(35,614,"Exploratory check   /   Processed, interpolated data: Dogan et al., Zenodo 25105350 (CC BY-NC 4.0)   /   No atom assignment",17,p.dim)
    return p


def planning(plan, slot, dark):
    p=Panel(673,dark)
    n = plan["after"]
    step = plan["steps"][slot]
    candidates = np.array(step["candidates"])
    best = step["best"]
    point = candidates[best]
    rel = candidates[:,2]/point[2]
    selected = [s["candidates"][s["best"]][:2] for s in plan["steps"][:slot]]
    p.header("Which site should the tip visit next?",
             f"After {n} readings   /   Seed 2001   /   z = 0 Å   /   Estimated center − annulus: {plan['gap_meV']:+.2f} meV")
    p.label(1364,33,f"Plan {n//100} of 2    ·    Choice {slot+1} of 4",24,p.gold,"right",True)
    p.label(80,130,"Whole field",22,bold=True)
    p.label(526,130,"Near the center",22,bold=True)
    p.label(969,130,"Highest scores",22,bold=True)
    for left,limits in [(78,[0,20]),(520,[6.4,13.5])]:
        p.axes(left,165,356,356,limits,limits,"x (Å)","y (Å)" if left==78 else "")
        for radius in (1,3):
            p.fig.add_shape(xref=p.x,yref=p.y,type="circle",x0=9.95-radius,x1=9.95+radius,
                            y0=9.95-radius,y1=9.95+radius,line=dict(color=p.dim,dash="dot",width=1.5))
        p.add(go.Scatter(x=candidates[:,0],y=candidates[:,1],mode="markers",
                         marker=dict(color=rel, colorscale=[[0,p.grid],[.5,VIOLET],[1,p.blue]],
                                     cmin=0,cmax=1,size=5+rel*10)))
        for group,c,symbol in [(plan["paid"],p.fg,"circle-open"),(plan["general"],p.dim,"x"),
                               (selected,p.gold,"square")]:
            if group:
                xs,ys=zip(*group)
                p.points(xs,ys,c,11,symbol=symbol)
        p.points([point[0]],[point[1]],p.gold,20,symbol="star",edge=p.fg)
    p.label(973,176,"x, y (Å)",18,p.dim)
    p.label(1351,176,"Relative priority",18,p.dim,"right")
    for rank,idx in enumerate(np.argsort(-rel,kind="stable")[:5]):
        x,y,_=candidates[idx]
        top=214+rank*51
        color=p.gold if not rank else p.blue
        p.label(974,top,f"{x:.2f}, {y:.2f}",20,p.fg)
        p.line(1140,top,1268,top,p.grid,9)
        p.line(1140,top,1140+128*rel[idx],top,color,9)
        p.label(1350,top,f"{rel[idx]:.3f}",19,color,"right",True)
    p.label(971,485,"Higher priority means a larger",19,p.dim)
    p.label(971,515,"predicted reduction in gap uncertainty.",19,p.dim)
    for x,label,col in [(41,"○  Measured",p.fg),(275,"×  Planned coverage",p.dim),
                        (600,"●  Candidate",p.blue),(843,"■  Selected",p.gold),(1100,"★  Next choice",p.gold)]:
        p.label(x,600,label,20,col,bold=True)
    p.label(38,649,"Decisions use the last complete batch. Four sites are planned together; no new signals enter between choices. Scores rescale at each step.",18,p.dim)
    return p

def timing(d, repeat, dark):
    """Keep the two noise cohorts and the cost of learning a schedule explicit."""
    p = Panel(596, dark)
    p.header("Were the sites useful, or did the scan need live feedback?",
             "Center minus annulus at z = 0 Å   /   Dense inversion: +3.41 meV   /   Two sets of 12 paired noise runs on one molecule")
    p.label(72, 134, "Original scans  ·  correct sign out of 12", 23, bold=True)
    p.axes(73, 165, 558, 210, [-.55, 2.55], [0, 14.3])
    p.axis(p.x, tickvals=[0,1,2], ticktext=["5 s · 100", "10 s · 200", "15 s · 300"], showgrid=False)
    p.axis(p.y, dtick=3)
    for name, color in (("fixed",p.blue), ("targeted",p.pink), ("active",p.gold)):
        series = [d["intermediate"][name][t] for t in ("5","10")]+[d["summary"][name]]
        counts = [r["ring"]["sign_correct"] for r in series]
        p.add(go.Bar(x=[0,1,2], y=counts, marker_color=color, text=counts,
                     textfont=dict(size=17, color=p.fg), textposition="outside", cliponaxis=False))

    violet = "#b5a6ff" if dark else "#6236bd"
    p.label(744, 134, "Repeat scans  ·  estimated ΔU at 10 s (meV)", 23, bold=True)
    p.axes(750, 165, 597, 210, [.5, 12.5], [-3.8, 3.8])
    p.axis(p.x, dtick=1, showgrid=False)
    p.axis(p.y, dtick=2)
    p.curve([.5,12.5], [0,0], p.dim, 1.8)
    p.curve([.5,12.5], [repeat["reference_meV"]]*2, p.dim, 1.8, "dot")
    for name, color, marker, offset in (("targeted",p.pink,"square",0),
                                        ("active",p.gold,"diamond",-.12),
                                        ("reused",violet,"circle",.12)):
        gaps = [r["curve"][0]["gap"] for r in repeat["trials"] if r["method"]==name]
        p.points(np.arange(1,13)+offset, gaps, color, 12, symbol=marker, edge=p.bg)
    p.label(1048, 426, "Paired run index   /   Dotted line: dense reference", 17, p.dim, "center")
    for x, label, color in [(74,"■  Fixed",p.blue), (310,"■  Geometric",p.pink),
                             (640,"◆  Active",p.gold), (928,"●  Reused active sites",violet)]:
        p.label(x, 464, label, 21, color, bold=True)
    p.line(32, 493, 1365, 493)
    counts = repeat["summary"]["10"]["groups"]
    message = "   ·   ".join(f"{name} {counts[key]['sign']}/12"
                            for name,key in [("Geometric","targeted"),("Active","active"),("Reused","reused")])
    p.label(32, 525, "10 s repeat, correct sign:   "+message, 23, bold=True)
    p.label(32, 565, "Each reused schedule came from an earlier 15 s active scan. The repeat measured all sites anew without changing the plan.", 20, p.dim)
    return p


def render_story():
    e = read("evidence")
    d = read("decision")
    repeat = read("reuse")
    pairs = []
    for dark in (True,False):
        panels = dict(spectra=spectroscopy(e["spectra"],dark),
                      sensitivity=sensitivity(e["audit"],dark), timing=timing(d,repeat,dark))
        pairs.extend((p,theme_name(name,dark)) for name,p in panels.items())
    export(pairs)
    for dark in (True,False):
        frames = [planning(plan,i,dark) for plan in e["plans"] if plan["height"]==0 for i in range(4)]
        save_movie("feedback",frames,[1700,1000,1000,1450]*2,dark)
