"""Plotly figures for the paper, README and film. All maps use physical XY coordinates."""
import json

import h5py
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import plotly.io as pio

from .evaluate import contrast, score
from .experiment import load_log, protocol
from .reconstruct import LEVELS
from .reference import grid
from .report import predict, reference
from .setup import REAL, RESULTS, RUNS, instrument, save_json

# IBM's five-color palette, also used by the Challenge 3.10 companion project.
BLUE, VIOLET, PINK, ORANGE, GOLD = "#648fff", "#785ef0", "#dc267f", "#fe6100", "#ffb000"
ENERGY = ["#142b63", "#335ebe", BLUE, "#c2d6ff", "#f6f6f0",
          "#ffdf9a", GOLD, ORANGE, "#982751"]
COOL = ["#10192e", "#234279", BLUE, "#a6cbff", "#f1f7fc"]
HOT = ["#190f30", "#552c82", PINK, ORANGE, GOLD, "#fff3c5"]
LIGHT = ["#f0f3f8", "#a6bce5", BLUE, "#4839a3", "#1a1536"]
AXIS = [.35, 19.55]
SEED = 101


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


class Panel:
    """Coordinates in design pixels from the upper left; plot axes remain in data units."""

    def __init__(self, height, dark=True, width=1400):
        self.w, self.h, self.dark, self.n = width, height, dark, 0
        self.bg, self.fg, self.dim, self.grid = (
            ("#0d1117", "#f0f6fc", "#adbacc", "#303c4a") if dark else
            ("#ffffff", "#132238", "#445569", "#dbe1ea"))
        self.blue, self.gold, self.pink = ((BLUE, GOLD, "#f969af") if dark else
                                          ("#244cb4", "#a34800", "#b0135e"))
        self.fig = go.Figure(layout=dict(template="none", paper_bgcolor=self.bg,
            plot_bgcolor=self.bg, margin=dict(l=0, t=0, b=0, r=0, autoexpand=False),
            width=width, height=height, font=dict(family="Arial", size=18, color=self.fg),
            showlegend=False, hovermode=False))

    def label(self, x, y, text, size=20, ink=None, anchor="left", bold=False):
        self.fig.add_annotation(xref="paper", yref="paper", x=x/self.w, y=1-y/self.h,
            text=f"<b>{text}</b>" if bold else text, font=dict(size=size, color=ink or self.fg),
            align=anchor, showarrow=False, xanchor=anchor, yanchor="middle", borderpad=0)

    def line(self, x0, y0, x1, y1, color=None, width=1):
        self.fig.add_shape(type="line", xref="paper", yref="paper", x0=x0/self.w,
            x1=x1/self.w, y0=1-y0/self.h, y1=1-y1/self.h,
            line=dict(width=width, color=color or self.grid))

    def header(self, title, sub):
        self.label(32, 32, title, 32, bold=True)
        self.label(32, 73, sub, 21, self.dim)

    def axes(self, x, y, w, h, xv, yv, xt="", yt="", *, ticks=17, showgrid=True):
        self.n += 1
        suffix = str(self.n) if self.n > 1 else ""
        self.x, self.y = "x"+suffix, "y"+suffix
        for ax, domain, limits, title, other in (
                (self.x, [x/self.w, (x+w)/self.w], xv, xt, self.y),
                (self.y, [1-(y+h)/self.h, 1-y/self.h], yv, yt, self.x)):
            opts = dict(domain=domain, anchor=other, title=dict(text=title, standoff=7,
                        font=dict(size=ticks+1, color=self.dim)), range=limits, zeroline=False,
                        tickfont=dict(color=self.dim, size=ticks), ticklabelstandoff=4, automargin=False, ticks="",
                        gridcolor=self.grid, showgrid=showgrid, fixedrange=True)
            self.fig.layout[ax[0]+"axis"+suffix] = opts

    def axis(self, ax, **changes):
        self.fig.layout[ax[0]+"axis"+ax[1:]].update(**changes)

    def add(self, trace):
        self.fig.add_trace(trace.update(xaxis=self.x, yaxis=self.y))

    def points(self, x, y, color, size=10, *, symbol="circle", edge=None):
        self.add(go.Scatter(x=x, y=y, mode="markers", marker=dict(size=size, symbol=symbol,
            color=color, line=dict(width=1.5 if edge else 0, color=edge or color))))

    def curve(self, x, y, color, width=3, dash="solid", markers=0, symbol="circle"):
        self.add(go.Scatter(x=x, y=y, mode="lines+markers" if markers else "lines",
            line=dict(color=color, width=width, dash=dash),
            marker=dict(size=markers, symbol=symbol, color=color)))

    def image(self, x, y, size, values, limits, colors=ENERGY, *, bar=True, field=False,
              unit="", ticks=16):
        n = int(np.sqrt(values.size))
        edges = [-.05, 19.95] if field else AXIS
        self.axes(x, y, size, size, edges, edges, ticks=ticks, showgrid=False)
        for ax in (self.x, self.y):
            self.axis(ax, tickvals=[1, 5, 10, 15, 19])
        start, step = (0, .1) if field else (.5, .3)
        self.add(go.Heatmap(z=values.reshape(n, n), x0=start, dx=step, y0=start, dy=step,
             zmin=limits[0], zmax=limits[1], colorscale=colors, zsmooth=False, showscale=bar,
             colorbar=dict(orientation="h", x=(x+size/2)/self.w, y=1-(y+size+31)/self.h,
                 xanchor="center", yanchor="top", thickness=10, len=(size-10)/self.w,
                 xpad=0, ypad=0, outlinewidth=0, tickfont=dict(size=ticks, color=self.dim),
                 tickvals=np.linspace(*limits, 3), tickformat=".4~g", ticksuffix=unit)))

    def region(self, radius):
        self.fig.add_shape(xref=self.x, yref=self.y, type="circle",
            x0=9.95-radius, x1=9.95+radius, y0=9.95-radius, y1=9.95+radius,
            line=dict(width=2, color="#142238", dash="dot"))


def export(pairs, scale=1):
    """Batch through one Chrome process. Pass sizes explicitly to Kaleido."""
    pairs = list(pairs)
    figs = [p.fig for p, _ in pairs]
    pio.write_images(fig=figs, file=[str(name) for _, name in pairs],
                     width=[p.w for p, _ in pairs], height=[p.h for p, _ in pairs],
                     scale=[scale]*len(pairs))


def theme_name(name, dark, ext="png"):
    return RESULTS / (name + ("_dark" if dark else "") + "." + ext)


def region_differences(values):
    xy = grid(protocol())
    r = np.linalg.norm(xy-9.95, axis=1)
    center = values[..., r <= 1].mean(axis=-1)
    ring = values[..., (r > 1) & (r <= 3)].mean(axis=-1)
    corners = values[..., (np.abs(xy-9.95) >= 7.5).all(axis=1)].mean(axis=-1)
    return np.stack((center-corners, center-ring), axis=-1)


def replay(groups):
    """Re-evaluate archived prefixes and cross-check every plotted error."""
    p = protocol()
    seeds = p["held_out_seeds"]
    logs = [load_log(("real", "noisy", s, "fixed"))[0] for s in seeds]
    dense = reference("real")
    ref = contrast(dense["total"])[0]*1000
    steps, frames = [], []
    for point in groups["real/noisy/fixed"]["curve"]:
        n = point["n"]
        estimates = [predict("fixed", log[:n], instrument(REAL), grid(p), p["heights_A"])
                     for log in logs]
        errors = [score(dense, est, p)["near_contrast"] for est in estimates]
        np.testing.assert_allclose(np.mean(errors), point["near_contrast"], atol=1e-8)
        assert all(np.isclose(log[n-1].seconds, point["seconds"]) for log in logs)
        fields = np.stack([contrast(est["total"])[0]*1000 for est in estimates])
        diffs = region_differences(fields)
        steps.append(dict(n=n, seconds=point["seconds"], rmse=float(np.mean(errors)),
                          differences=diffs.tolist(), mean=diffs.mean(0).tolist(),
                          signs=(diffs*region_differences(ref)>0).sum(0).tolist()))
        frames.append((fields[0], [(q.x, q.y) for q in logs[0][:n] if q.z == 0]))
    result = dict(seeds=seeds, units="meV", z_A=0, source="fixed / primary noisy CoPc",
                  note="Exploratory geometric ROIs, not atom assignments. Center minus corners, then center minus ring.",
                  reference=region_differences(ref).tolist(), steps=steps)
    save_json(RESULTS/"regions.json", result)
    return result, frames, ref


def hero(replay_data, index, dark):
    stats, frames, ref = replay_data
    row = stats["steps"][index]
    t = row["seconds"]
    p = Panel(653, dark)
    p.header("Which part of the interaction can a sparse scan resolve?",
             "CoPc on Au(111)    /    Closest plane    /    Energy relative to the plane mean, in meV")
    p.label(1365, 33, f"{t:.0f} s   ·   {row['n']} readings", 26, p.blue, "right", True)
    p.line(34, 102, 1365, 102, p.grid, 5)
    p.line(34, 102, 34+1331*t/45, 102, p.blue, 5)
    u, sites = frames[index]
    for j, (values, title) in enumerate([(ref, "Dense reference"), (u, "Fixed scan  ·  seed 101")]):
        x = 57+j*434
        p.label(x, 143, title, 24, bold=True)
        p.image(x, 174, 360, values, [-110, 110], ticks=17)
        if j:
            xx, yy = zip(*sites)
            p.points(xx, yy, "#10172b", 7, edge="white")
        p.region(1)
        p.region(3)
    p.label(933, 143, "Center minus ring  ·  meV", 23, bold=True)
    p.axes(956, 186, 385, 308, [2, 48], [-17, 7], "Simulated time (s)")
    p.axis(p.x, tickvals=[5, 15, 25, 35, 45])
    p.axis(p.y, tickvals=[-15, -10, -5, 0, 5])
    p.curve([2, 48], [0, 0], p.dim, 1.5, "dot")
    p.curve([2, 48], [stats["reference"][1]]*2, p.gold, 3, "dash")
    take = stats["steps"][:index+1]
    p.curve([m["seconds"] for m in take], [m["mean"][1] for m in take], p.blue, 4, markers=11)
    p.label(918, 555, f"Reference  {stats['reference'][1]:+.2f}", 20, p.gold, bold=True)
    p.label(1358, 555, f"Six-run mean  {row['mean'][1]:+.2f}", 20, p.blue, "right", True)
    p.label(918, 590, f"{row['signs'][1]} of 6 runs agree on the sign", 23, bold=True)
    p.label(35, 631, f"XY in Å   ·   Dots: {len(sites)} readings at z = 0 Å   ·   Dashed circles: 1 and 3 Å radius   ·   Reference used only for scoring", 19, p.dim)
    return p


def signals():
    with h5py.File(REAL, "r") as f:
        return [(f[key][:, :, :301:10]*s, f[key][100, 100, :501]*s)
                for key, s in (("FrequencyShift", 1), ("Current", 1000))]


def dataset_view(data, idx, dark):
    p = Panel(620, dark)
    p.header("One molecule, two signals", "Each pixel is a measurement at a fixed height, not a surface height. The rings mark (10, 10) Å.")
    p.label(1363, 32, f"z = {idx/10:.1f} Å", 30, p.blue, "right", True)
    for j, (stack, profile) in enumerate(data):
        x = 59+j*460
        title, limits, color, ymin, ymax = (
            ("FM-AFM  /  frequency shift (Hz)", [-8, 2], p.blue, -7, .5),
            ("STM  /  tunneling current (pA)", [0, 100], p.gold, -3, 101))[j]
        p.label(x, 129, title, 22, bold=True)
        p.image(x, 161, 365, stack[:, :, idx], limits, HOT if j else COOL, field=True)
        p.points([10], [10], "#172033", 17, edge="white")
        top = 149 + 229*j
        p.label(975, top-21, f"{'I' if j else 'Δf'} at the marked site:  {profile[idx*10]:.2f} {'pA' if j else 'Hz'}",
                21, color, bold=True)
        p.axes(1000, top, 350, 155, [-.14, 5.03], [ymin, ymax], "Relative height (Å)" if j else "")
        p.curve(np.arange(501)/100, profile, color, 4)
        p.curve([idx/10]*2, [ymin, ymax], p.dim, 2, "dot")
        p.points([idx/10], [profile[idx*10]], color, 15, edge=p.fg)
    p.label(965, 590, "XY in Å   ·   fixed scales throughout", 18, p.dim)
    return p


def decision_frames():
    """Use one paired run for images; calculate the gap independently on all twelve."""
    from .decision_report import read_log
    d = read("decision")
    s = d["protocol"]
    seed = s["seeds"][0]
    ref = 1000*contrast(reference("real")["total"])[0]
    frames = []
    for k, n in enumerate((100, 200, 300)):
        fields = [(ref, [], [d["reference_meV"]["ring"]])]
        for method in ("fixed", "active"):
            prefix = read_log(method, seed, protocol(), s)[:n]
            pred = predict(method, prefix, instrument(REAL), grid(protocol()), [0])
            field = 1000*contrast(pred["total"])[0]
            gaps = [r["curve"][k]["gaps"]["ring"] for r in d["trials"] if r["method"] == method]
            np.testing.assert_allclose(region_differences(field)[1], gaps[0], atol=1e-7)
            fields.append((field, [(r.x, r.y) for r in prefix if r.z == 0], gaps))
        frames.append(fields)
    return frames


def decision_view(frames, k, dark):
    p = Panel(675, dark)
    p.header("Where should the microscope spend its next reading?",
             "Energy contrast at z = 0 Å   /   CoPc on gold   /   Dots show measured sites on this plane")
    p.label(1367, 33, f"{5*(k+1)} s   ·   {100*(k+1)} readings", 25, p.blue, "right", True)
    for i, (field, sites, gaps) in enumerate(frames[k]):
        x = 66+i*460
        title = ["Dense reference", "Fixed scan", "Active regional scan"][i]
        col = [p.fg, p.blue, p.gold][i]
        p.label(x, 126, title, 25, col, bold=True)
        p.image(x, 157, 350, field, [-110, 110], bar=True, ticks=17)
        for r in (1, 3):
            p.region(r)
        if sites:
            xx, yy = zip(*sites)
            p.points(xx, yy, "#10172b", 8, edge="white")
        p.label(x, 595, f"Center − ring: {np.mean(gaps):+.2f} meV", 23, col, bold=True)
        status = "Full stack · scoring only" if not i else (
            f"Sign agrees in {np.sum(np.array(gaps)>0)} of {len(gaps)} runs")
        p.label(x, 630, status, 21, p.dim)
    p.label(36, 664, "XY in Å  ·  Maps in meV, seed 2001  ·  Differences averaged over 12 noise runs  ·  Simulated time per scan",
            17, p.dim)
    return p


def packet(log, t, dark):
    """Completed readings only. Height rows are categorical to resolve the near planes."""
    p = Panel(575, dark)
    done = [r for r in log[:100] if r.seconds <= t+1e-8]
    p.header("Wait for a change in height, not for every pixel",
             "Fixed design   /   First 5 s of the scan   /   Only completed readings appear   /   Commanded positions")
    p.label(1365, 33, f"{t:.2f} s   ·   {len(done)} of 100", 25, p.blue, "right", True)
    p.label(87, 130, "Sites in the current plane", 22, bold=True)
    p.label(519, 130, "Height (Å)", 22, bold=True)
    p.label(749, 130, "◆  First at height: 135 ms", 21, p.gold, bold=True)
    p.label(1080, 130, "●  Lateral: 35 ms", 21, p.blue, bold=True)
    p.axes(82, 164, 325, 325, [0,20], [0,20], "x (Å)", "y (Å)")
    plane = [r for r in done if r.z == done[-1].z]
    p.curve([r.x for r in plane], [r.y for r in plane], p.dim, 1.7, "dot")
    for r in plane:
        first = r.dwell > .1
        p.points([r.x], [r.y], p.gold if first else p.blue, 15,
                 symbol="diamond" if first else "circle", edge=p.fg if r==plane[-1] else None)
    p.label(434, 528, f"z = {plane[-1].z:g} Å", 19, p.gold, "right", True)
    p.axes(563, 164, 770, 325, [0,5.08], [-.6,14.6], "Time since start (s)")
    p.axis(p.y, tickvals=list(range(15)), ticktext=[f"{z:g}" for z in LEVELS])
    p.curve([t,t],[-.5,14.5],p.dim,2,"dot")
    for first in (True,False):
        points = [r for r in done if (r.dwell > .1)==first]
        p.points([r.seconds for r in points], [list(LEVELS).index(r.z) for r in points],
                 p.gold if first else p.blue, 11 if first else 6,
                 symbol="diamond" if first else "circle")
    return p


def dynamics(dark):
    p = Panel(525, dark)
    p.header("A reading taken too soon still remembers the previous site",
             "Three simulated steps   /   Difference between the drive frequency shift and its equilibrium value")
    steps = read("instrument")["steps"]
    for i, (name, label) in enumerate([("XY", "Lateral move"), ("up", "Raise the tip"), ("down", "Lower the tip")]):
        x = 81+i*458
        a = steps[name]
        t = a["sustained_within_35mHz_ms"]
        err = abs(np.array(a["drive_hz"])-a["target_hz"])
        p.label(x, 130, label, 23, bold=True)
        p.axes(x, 165, 365, 245, [0, 250], [-3.6, 1.0], "Dwell (ms)")
        p.axis(p.y, type="log", tickvals=[.001,.01,.1,1,10], ticktext=[".001",".01",".1","1","10"])
        p.curve([0, 250], [.035]*2, p.gold, 2, "dash")
        p.curve(np.arange(1, len(err)+1)*10, np.maximum(err, .0003), p.blue, 3, markers=6)
        p.points([t], [max(err[int(t/10)-1], .0003)], p.gold, 13, edge=p.fg)
        p.label(x+175, 483, f"Stays within 0.035 Hz from {t} ms", 19, p.gold, "center", True)
    p.label(30, 512, "Absolute error in Hz · log scale, clipped below 0.0003 Hz · sampled every 10 ms · these are examples, not hardware limits", 16, p.dim)
    return p


def curves(groups, dark):
    p = Panel(816, dark)
    p.header("How much error remains at the same cost?",
             "CoPc on gold   /   Mean of six noise runs   /   Vertical bars: one run-to-run SD   /   Lower is better")
    methods = ["raster", "uniform", "fixed", "adaptive"]
    labels = ["Settled raster", "Uniform", "Fixed", "Adaptive", "Error limit"]
    colors = [p.dim, p.gold, p.blue, p.pink, p.fg]
    offsets = [124, 405, 641, 856, 1115]
    symbols = ["square", "triangle-up", "diamond-open", "circle"]
    for i, (label, color) in enumerate(zip(labels, colors)):
        x = offsets[i]
        p.line(x-43, 119, x-10, 119, color, 4)
        p.label(x,119,label,20, color, bold=True)
    for j, (metric, title, limit) in enumerate([("total","Total potential",50),("near_contrast","Near-surface contrast",12.5)]):
        for a, (cost, title_x, end) in enumerate([("seconds","Simulated time (s)",45),("n","Readings",900)]):
            x, y = 99+a*686, 192+j*307
            p.label(x,y-26, title+"  ·  RMSE (meV)", 22, bold=True)
            p.axes(x,y,575,200, [0,end*1.035],[2,124],title_x)
            p.axis(p.y, tickvals=[12.5, 30, 50, 75, 100] if j else [10,30,50,75,100])
            p.curve([0,end], [limit]*2, p.fg, 1.8,"dash")
            for i, method in enumerate(methods):
                v = groups["real/noisy/"+method]["curve"]
                p.add(go.Scatter(x=[k[cost] for k in v],y=[k[metric] for k in v],
                        mode="lines+markers",line=dict(color=colors[i],width=3),
                        marker=dict(color=colors[i], symbol=symbols[i],size=15 if i==2 else 8,
                                    line=dict(width=2, color=colors[i])),
                        error_y=dict(type="data", array=[k[metric+"_sd"] for k in v], width=3, thickness=1.5)))
    p.label(35,791,"We score the full trajectories offline, even beyond the adaptive stop. Fixed and adaptive curves largely overlap.",19,p.dim)
    return p


def components(fields, dense, caption, dark):
    p = Panel(1040, dark)
    p.header("Which part of the energy is a local interaction?", caption+"   /   XY in Å   /   All energy scales in meV")
    for i in range(3):
        y = 164+i*276
        p.label(10,y+97,f"{i} Å",19,bold=True)
        a = fields["total"][i]*1000
        ref = dense[i]*1000
        limits = (10*np.floor(min(a.min(),ref.min())/10),10*np.ceil(max(a.max(),ref.max())/10))
        for j, (label, values, lim, cmap) in enumerate([
            ("Dense reference", ref, limits, COOL), ("Estimated U", a, limits, COOL),
            ("Corner background", fields["bulk"][i]*1000, limits, COOL),
            ("Local residual", fields["apex"][i]*1000, [-110,110], ENERGY),
            ("95% half-width", fields["sd"][i]*1960, [0,70], HOT)]):
            x = 94+267*j
            if not i:
                p.label(x+99,126,label,20,anchor="center",bold=True)
            p.image(x,y,198,values,lim,cmap,ticks=15)
            if j==2:
                p.label(x+99,y+99,f"{values.mean():.1f}",20,"white" if values.mean()<np.mean(lim) else "#10172b","center",True)
    p.label(31,1013,"Each row has its own total-energy scale. The residual is not a pure apex measurement. Intervals refer only to total U.",19,p.dim)
    return p


def residuals(fields, dense, dark):
    p = Panel(902,dark)
    p.header("The weak contrast above the molecule is hard to recover",
             "Adaptive stop   /   Seed 101   /   Plane means removed   /   XY in Å, energy in meV")
    for row, i in enumerate((0,3)):
        a, b = (contrast(u)[i]*1000 for u in (dense, fields["total"]))
        lim = 5*np.ceil(max(abs(v).max() for v in (a,b,b-a))/5)
        for j, field in enumerate((a,b,b-a)):
            x, y = 154+435*j, 160+365*row
            if not row:
                p.label(x+147,120,["Dense contrast","Estimated contrast","Estimate − dense"][j],23,anchor="center",bold=True)
            if not j:
                p.label(13,y+145,f"z = {0 if not row else 4} Å",21,bold=True)
            p.image(x,y,296,field,[-lim,lim])
    return p


def allocation(log, fixed, dark):
    p = Panel(605,dark)
    p.header("At the automatic stop, the two scans had spent their readings differently",
             "25 simulated seconds   /   500 readings each   /   Seed 101   /   Adaptive sites below, colored by acquisition time")
    for j, z in enumerate([0,2.3]):
        pts = [r for r in log if r.z == z]
        x = 56+423*j
        p.label(x,132,f"z = {z:g} Å   ·   {len(pts)} sites",23,bold=True)
        p.axes(x,164,342,342,[0,20],[0,20],"x (Å)","y (Å)" if not j else "")
        p.add(go.Scatter(x=[r.x for r in pts], y=[r.y for r in pts],mode="markers",
                         marker=dict(size=11,color=[r.seconds for r in pts], cmin=0,cmax=25,
                                     colorscale=[BLUE, VIOLET, PINK, ORANGE, GOLD])))
    p.label(46,581,"Blue: first readings    /    Amber: last readings",18,p.dim)
    p.label(917,132,"Fixed",22,p.blue,bold=True)
    p.label(1040,132,"Adaptive",22,p.gold,bold=True)
    p.axes(957,154,390,370,[0,90],[14.5,-.5],"Readings","z (Å)",ticks=16)
    p.axis(p.y,tickvals=list(range(len(LEVELS))),ticktext=[f"{z:g}" for z in LEVELS],showgrid=False)
    for data,c in ((fixed,p.blue),(log,p.gold)):
        p.add(go.Bar(y=np.arange(len(LEVELS)),x=[sum(r.z==z for r in data) for z in LEVELS],
                     marker_color=c,orientation="h"))
    return p


def gap_chart(dark):
    d = read("decision")
    p = Panel(557, dark)
    p.header("Changing only the sites changes the answer",
             "300 readings in 15 simulated seconds   /   12 new paired noise runs   /   Same heights, waiting times and estimator")
    methods = ["fixed","sobol","targeted","active"]
    for i, (label, key, limits) in enumerate([("Center − ring  ·  meV","ring",[-5,5]),
                                            ("Near-surface contrast RMSE  ·  meV","near_contrast",[11.9,14.3])]):
        x = 210+i*625
        p.label(x,138,label,23,bold=True)
        p.axes(x,173,505,265,limits,[-.6,3.55],ticks=18)
        p.axis(p.y,showgrid=False,showticklabels=False)
        target = d["reference_meV"]["ring"] if not i else 12.5
        p.curve([target]*2,[-.6,3.55],p.gold,2,"dash")
        if not i:
            p.curve([0,0],[-.6,3.55],p.dim,2,"dot")
        p.label(x,490,["Dashed: dense reference  +3.41","Dashed: project limit  12.50"][i],20,p.gold,bold=True)
        for j, m in enumerate(methods):
            c = [p.blue,VIOLET,p.pink,p.gold][j]
            points = [r["curve"][-1] for r in d["trials"] if r["method"]==m]
            values = [(r["gaps"] if not i else r)[key] for r in points]
            y = 3-j
            if not i:
                p.label(187,173+265*(3.55-y)/4.15,["Fixed","Space-filling","Geometric","Active"][j],21,p.fg,"right",True)
            p.points(values,y+np.linspace(-.25,.25,len(values)), c,9)
            p.points([np.mean(values)],[y],c,16,symbol="diamond",edge=p.fg)
    p.label(31,533,"Each dot is one simulated run. Diamonds are means. A positive difference means the center has higher energy than the ring.",19,p.dim)
    return p


def balance(dark):
    p = Panel(550, dark)
    p.header("Can a smaller diversion recover both answers?",
             "Each design spends 300 readings in 15 s   /   Same 12 new noise seeds per design   /   Six near-surface planes")
    arms = list(read("balance")["summary"].values())
    xs = [a["local_reads"] for a in arms]
    p.label(75, 132, "Successful runs out of 12", 23, bold=True)
    p.label(759, 132, "Near-surface contrast RMSE  ·  meV", 23, bold=True)
    for j, left in enumerate((76, 760)):
        p.axes(left, 193, 568, 236, [-9, 81], [0, 13] if not j else [12.23, 13.8],
               "Readings reserved for local comparisons")
        p.axis(p.x, tickvals=xs, showgrid=False)
        if not j:
            p.axis(p.y, tickvals=[0, 3, 6, 9, 12])
            for k, (title, values, c) in enumerate((
                    ("Correct sign", [a["ring"]["sign_correct"] for a in arms], p.gold),
                    ("Map passes", [a["passed"] for a in arms], p.blue),
                    ("Both", [a["joint"] for a in arms], p.pink))):
                p.label(left+184*k, 166, title, 21, c, bold=True)
                p.add(go.Bar(x=xs, y=values, marker_color=c))
        else:
            p.label(left, 166, "Mean ± one SD", 20, p.blue, bold=True)
            p.label(left+255, 166, "Dashed: 12.5 meV limit", 20, p.gold, bold=True)
            p.curve([-9, 81], [12.5, 12.5], p.gold, 2, "dash")
            p.add(go.Scatter(x=xs, y=[a["near_contrast"] for a in arms], mode="markers",
                             marker=dict(size=14, color=p.blue),
                             error_y=dict(type="data", array=[a["near_contrast_sd"] for a in arms],
                                          color=p.blue, thickness=3)))
    p.label(31, 524, "Only one run passed both tests, with no reserved readings. The other allocations missed the contrast limit, not the total-energy limit.", 19, p.dim)
    return p


def stress(dark):
    p = Panel(565,dark)
    p.header("A better background model depends on what the tip actually sees",
             "Apex RMSE in meV   /   Fixed scan   /   300 readings in 15 s   /   Six runs on each synthetic surface")
    groups = read("robustness")["groups"]
    for j,(title, surface, key) in enumerate([("Uniform background","synthetic","apex"),
                                  ("Structured background","structured","apex"),
                                  ("Same data, different label","structured","reassigned_apex")]):
        models = groups[surface+"/noisy"]["curve"][0]["models"]
        x = 69+458*j
        p.label(x,142,title,22,bold=True)
        p.axes(x,182,365,245,[-.55,2.55],[0,42])
        p.axis(p.x,tickvals=[0,1,2],ticktext=["Corners","Tilt","Range"],showgrid=False)
        values=[models[m][key] for m in ("cubic","tilted","range")]
        p.add(go.Bar(x=[0,1,2],y=values,marker_color=[BLUE,VIOLET,GOLD], width=.59,
                     text=[f"{v:.2f}" for v in values],textposition="outside",textfont=dict(size=19,color=p.fg)))
    p.label(35,496,"The last two panels use identical observations. Assigning the broad metal–molecule term to the apex instead of the bulk",20,p.dim)
    p.label(35,528,"reverses the ranking. A good total-energy map cannot, by itself, identify the physical source of each contribution.",20,p.dim)
    return p


def save_movie(name, frames, times, dark):
    """Encode actual Plotly snapshots, with no interpolation between observations."""
    names = [RUNS/f"{name}-{int(dark)}-{i:02d}.png" for i in range(len(frames))]
    export(zip(frames, names))
    palette_frames = []
    for path in names:
        with Image.open(path) as im:
            # Quantize frames separately: a shared palette clipped low-intensity STM data.
            palette_frames.append(im.convert("RGB").quantize(colors=256, dither=Image.Dither.NONE))
    palette_frames[0].save(theme_name(name,dark,"gif"),save_all=True,
                           append_images=palette_frames[1:],duration=times,loop=0,optimize=False,disposal=2)


def animations():
    r = replay(read("metrics")["groups"])
    frames = decision_frames()
    data = signals()
    fixed = load_log(("real", "noisy", SEED, "fixed"))[0]
    for dark in (True,False):
        save_movie("packet", [packet(fixed,i/4,dark) for i in range(1,21)],
                   [250]*19+[1400], dark)
        save_movie("decision", [decision_view(frames,i,dark) for i in range(3)], [1600,1800,3900], dark)
        save_movie("scan", [hero(r,i,dark) for i in range(9)], [1300,900,2800]+[600]*5+[2200], dark)
        save_movie("signals", [dataset_view(data,i,dark) for i in range(0,31,2)], [1900]+[190]*14+[1200], dark)


def render(groups):
    """Primary benchmark figures; does not depend on later experiments."""
    p = protocol()
    a, decisions = load_log(("real", "noisy", SEED, "adaptive"))
    n = next((d["packet"]*p["packet_count"] for d in decisions if d["stop"]), len(a))
    f = load_log(("real", "noisy", SEED, "fixed"))[0]
    xy, hs = grid(p), p["heights_A"]
    dense = reference("real")["total"]
    estimate = predict("adaptive", a[:n], instrument(REAL), xy, hs)
    primary = predict("fixed", f[:300], instrument(REAL), xy, hs)
    np.savez_compressed(RUNS/"example.npz", xy_A=xy, heights_A=hs, dense_eV=dense,
                        **{k+"_eV": estimate[k] for k in ("total","bulk","apex","sd")})
    data = signals()
    pairs = []
    for dark in (True,False):
        panels = dict(cost=curves(groups,dark), dataset=dataset_view(data,0,dark),
                      dynamics=dynamics(dark), sampling=allocation(a[:n],f[:n],dark),
                      fixed=components(primary,dense,"Fixed scan   /   15 s   /   Seed 101",dark),
                      maps=components(estimate,dense,f"Adaptive stop   /   {a[n-1].seconds:.0f} s   /   Seed 101",dark),
                      contrast=residuals(estimate,dense,dark))
        pairs.extend((panel,theme_name(name,dark)) for name,panel in panels.items())
    export(pairs)


def supplementary():
    frames = decision_frames()
    pairs = []
    for dark in (True, False):
        for name, panel in (("decision",decision_view(frames,2,dark)),
                            ("gaps",gap_chart(dark)), ("stress",stress(dark)),
                            ("balance",balance(dark))):
            pairs.append((panel,theme_name(name,dark)))
    export(pairs)
