"""Diagnostic plots from saved, disjoint check columns. No refit."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

INK = '#102e43'
MUTED = '#496477'
RED = '#ae351c'
BLUE = '#006975'
DIVERGING = LinearSegmentedColormap.from_list('signed', ['#174796','#61a8c7','#fbf9f1','#f99459','#a22126'])


def render(result, out):
    plt.rcParams.update({'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': MUTED,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'font.size': 11,
                         'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                         'axes.spines.right': False})
    e = np.array(result['energy_meV'])
    u = np.array(result['target_nu'])
    rows = result['rows']
    fig, grid = plt.subplots(3, 3, figsize=(13, 10))
    fig.subplots_adjust(left=.18, right=.9, bottom=.115, top=.825, wspace=.10, hspace=.19)
    fig.text(.045, .95, 'Graphene cascades  /  Experimental checks', weight='bold', size=21)
    fig.text(.045, .91, 'Each fit uses 16 outer gate columns. Maps show 33 separate columns per sample on a common scale.', color=MUTED, size=13)
    for i, (name, r) in enumerate(rows.items()):
        pos = grid[i, 0].get_position()
        y = (pos.y0+pos.y1)/2
        fig.text(.045, y+.038, name, size=16, weight='bold')
        p = r['parameters']
        fig.text(.045, y-.048, f"θ  {p['theta']:.2f}°\nε  {p['eps']:g}\nw₀/w₁  {p['w0w1']:.1f}", linespacing=1.6)
        for j, (field, title) in enumerate([('observed','Measured'), ('predicted','Best grid fit'), ('signed','Measured − fit')]):
            ax = grid[i,j]
            # Cell edges are midpoints of adjacent target fillings. No smoothing.
            mesh = ax.pcolormesh(e, u, np.array(r[field]), cmap=DIVERGING,
                                 shading='nearest', vmin=-3, vmax=3)
            ax.set(xticks=[-24,-12,0,12,24], yticks=[-2,-1,0,1,2])
            ax.tick_params(labelbottom=i==2, labelleft=j==0, length=3)
            if i==0:
                ax.set_title(title, fontsize=14, weight='bold', pad=12, color=INK)
            if j==2:
                ax.add_patch(Rectangle((-9,-1.02),18,2.04,lw=1.4,edgecolor=INK,facecolor='none'))
    fig.text(.54, .062, 'Aligned energy (meV)', ha='center', size=12)
    fig.text(.133, .465, 'Target filling ν', rotation=90, ha='center', va='center', size=12)
    bar = fig.colorbar(mesh, cax=fig.add_axes([.922,.25,.013,.44]), extend='both')
    bar.set_label('Detrended log signal (dimensionless)', labelpad=9)
    fig.text(.045,.018, 'Boxes mark |ν| ≤ 1 and |energy| ≤ 8 meV. Colors saturate at ±3. Published data from Wong (2020), Choi and Oh (2021).', size=10, color=MUTED)
    fig.savefig(out/'maps.png', dpi=165)
    plt.close(fig)

    fig, (ax, bx) = plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={'width_ratios':[1.4,1]})
    fig.subplots_adjust(left=.085,right=.96,top=.75,bottom=.22,wspace=.31)
    fig.text(.045,.90,'Failure near charge neutrality',weight='bold',size=21)
    fig.text(.045,.835,'The closest library spectrum misses the low-energy signal on separate gate columns.',color=MUTED,size=13)
    r = rows['Wong']
    i = int(np.argmin(abs(u)))
    ax.axvspan(-8,8,facecolor='#f6eadb')
    ax.axhline(0,color='#c1ccd3',lw=1)
    for field,label,color in [('observed','Wong, measured',BLUE),('predicted','Grid fit',RED)]:
        ax.plot(e,r[field][i],linewidth=2.4,color=color,label=label,marker='o',ms=3)
    ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=10)
    bottom,top=ax.get_ylim()
    ax.set_ylim(bottom, top+.24*(top-bottom))
    ax.set(xlabel='Aligned energy (meV)',ylabel='Detrended log signal',xticks=[-24,-16,-8,0,8,16,24],xlim=(-28,28))
    ax.set_title(f"Nearest column to ν = 0  (ν = {r['check_nu'][i]:.3f})",loc='left',weight='bold',size=12,color=INK,pad=10)
    values=[row['rms']['center_low'] for row in rows.values()]
    maximum=result['historical_max']['center_low']
    bars=bx.barh(list(rows)+['Sim. max'],values+[maximum],color=[BLUE]*3+['#899da9'],height=.58)
    bx.bar_label(bars,fmt='%.3f',padding=6)
    bx.invert_yaxis()
    bx.set_xlim(0, 1.24*max(values+[maximum]))
    bx.set_xlabel('Root mean square residual')
    bx.set_title('All check points in the box',loc='left',weight='bold',size=12,color=INK,pad=10)
    fig.text(.045,.052,'Shading marks ±8 meV. The box spans |ν| ≤ 1 in that band. Sim. max is the largest error among 72 prior simulations.',color=MUTED,size=10)
    fig.savefig(out/'failure.png', dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    import sys, json
    from pathlib import Path
    dest = Path(sys.argv[1]).resolve()
    render(json.loads((dest/'real.json').read_text()), dest)
