"""Shared figure style for PhysSTEM-Recon (static light-mode figures).
Categorical slots in fixed order (validated reference palette): blue, orange, aqua, yellow, magenta, green, violet, red.
Text inks #191919 / #666666; recessive grid; one axis per chart; units on every axis."""
import json
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]/'FINAL_SUBMISSION'/'03_RESULTS_AND_FIGURES'
FIG=ROOT/'figures';SRC=ROOT/'source_data';CAP=ROOT/'figure_captions'
for d in (FIG,SRC,CAP):d.mkdir(parents=True,exist_ok=True)
C=dict(blue='#257de0',orange='#f47230',aqua='#00b894',yellow='#f2a600',magenta='#ee7fac',green='#008a17',violet='#6a4ce2',red='#ec4647')
CAT=list(C.values());TXT='#191919';TXT2='#666666';GRID='#e5e5e5';NEUTRAL='#9c9c9c'
BLUE_RAMP=['#cfe3fa','#9cc6f3','#64a5ea','#257de0','#1a5fae','#11427a']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'axes.edgecolor':TXT2,
    'axes.labelcolor':TXT,'xtick.color':TXT2,'ytick.color':TXT2,'text.color':TXT,'axes.grid':True,'grid.color':GRID,
    'grid.linewidth':0.6,'axes.axisbelow':True,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'figure.dpi':100,'savefig.bbox':'tight','pdf.fonttype':42})
def save(fig,name,caption,sources):
    fig.savefig(FIG/f'{name}.png',dpi=300);fig.savefig(FIG/f'{name}.pdf');plt.close(fig)
    (CAP/f'{name}.md').write_text(f'# {name}\n\n{caption}\n\n**Source data / provenance:** '+'; '.join(sources)+'\n')
def panel(ax,letter):ax.text(-0.12,1.06,letter,transform=ax.transAxes,fontsize=11,fontweight='bold',va='bottom')
