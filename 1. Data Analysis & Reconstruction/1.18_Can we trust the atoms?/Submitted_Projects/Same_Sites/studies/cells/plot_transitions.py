"""Descriptive transition plot. No detector inference or tuning."""
from pathlib import Path
import json
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
p=Path(__file__).parent.resolve()
res=json.loads((p/'Transitions.json').read_bytes())
ink='#143639';slate='#3c5658';gold='#bd502d';teal='#087269'
fig=Figure(figsize=(14,7.3),facecolor='#f8f6f1')
FigureCanvasAgg(fig)
def t(x,y,z,sz=13,c=ink,b=False,align='left'):
    fig.text(x,y,z,fontsize=sz,color=c,fontweight='bold'if b else 'normal',ha=align)
t(.043,.934,'SAME SITES     /     1.18      •      EXPLORATORY CHECK',11,teal,True)
t(.043,.854,'Would a change of nearest corner warn us?',24,b=True)
t(.043,.802,'Count a loss only when the raw displacement was within 10 pm of its fitted reference and the filtered one fell outside.',13)
a=res['unet_all_10']['counts']
x=.051;w=.898
t(x,.715,f"U-Net    /    {a['n']:,} cells kept all five sites    /    {a['lost']} crossed out of tolerance",14,b=True)
ax=fig.add_axes([x,.608,w,.072]);ax.axis('off');ax.set_xlim(0,a['lost']);ax.set_ylim(-.5,.5)
ax.barh([0],[a['stable_loss']],height=1,color=gold)
ax.barh([0],[a['lost_with_switch']],left=[a['stable_loss']],height=1,color=ink)
t(x,.556,f"{a['stable_loss']} losses with the same closest corner",14,gold,True)
t(x+w,.556,f"{a['lost_with_switch']} with a switch",14,ink,True,'right')
t(x,.493,'Without the coarser field, 158 of 165 losses still kept the same closest corner.',12,slate)
t(x,.398,'Compare the same 2,112 cells recovered by both detectors',15,b=True)
t(x,.345,'Raw pass → filtered fail',12,gold,True)
t(.38,.345,'Raw fail → filtered pass',12,teal,True)
t(.70,.345,'Net change in passes',12,ink,True)
for tag,y in [('unet',.264),('starter',.187)]:
    v=res[tag+'_both_10']['counts'];k=v['gained']-v['lost']
    t(x,y,('U-Net' if tag=='unet'else 'Starter'),14,b=True)
    t(.208,y,str(v['lost']),16,gold,True)
    t(.489,y,str(v['gained']),16,teal,True)
    t(.78,y,f'{k:+d}',16,ink,True)
t(x,.100,'The common subset excludes missing or misassigned sites. At 5 and 20 pm the U-Net net change on that subset was positive.',11,slate)
t(x,.048,'Sm-BFO  •  13 windows in one library  •  Source data from Ghosh et al., Zenodo 4555979  •  The tolerances are study choices.',10,slate)
fig.savefig(p/'Transitions.png',dpi=108)