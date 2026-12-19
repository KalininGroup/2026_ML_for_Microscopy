"""Team Eureka 2.7 offline experiment runner and interactive AFM line viewer."""
import argparse
from pathlib import Path
import numpy as np
from twin import Settings, scan
from experiments import landscape, run


def viewer():
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, RadioButtons, Slider

    x,h = landscape()
    fig,(az,af)=plt.subplots(2,1,sharex=True,figsize=(11.5,7))
    fig.subplots_adjust(left=.10,right=.71,top=.87,bottom=.12,hspace=.2)
    fig.suptitle("Team Eureka   /   AFM digital twin     •     Challenge 2.7",x=.09,ha="left")
    mode=RadioButtons(fig.add_axes([.77,.74,.19,.13]),["contact","tapping"])
    fields=[("Cycles / px",1,24,8,1),("Right E* (GPa)",.5,4,3,.1),
            ("Adhesion (nN)",0,.8,.3,.05),("Load (nN)",.5,5,2,.1),
            ("Tap ratio",.65,.95,.8,.01),("Ki (/s)",3000,14000,9000,500)]
    sliders=[]
    for i,(name,lo,hi,initial,step) in enumerate(fields):
        ctrl=Slider(fig.add_axes([.77,.65-i*.093,.17,.03]),"",lo,hi,valinit=initial,valstep=step)
        fig.text(.77,.688-i*.093,name,fontsize=10)
        sliders.append(ctrl)
    button=Button(fig.add_axes([.77,.065,.18,.07]),"Run scan",color="#c7f0e9")
    def update(_):
        cycles,mod,adh,load,ratio,ki=[float(c.val) for c in sliders]
        cfg=Settings(mode=mode.value_selected,cycles=int(cycles),load_nN=load,ratio=ratio,ki_hz=ki)
        r=scan(h,np.where(x<160,.5,mod),adh,cfg)
        for ax in (az,af):
            ax.clear()
            ax.axvspan(160,320,color="#edf4fd")
            ax.grid(axis="y",alpha=.2)
            ax.set_xlim(0,320)
        az.plot(x,h,"--",color="#30354d",label="True height")
        az.plot(x,r['z_nm']-r['z_nm'][0],color="#008d83",lw=2,label="Relative scanner height")
        az.set_ylabel("Height (nm)")
        az.legend(loc="upper left",fontsize=9)
        af.plot(x,r["peak_nN"],color="#c55325",label="Peak force")
        af.plot(x,r["mean_nN"],color="#244679",label="Last cycle mean")
        af.set_ylabel("Force (nN)")
        af.set_xlabel("Position (nm)     /     shaded half uses the selected modulus")
        af.legend(loc="upper left",fontsize=9)
        az.set_title(f"{cfg.mode.capitalize()}   |   {10*cycles:g} µs/pixel   |   {200/cycles:.1f} µm/s",loc="left",fontsize=11)
        fig.canvas.draw_idle()
    button.on_clicked(update)
    update(None)
    plt.show()


def plot(d,filename):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11.4,5.1),layout="constrained")
    for ax,(key,title) in zip(axes.flat,[('raster','True height'),('image16_1','1 nN contact scan'),
                                       ('image16_4','4 nN contact scan'),('relief16','Two-load estimate')]):
        im=ax.imshow(d[key],cmap="magma",vmin=-.03,vmax=1.06,interpolation="nearest")
        ax.set_title(title,loc="left")
        ax.set_axis_off()
    fig.colorbar(im,ax=axes,label="Relative height (nm)",shrink=.87)
    fig.suptitle("One raised feature, one flat stiff disk    /    16 cycles per pixel")
    fig.savefig(filename,dpi=140)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explore",action="store_true",help="open interactive line viewer")
    parser.add_argument("--output",default="results",help="experiment output directory")
    args=parser.parse_args()
    if args.explore:
        viewer()
    else:
        data,metrics=run(args.output)
        plot(data,Path(args.output)/"comparison.png")
