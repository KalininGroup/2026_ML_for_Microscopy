"""Launch from Live DIC with python -m semlive."""
import argparse
from pathlib import Path
import math
import sys
import queue
import threading
from motion import ROOT
from .display import LAYERS,FEATURES,panel,overlay,limits,auto_limits
from .stream import run


def options(argv=None):
    p=argparse.ArgumentParser(description='Monitor a folder of individual SEM images using S1 and Q3.')
    p.add_argument('folder',type=Path,nargs='?',help='Image directory. Omit for setup dialog.')
    p.add_argument('--reference',type=Path,help='Explicit unloaded image. Otherwise first in natural filename order.')
    p.add_argument('--pattern',default='*',help='Filename wildcard, for example scan*.tif')
    p.add_argument('--mask',type=Path,help='Full-size binary reference mask, nonzero is included')
    p.add_argument('--csv',type=Path,help='Metadata table keyed by file including extension')
    p.add_argument('--pixel-um',type=float)
    p.add_argument('--roi',nargs=4,type=int,metavar=('X','Y','W','H'))
    p.add_argument('--feature',nargs=3,type=int,metavar=('X','Y','RADIUS'),help='Reference-coordinate feature trace, px')
    p.add_argument('--no-auto-texture',action='store_false',dest='auto_texture',
                   help='Disable full-frame reference background detection in incremental mode')
    p.add_argument('--incremental',action='store_true',help='Use trusted keyframes and compose motion')
    p.add_argument('--check-every',type=int,default=5,help='Direct reference audit interval')
    p.add_argument('--scan',choices=['off','flag','correct'],default='flag')
    p.add_argument('--search',type=int,default=96,help='Fast translation radius in px. Spatial recovery searches the full target.')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--settle',type=float,default=.4,help='Wait for unchanged size and write time, seconds')
    p.add_argument('--strain-radius',type=int,default=2)
    p.add_argument('--strain-shape',choices=['square','circle'],default='square')
    p.add_argument('--view-map',choices=LAYERS,help='Initial map for viewing or replay')
    p.add_argument('--recheck',action='store_true',help='Also fit local affine DIC from the CNN field')
    p.add_argument('--fixed-maps',action='store_true',help='Start with fixed colour limits')
    p.add_argument('--fixed-graphs',action='store_true',help='Use fixed confidence and shear axes')
    p.add_argument('--strain-limit',type=float,default=.04)
    p.add_argument('--disp-limit',type=float,default=8)
    p.add_argument('--output',type=Path,default=ROOT/'review'/'sessions')
    p.add_argument('--plane-strain',action='store_true',help='Export optional plane-strain equivalent')
    p.add_argument('--review',action='store_true',help='Open an existing results folder with timeline.csv')
    p.add_argument('--once',action='store_true',help='Finish after the queue drains')
    p.add_argument('--headless',action='store_true')
    p.add_argument('--snapshots',action='store_true',help='Save dashboard PNGs. Adds display time.')
    o=p.parse_args(argv)
    if not o.folder and o.headless:
        p.error('Choose an input folder')
    if not o.folder:
        from .setup import choose
        if not choose(o):
            sys.exit(0)
    for k in ('folder','reference','output','mask','csv'):
        if getattr(o,k):
            setattr(o,k,getattr(o,k).resolve())
    if o.review:
        if o.headless or not (o.folder/'timeline.csv').is_file():
            p.error('Review requires a saved session directory and desktop mode')
        o.once=True
    if not o.folder.is_dir() or o.output==o.folder:
        p.error('Choose an existing folder and a different output location')
    for f in (o.mask,o.reference):
        if f and not f.is_file():
            p.error(f'Missing file {f}')
    if o.reference and o.reference==o.mask:
        p.error('Mask cannot be the reference')
    for v in (o.strain_radius,o.pixel_um,o.strain_limit,o.disp_limit,o.threads,o.search,o.settle,o.check_every):
        if v is not None and (not math.isfinite(v) or v<=0):
            p.error('Scale, threads, search and settle time must be positive')
    return o


class Listener:
    def __init__(self,opts,ui=None):
        self.opts=opts
        self.ui=ui
        self.history=[]
        self.number=0

    def __call__(self,info,f,a,b):
        if info['state']=='WAITING':
            print('Saving to',info['folder'],flush=True)
        else:
            self.history=(self.history+[info])[-100:]
            self.number+=1
            print(info['file'],info['state'],info.get('event',''),info.get('detail',''),flush=True)
            if self.opts.snapshots:
                bounds=None if self.opts.fixed_maps else auto_limits(f,0,self.opts.strain_limit,self.opts.disp_limit)
                panel(info,f,a,b,self.history,limit=self.opts.strain_limit,disp=self.opts.disp_limit,
                      bounds=bounds,auto_graphs=not self.opts.fixed_graphs,show_feature=self.opts.feature is not None).save(
                    info['folder']/f'{self.number:06d}.png')
        if self.ui is not None:
            # The display may skip ahead, scientific output is archived for every frame.
            if self.ui.full():
                try:
                    self.ui.get_nowait()
                except queue.Empty:
                    pass
            self.ui.put((info,f,a,b,self.history))


def gui(opts,probe=None):
    import csv,time,gc
    gc.collect()  # Release prior Tk objects on the UI thread before starting inference.
    import tkinter as tk
    from tkinter import ttk,messagebox
    from PIL import ImageTk
    import os
    app=tk.Tk()
    app.title('SEM Live   |   '+str(opts.folder))
    w=min(app.winfo_screenwidth()-60,1260)
    h=min(app.winfo_screenheight()-120,890)
    app.geometry(f'{w}x{h}')
    app.configure(bg='#eef3f4')
    bar=ttk.Frame(app,padding=7)
    bar.pack(fill='x')
    from .map_menu import MapMenu
    view=MapMenu(bar,opts.view_map,lambda: refresh_scale())
    controls=ttk.Frame(app,padding=(7,0,7,5))
    controls.pack(fill='x')
    enabled={bit:tk.BooleanVar(value=bit!=8) for bit,_,_ in FEATURES}
    opacity=tk.DoubleVar(value=.66)
    feature_opacity=tk.DoubleVar(value=.85)
    ranges={}
    auto_maps=tk.BooleanVar(value=not opts.fixed_maps)
    auto_graphs=tk.BooleanVar(value=not opts.fixed_graphs)
    origin=tuple((opts.roi or (0,0))[:2])
    feature=opts.feature
    legacy_center=False
    if opts.review:
        import json
        config=opts.folder/'run.json'
        if config.exists():
            metadata=json.loads(config.read_text(encoding='utf-8-sig'))
            feature=metadata.get('feature')
            origin=tuple((metadata.get('roi') or (0,0))[:2])
            if feature and 'feature_selected' not in metadata and metadata.get('roi'):
                x,y,width,height=metadata['roi']
                legacy_center=feature==[x+width//2,y+height//2,min(80,min(width,height)//3)]
    show_feature=tk.BooleanVar(value=feature is not None and not legacy_center)
    from .inspect_feature import statistics,archived,locate
    selection=tuple(feature) if show_feature.get() else None
    original=tuple(feature) if feature else None
    radius=tk.StringVar(value=str(feature[2] if feature else 80))
    cache={}
    frozen={}
    pending=None
    dragging=False
    def map_range():
        mode=view.current()
        if auto_maps.get() and last:
            return auto_limits(last[1],mode,opts.strain_limit,opts.disp_limit)
        return ranges.get(mode,limits(mode,opts.strain_limit,opts.disp_limit))
    def settings():
        return (view.current(),opts.strain_limit,opts.disp_limit,
                sum(bit for bit,v in enabled.items() if v.get()),opacity.get(),feature_opacity.get(),map_range())
    from .playback import Player,records
    rows=records(opts.folder) if opts.review else []
    def display_archive(item):
        nonlocal last
        last=item
        if view.update(last[1]):
            display_bounds(map_range())
        draw()
    player=Player(app,rows,display_archive) if opts.once and probe is None else None
    label=tk.Label(app,bg='#eef3f4')
    footer=ttk.Label(app,padding=5,text='Preparing model…')
    footer.pack(side='bottom',fill='x')
    label.pack(expand=True,fill='both')
    stop=threading.Event()
    hybrid=threading.Event()
    if opts.recheck:
        hybrid.set()
    if not opts.review:
        requested=tk.BooleanVar(app,value=opts.recheck)
        def change_hybrid():
            if requested.get():
                hybrid.set()
            else:
                hybrid.clear()
        toggle=ttk.Checkbutton(bar,text='Hybrid DIC (next frame)',variable=requested,
                               command=change_hybrid)
        toggle.pack(side='left',padx=(10,0))
    updates=queue.Queue(maxsize=1)
    ready=queue.SimpleQueue()
    errors=[]
    last=None
    image=None

    def work():
        try:
            listener=Listener(opts,updates)
            def receive(info,f,a,b):
                if 'file' in info:
                    ready.put(info)
                listener(info,f,a,b)
            run(opts,receive,stop,hybrid=hybrid)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            errors.append(str(exc))

    worker=threading.Thread(target=work)
    def fit(*args):
        if image is None:
            return
        scale=min((w if probe else max(1,label.winfo_width()))/image.width,((h-72) if probe else max(1,label.winfo_height()))/image.height,1)
        pic=ImageTk.PhotoImage(image.resize((max(1,int(image.width*scale)),max(1,int(image.height*scale)))))
        label.configure(image=pic)
        label.image=pic

    def draw(*args):
        nonlocal image
        if last:
            config=settings()
            if auto_maps.get():
                display_bounds(config[-1])
            info,f,ref,cur,history=last
            if selection and selection!=original:
                if f is not None and info['file'] not in cache:
                    cache[info['file']]=statistics(f,selection)
                def updated(row):
                    return dict(row,**cache.get(row.get('file'),{}))
                history=[updated(row) for row in history]
                info=updated(info)
                schedule_history()
            if auto_graphs.get():
                frozen.clear()
            image=panel(info,f,ref,cur,history,*config,auto_graphs=auto_graphs.get(),
                        show_feature=selection is not None,selection=selection,origin=origin,
                        loads=rows or history,frozen=frozen)
            fit()

    def tick():
        nonlocal last
        while not ready.empty():
            rows.append(ready.get())
        if player:
            player.refresh()
            if rows and player.index<0:
                player.show(0)
            if not updates.empty():
                updates.get_nowait()
            footer.configure(text='Analyzing saved images. Review any completed frame while processing continues.')
        try:
            if player:
                raise queue.Empty
            last=updates.get_nowait()
            if view.update(last[1]):
                display_bounds(map_range())
            info=last[0]
            footer.configure(text='Monitoring   '+str(opts.folder)+'    |    Output   '+last[0]['folder'].name)
            draw()
            if 'file' in info:
                delivery=info['folder']/'delivery.csv'
                stamp=time.time_ns()
                with delivery.open('a',encoding='utf8',newline='') as fp:
                    writer=csv.writer(fp)
                    if fp.tell()==0:
                        writer.writerow(['file','state','sent_ns','mtime_to_widget_ms'])
                    writer.writerow([info['file'],info['state'],stamp,(stamp-info['modified_ns'])/1e6])
            if probe is not None:
                probe(info,stop)
        except queue.Empty:
            pass
        if worker.is_alive() or not updates.empty() or not ready.empty():
            app.after(80,tick)
        else:
            toggle.state(['disabled'])
            footer.configure(text='Stopped. Results are saved.' if not errors else 'Stopped after an error')
            if player and not errors and rows:
                footer.configure(text='Review saved frames   |   '+str(rows[0]['folder']))
            if probe is not None:
                app.destroy()
            elif errors:
                messagebox.showerror('SEM Live',errors[0],parent=app)

    def close():
        stop.set()
        if worker.is_alive():
            footer.configure(text='Finishing the current frame…')
            app.after(100,close)
        else:
            app.destroy()

    def save_overlay():
        from tkinter import filedialog
        from PIL import Image
        if not last or last[1] is None:
            messagebox.showinfo('Save overlay','Select an analyzed frame first.',parent=app)
            return
        info,fields,ref=last[:3]
        config=settings()
        path=filedialog.asksaveasfilename(parent=app,initialdir=info['folder'],
            initialfile=Path(info['file']).stem+'_overlay.png',defaultextension='.png',
            filetypes=[('PNG image','*.png')])
        if path:
            try:
                Image.fromarray(overlay(ref,fields,*config)).save(path,format='PNG')
            except OSError as exc:
                messagebox.showerror('Save overlay',str(exc),parent=app)

    def toggle_all():
        show=not any(v.get() for v in enabled.values())
        for bit,v in enabled.items():
            v.set(show and bit!=8)
        draw()

    for bit,name,tint in FEATURES:
        tk.Label(controls,bg=tint,width=2).pack(side='left',padx=(6,2))
        ttk.Checkbutton(controls,text=name,variable=enabled[bit],command=draw).pack(side='left',padx=(0,8))
    ttk.Button(controls,text='Clear / Restore',command=toggle_all).pack(side='left',padx=4)
    for name,value in [('Map',opacity),('Features',feature_opacity)]:
        ttk.Label(bar,text=name).pack(side='left',padx=(10,3))
        ttk.Scale(bar,from_=0,to=1,variable=value,length=112,command=draw).pack(side='left')
    ttk.Button(controls,text='Save overlay PNG',command=save_overlay).pack(side='right',padx=6)
    if not opts.review:
        ttk.Button(bar,text='Stop after frame',command=stop.set).pack(side='right')
    if hasattr(os,'startfile'):
        ttk.Button(bar,text='Open results',command=lambda:os.startfile(last[0]['folder']) if last else None).pack(side='right',padx=8)
    scale_bar=ttk.Frame(app,padding=(10,0,7,5))
    scale_bar.pack(fill='x',before=controls)
    ttk.Label(scale_bar,text='Current map range   ').pack(side='left')
    low,high=tk.StringVar(),tk.StringVar()
    def display_bounds(bounds):
        a,b=bounds
        low.set(f'{a:.7g}' if view.current()!=15 else '')
        high.set(f'{b:.7g}' if view.current()!=15 else '')
    def refresh_scale(*_):
        display_bounds(map_range())
        draw()
    def toggle_maps():
        if not auto_maps.get() and view.current()!=15:
            ranges[view.current()]=auto_limits(last[1] if last else None,view.current(),
                                               opts.strain_limit,opts.disp_limit)
        refresh_scale()
    def edit_bounds(event):
        if auto_maps.get() and view.current()!=15:
            ranges[view.current()]=map_range()
            auto_maps.set(False)
    def apply_scale(*_):
        if view.current()==15:
            return
        try:
            a,b=[float(t.get().replace(',','.')) for t in (low,high)]
            if not (math.isfinite(a) and math.isfinite(b) and a<b):
                raise ValueError
        except ValueError:
            messagebox.showerror('Map scale','Enter two finite numbers with min below max.',parent=app)
            return
        ranges[view.current()]=(a,b)
        auto_maps.set(False)
        refresh_scale()
    def reset_scale():
        auto_maps.set(False)
        ranges.pop(view.current(),None)
        refresh_scale()
    for title,value in [('Min',low),('Max',high)]:
        ttk.Label(scale_bar,text=title).pack(side='left',padx=3)
        entry=ttk.Entry(scale_bar,textvariable=value,width=8)
        entry.pack(side='left')
        entry.bind('<Return>',apply_scale)
        entry.bind('<FocusIn>',edit_bounds)
    ttk.Button(scale_bar,text='Apply',width=6,command=apply_scale).pack(side='left',padx=3)
    ttk.Button(scale_bar,text='Reset',width=6,command=reset_scale).pack(side='left')
    ttk.Checkbutton(scale_bar,text='Auto maps',variable=auto_maps,command=toggle_maps).pack(side='left',padx=8)
    ttk.Checkbutton(scale_bar,text='Auto graphs',variable=auto_graphs,command=draw).pack(side='left',padx=4)
    def schedule_history():
        nonlocal pending
        if pending is None and not dragging and selection and selection!=original:
            pending=app.after(15,backfill)

    def backfill():
        nonlocal pending
        pending=None
        if dragging or not last or not selection or selection==original:
            return
        missing=[r for r in reversed(last[4]) if r.get('file') and r['file'] not in cache]
        if not missing:
            return
        for row in missing[:3]:
            try:
                cache[row['file']]=archived(row,selection)
            except (OSError,ValueError,KeyError):
                cache[row['file']]={}
        draw()

    def select(pos):
        nonlocal selection
        try:
            r=int(radius.get())
            if r<20 or r>100000:
                raise ValueError
        except ValueError:
            radius.set(str(selection[2] if selection else 80))
            r=int(radius.get())
        selection=(*pos,r) if pos is not None else None
        cache.clear()
        draw()

    def point(e):
        if not last or last[2] is None or image is None:
            return None
        a,b=label.image.width(),label.image.height()
        px=(e.x-(label.winfo_width()-a)//2)*image.width/a
        py=(e.y-(label.winfo_height()-b)//2)*image.height/b
        offset=last[1]['origin_px'] if last[1] is not None else origin
        return locate(px,py,last[2].shape,offset)

    def press(e):
        nonlocal dragging
        dragging=point(e) is not None

    def move(e):
        if dragging:
            pos=point(e)
            if pos is not None:
                # Keep the dashboard height stable until the first release.
                if selection:
                    select(pos)

    def release(e):
        nonlocal dragging
        if dragging:
            dragging=False
            pos=point(e)
            if pos is not None:
                select(pos)
            else:
                schedule_history()

    def resize_circle(*_):
        if selection:
            select(selection[:2])
    label.bind('<ButtonPress-1>',press)
    label.bind('<B1-Motion>',move)
    label.bind('<ButtonRelease-1>',release)
    ttk.Label(scale_bar,text='Click / drag reference  ·  Radius px').pack(side='left',padx=5)
    size=ttk.Spinbox(scale_bar,from_=20,to=100000,increment=10,width=5,textvariable=radius,command=resize_circle)
    size.pack(side='left')
    size.bind('<Return>',resize_circle)
    size.bind('<FocusOut>',resize_circle)
    ttk.Button(scale_bar,text='Clear',width=6,command=lambda:select(None)).pack(side='left',padx=3)
    if original:
        def restore():
            radius.set(str(original[2]))
            select(original[:2])
        ttk.Button(scale_bar,text='Original',width=8,command=restore).pack(side='left')
    refresh_scale()
    label.bind('<Configure>',fit)
    app.protocol('WM_DELETE_WINDOW',close)
    if probe is not None:
        app.withdraw()
        label.configure(width=w,height=h-72)
        app.after(getattr(opts,'timeout_ms',180000),close)
    if opts.review:
        player.show(1 if opts.view_map and len(rows)==2 else 0)
        footer.configure(text='Saved session   |   '+str(opts.folder))
    else:
        worker.start()
        app.after(50,tick)
    app.mainloop()
    if probe is not None and errors:
        raise RuntimeError(errors[0])


def main():
    opts=options()
    if opts.headless:
        try:
            run(opts,Listener(opts))
        except KeyboardInterrupt:
            print('Stopped')
    else:
        gui(opts)


if __name__=='__main__':
    main()
