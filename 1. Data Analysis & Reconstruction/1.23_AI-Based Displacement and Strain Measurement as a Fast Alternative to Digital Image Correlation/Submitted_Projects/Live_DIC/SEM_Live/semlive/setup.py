"""Interactive setup with a reference-coordinate crop picker."""
from pathlib import Path
import numpy as np
from motion import ROOT
from .stream import read,natural,TYPES


def choose(opts):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from PIL import Image,ImageTk
    root=tk.Tk()
    root.title('SEM Live   |   Set up measurement')
    root.resizable(False,False)
    box=ttk.Frame(root,padding=15)
    box.pack()
    ttk.Label(box,text='SEM Live   /   Set up measurement',font=('Segoe UI',16,'bold')).grid(row=0,column=0,columnspan=3,sticky='w')
    fields={}
    def row(i,key,text,value='',picker=None):
        fields[key]=tk.StringVar(value=value)
        ttk.Label(box,text=text).grid(row=i,column=0,sticky='w',pady=3)
        ttk.Entry(box,textvariable=fields[key],width=53).grid(row=i,column=1,padx=8)
        if picker:
            ttk.Button(box,text='Browse',command=picker).grid(row=i,column=2)
    def val(k):
        return fields[k].get().strip()
    def browse(k):
        path=filedialog.askdirectory(parent=root) if k=='folder' else filedialog.askopenfilename(parent=root,initialdir=val('folder') or None)
        if path:
            fields[k].set(path)
            if k=='folder':
                fields['ref'].set('')
            if k in ('folder','ref','mask'):
                preview()
    row(1,'folder','Image folder',picker=lambda:browse('folder'))
    row(2,'ref','Unloaded reference',opts.reference or '',lambda:browse('ref'))
    row(3,'pattern','Filename filter',opts.pattern)
    row(4,'mask','Reference mask',opts.mask or '',lambda:browse('mask'))
    row(5,'meta','Test data CSV',opts.csv or '',lambda:browse('meta'))
    row(6,'pixel','Pixel size (µm/px)',opts.pixel_um or '')
    row(7,'roi','ROI x y width height',' '.join(map(str,opts.roi or [])))
    ttk.Button(box,text='Preview',command=lambda:preview()).grid(row=3,column=2)
    row(8,'feature','Feature (optional)',' '.join(map(str,opts.feature or [])))
    ttk.Label(box,text='Left click for ROI. Right click or enter x y radius to track a feature. Blank disables it.').grid(row=9,column=0,columnspan=3,sticky='w',pady=4)
    cw,ch=590,min(305,max(130,root.winfo_screenheight()-615))
    canvas=tk.Canvas(box,width=cw,height=ch,bg='#172c3c',highlightthickness=0)
    canvas.grid(row=10,column=0,columnspan=3)
    msg=tk.StringVar(value='Empty folder and no reference will wait for the first image.')
    ttk.Label(box,textvariable=msg,wraplength=cw).grid(row=11,column=0,columnspan=3,pady=4)
    geom=None
    def path(k):
        return Path(val(k)).resolve() if val(k) else None

    def preview():
        nonlocal geom
        geom=None
        canvas.delete('all')
        try:
            ref=path('ref')
            if not ref and path('folder'):
                paths=[p for p in path('folder').iterdir() if p.is_file() and p.suffix.lower() in TYPES
                       and p.match(val('pattern')) and p.resolve()!=path('mask') and not p.name.startswith(('.','~'))]
                ref=min(paths,key=natural,default=None)
            if not ref:
                msg.set('Waiting for first image when monitoring starts.')
                return
            a=read(ref)
            if a.dtype!=np.uint8:
                a=((a.astype('f')-a.min())*(255/max(float(np.ptp(a)),1))).astype('u1')
            im=Image.fromarray(a)
            im.thumbnail((cw,ch))
            canvas.photo=ImageTk.PhotoImage(im)
            canvas.create_image(cw/2,ch/2,image=canvas.photo)
            h,w=a.shape
            geom=(w,h,im.width/w,im.height/h,(cw-im.width)/2,(ch-im.height)/2)
            msg.set(f'{ref.name}   /   {w} × {h} px')
            mark()
        except Exception as exc:
            msg.set(str(exc))

    def mark(*args):
        canvas.delete('roi')
        if not geom:
            return
        try:
            x,y,r=map(int,val('feature').split())
            _,_,sx,sy,ox,oy=geom
            canvas.create_oval(ox+(x-r)*sx,oy+(y-r)*sy,ox+(x+r)*sx,oy+(y+r)*sy,outline='#fff28b',width=2,tags='roi')
        except ValueError:
            pass
        try:
            x,y,w,h=map(int,val('roi').split())
        except ValueError:
            return
        _,_,sx,sy,ox,oy=geom
        canvas.create_rectangle(ox+x*sx,oy+y*sy,ox+(x+w)*sx,oy+(y+h)*sy,outline='#57ffc2',width=2,tags='roi')

    def pick(e):
        if not geom:
            return
        w,h,sx,sy,ox,oy=geom
        if e.num==3:
            fields['feature'].set(f'{round((e.x-ox)/sx)} {round((e.y-oy)/sy)} 80')
            return
        size=min(w,h,512)
        x=max(0,min(w-size,round((e.x-ox)/sx)-size//2))
        y=max(0,min(h-size,round((e.y-oy)/sy)-size//2))
        fields['roi'].set(f'{x} {y} {size} {size}')

    fields['roi'].trace_add('write',mark)
    fields['feature'].trace_add('write',mark)
    canvas.bind('<Button-1>',pick)
    canvas.bind('<Button-3>',pick)
    modes=ttk.Frame(box)
    modes.grid(row=12,column=1)
    incremental=tk.BooleanVar(value=opts.incremental)
    ttk.Checkbutton(modes,text='Incremental (large deformation)',variable=incremental).pack(side='left')
    ttk.Label(modes,text='  Row jitter ').pack(side='left')
    scan=tk.StringVar(value=opts.scan)
    ttk.Combobox(modes,state='readonly',values=['off','flag','correct'],textvariable=scan,width=8).pack(side='left')
    recheck=tk.BooleanVar(value=opts.recheck)
    ttk.Checkbutton(box,text='Also compute affine DIC maps (slower)',variable=recheck).grid(row=15,column=1,columnspan=2,sticky='e')
    auto_texture=tk.BooleanVar(value=opts.auto_texture)
    ttk.Checkbutton(box,text='Exclude smooth background in full-frame incremental runs',variable=auto_texture).grid(row=16,column=0,columnspan=3,sticky='w')
    fit=ttk.Frame(box)
    fit.grid(row=14,column=0,columnspan=3,pady=4,sticky='w')
    radius=tk.StringVar(value=str(opts.strain_radius))
    shape=tk.StringVar(value=opts.strain_shape)
    ttk.Label(fit,text='Strain radius (grid steps)  ').pack(side='left')
    ttk.Spinbox(fit,from_=1,to=999,textvariable=radius,width=5).pack(side='left')
    ttk.Combobox(fit,values=['square','circle'],state='readonly',textvariable=shape,width=9).pack(side='left',padx=8)
    span=ttk.Label(fit)
    span.pack(side='left')
    def update_span(*_):
        try:
            n=int(radius.get())
            span.configure(text=f'Span {20*n} px  ·  10 px pitch' if n>0 else 'Positive radius required')
        except ValueError:
            span.configure(text='Enter an integer')
    radius.trace_add('write',update_span)
    update_span()
    ttk.Label(box,text='Q3 calibration applies to square r2.').grid(row=15,column=0,columnspan=3,sticky='w')
    accepted=False
    def start():
        nonlocal accepted
        try:
            opts.folder=path('folder')
            if not opts.folder or not opts.folder.is_dir():
                raise ValueError('Choose an existing acquisition folder')
            opts.reference=path('ref')
            opts.pattern=val('pattern') or '*'
            opts.csv=path('meta')
            opts.mask=path('mask')
            opts.pixel_um=float(val('pixel').replace(',','.')) if val('pixel') else None
            if opts.pixel_um is not None and (not np.isfinite(opts.pixel_um) or opts.pixel_um<=0):
                raise ValueError('Expected positive pixel size')
            opts.roi=list(map(int,val('roi').split())) if val('roi') else None
            if opts.roi and (len(opts.roi)!=4 or min(opts.roi[:2])<0 or min(opts.roi[2:])<160):
                raise ValueError('ROI needs x y width height, at least 160 pixels per side')
            opts.feature=list(map(int,val('feature').split())) if val('feature') else None
            if opts.feature and (len(opts.feature)!=3 or opts.feature[-1]<20):
                raise ValueError('Feature needs x y radius, at least 20 pixels in radius')
            opts.strain_radius=int(radius.get())
            opts.strain_shape=shape.get()
            bounds=opts.roi[2:] if opts.roi else geom[:2] if geom else None
            if opts.strain_radius<1 or (bounds and opts.strain_radius*20+53>min(bounds)):
                raise ValueError('Choose a positive strain radius that fits inside the ROI.')
            if geom:
                x,y,w,h=opts.roi or (0,0,*geom[:2])
                if x+w>geom[0] or y+h>geom[1]:
                    raise ValueError('Choose an ROI inside the reference')
                if opts.feature and not (x<=opts.feature[0]<x+w and y<=opts.feature[1]<y+h):
                    raise ValueError('Choose a feature inside the ROI')
            for p in (opts.reference,opts.mask):
                if p and not p.is_file():
                    raise ValueError(f'Missing file {p}')
        except ValueError as exc:
            messagebox.showerror('SEM Live',str(exc),parent=root)
            return
        opts.recheck=recheck.get()
        opts.auto_texture=auto_texture.get()
        opts.incremental=incremental.get()
        opts.scan=scan.get()
        accepted=True
        root.destroy()

    def demo():
        for k in ('ref','mask','meta','pixel','roi','feature'):
            fields[k].set('')
        fields['pattern'].set('*.tif')
        fields['folder'].set(str(ROOT/'data'/'sem_demo'))
        preview()
    ttk.Button(box,text='Load demo',command=demo).grid(row=12,column=0,sticky='w')
    ttk.Button(box,text='Monitor folder',command=start).grid(row=12,column=1,columnspan=2,sticky='e')
    def batch():
        start()
        if accepted:
            opts.once=True

    def review():
        nonlocal accepted
        folder=filedialog.askdirectory(parent=root,title='Choose the results directory containing timeline.csv')
        if not folder:
            return
        if not (Path(folder)/'timeline.csv').is_file():
            messagebox.showerror('SEM Live','Choose a session folder containing timeline.csv',parent=root)
            return
        opts.folder=Path(folder)
        opts.review=True
        accepted=True
        root.destroy()

    ttk.Button(box,text='Analyze existing images',command=batch).grid(row=13,column=1,pady=5)
    ttk.Button(box,text='Open saved results',command=review).grid(row=13,column=2,pady=5)
    root.mainloop()
    return accepted
