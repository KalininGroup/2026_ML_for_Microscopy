"""Browse saved results without re-running inference or modifying the archive."""
import csv
from pathlib import Path
import numpy as np


def records(folder):
    folder=Path(folder)
    with (folder/'timeline.csv').open(encoding='utf-8-sig',newline='') as fp:
        rows=list(csv.DictReader(fp))
    if not rows or rows[0]['state']!='REFERENCE':
        raise ValueError('Missing reference in this session')
    text={'dic_method','file','reference','state','event','onset','registration','tracking','anchor','archive','scan','detail','promoted','total_ok'}
    for r in rows:
        for k,v in r.items():
            if k not in text and v:
                try:
                    r[k]=int(v)
                except ValueError:
                    r[k]=float(v)
        r['folder']=folder
    return rows


def frame(rows,i):
    info=rows[i]
    root=info['folder']
    with np.load(root/'reference.npz',allow_pickle=False) as z:
        ref=z['ref']
    name=info.get('archive')
    fields=None
    cur=None
    if name=='reference.npz':
        cur=ref
    elif name:
        if Path(name).name!=name or not name.endswith('.npz'):
            raise ValueError('Invalid frame archive')
        with np.load(root/name,allow_pickle=False) as z:
            fields=dict(z)
        cur=fields.pop('aligned')
    return info,fields,ref,cur,rows[max(0,i-99):i+1]


class Player:
    def __init__(self,root,rows,render):
        from tkinter import ttk
        self.root=root
        self.rows=rows
        self.render=render
        self.index=-1
        self.running=False
        self.timer=None
        bar=ttk.Frame(root,padding=6)
        bar.pack(fill='x')
        for title,fn in [('Previous',lambda:self.show(self.index-1)),('Next',lambda:self.show(self.index+1))]:
            ttk.Button(bar,text=title,command=fn).pack(side='left')
        self.button=ttk.Button(bar,text='Play',command=self.toggle)
        self.button.pack(side='left',padx=5)
        self.caption=ttk.Label(bar,width=17)
        self.caption.pack(side='right')
        self.slider=ttk.Scale(bar,from_=1,to=1,command=self.seek)
        self.slider.pack(side='left',fill='x',expand=True,padx=10)
        root.bind('<Left>',lambda e:self.show(self.index-1))
        root.bind('<Right>',lambda e:self.show(self.index+1))

    def refresh(self):
        self.slider.configure(to=max(1,len(self.rows)))
        self.caption.configure(text=f'{self.index+1} / {len(self.rows)} ready')

    def seek(self,v):
        if not self.setting:
            self.show(round(float(v))-1)

    setting=False

    def show(self,i,manual=True):
        if manual:
            self.pause()
        if not self.rows:
            return
        i=max(0,min(i,len(self.rows)-1))
        self.index=i
        self.refresh()
        self.setting=True
        try:
            self.slider.set(i+1)
        finally:
            self.setting=False
        self.render(frame(self.rows,i))

    def pause(self):
        self.running=False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer=None
        self.button.configure(text='Play')

    def toggle(self):
        if self.running:
            self.pause()
        elif self.rows:
            if self.index==len(self.rows)-1:
                self.index=-1
            self.running=True
            self.button.configure(text='Pause')
            self.advance()

    def advance(self):
        self.timer=None
        if self.index+1>=len(self.rows):
            self.pause()
            return
        self.show(self.index+1,False)
        self.timer=self.root.after(450,self.advance)
