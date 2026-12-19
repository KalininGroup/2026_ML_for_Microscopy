"""Exercise the desktop setup and replay using withdrawn Tk windows."""
from unittest.mock import patch
import tkinter as tk
from tkinter import ttk
from .__main__ import options,gui
from motion import ROOT


def live_toggle():
    from .demo import frames
    from .playback import records, frame
    from .map_menu import available
    from PIL import Image
    from .test_live import scratch
    import numpy as np
    # Feed a fresh image only after the previous frame reached the real Tk controls.
    with scratch() as tmp:
        opts=options([tmp,'--output',tmp+'/results','--settle','.08','--incremental'])
        opts.timeout_ms=45000
        images=list(frames())
        seen=[]
        def deliver(i):
            Image.fromarray(images[i][1]).save(opts.folder/f'{i}.tif')
        def probe(info,stop):
            if 'file' not in info:
                return
            seen.append(info)
            i=len(seen)
            if i==5:
                stop.set()
                return
            root=tk._default_root
            switch=next(w for box in root.winfo_children() for w in box.winfo_children()
                        if isinstance(w,ttk.Checkbutton) and w.cget('text')=='Hybrid DIC (next frame)')
            if i>=2:
                switch.invoke()
            deliver(i)
        deliver(0)
        gui(opts,probe)
        assert len(seen)==5
        rows=records(seen[-1]['folder'])
        for i,enabled in enumerate([False,True,False,True],1):
            info,f,*_=frame(rows,i)
            assert bool(info['hybrid_requested'])==enabled
            assert bool(info['dic_method'])==enabled
            assert ('dic_uv' in f)==enabled and (25 in available(f))==enabled
            assert 'uv' in f and np.isfinite(f['uv']).any()
        print('Live CNN / hybrid / CNN / hybrid switch and replay OK')


def main():
    errors=[]
    states=[]
    base=tk.Tk

    class Hidden(base):
        def __init__(self):
            super().__init__()
            self.withdraw()
            self.after(120,self.check)
            self.after(30000,self.fail)

        def fail(self):
            errors.append('UI timeout')
            self.destroy()

        def report_callback_exception(self,kind,value,tb):
            errors.append(str(value))
            self.destroy()

        def check(self):
            if 'Set up' in self.title():
                form=self.winfo_children()[0]
                actions={w.cget('text'):w for w in form.winfo_children() if isinstance(w,ttk.Button)}
                actions['Load demo'].invoke()
                widgets=[w for b in form.winfo_children() for w in b.winfo_children()]
                next(w for w in widgets if isinstance(w,ttk.Spinbox)).set('3')
                next(w for w in widgets if isinstance(w,ttk.Combobox) and 'circle' in w['values']).set('circle')
                canvas=next(w for w in form.winfo_children() if isinstance(w,tk.Canvas))
                assert canvas.photo.width()>0
                actions['Analyze existing images'].invoke()
            else:
                footer=next(w for w in self.winfo_children() if isinstance(w,ttk.Label))
                states.append(footer.cget('text'))
                if states[-1].startswith('Review saved'):
                    buttons={w.cget('text'):w for box in self.winfo_children() for w in box.winfo_children() if isinstance(w,ttk.Button)}
                    buttons['Next'].invoke()
                    assert opts.strain_radius==3 and opts.strain_shape=='circle'
                    entries=[w for b in self.winfo_children() for w in b.winfo_children() if type(w)==ttk.Entry]
                    entries[1].delete(0,'end')
                    entries[1].insert(0,'0.123')
                    buttons['Apply'].invoke()
                    buttons['Reset'].invoke()
                    assert float(entries[1].get())==opts.strain_limit
                    checks=[w for box in self.winfo_children() for w in box.winfo_children() if isinstance(w,ttk.Checkbutton)]
                    toggle=next(w for w in checks if w.cget('text')=='Hybrid DIC (next frame)')
                    assert toggle.instate(['disabled'])
                    checks.remove(toggle)
                    assert len(checks)==7
                    for check in checks:
                        check.invoke()
                    buttons['Clear / Restore'].invoke()
                    buttons['Clear / Restore'].invoke()
                    export=opts.output/'export_smoke.png'
                    with patch('tkinter.filedialog.asksaveasfilename',return_value=str(export)):
                        buttons['Save overlay PNG'].invoke()
                    from PIL import Image
                    with Image.open(export) as saved:
                        assert saved.size==(512,512) and saved.mode=='RGB'
                    for name in ('Next','Previous','Play','Pause'):
                        buttons[name if name!='Pause' else 'Play'].invoke()
                    assert buttons['Play'].cget('text')=='Play'
                    assert hasattr(next(w for w in self.winfo_children() if isinstance(w,tk.Label)),'image')
                    self.destroy()
                else:
                    self.after(100,self.check)

    with patch.object(tk,'Tk',Hidden),patch('tkinter.messagebox.showerror',side_effect=lambda *a,**k:errors.append(str(a))):
        opts=options(['--once','--output',str(ROOT/'review'/'sem_live'/'smoke')])
        gui(opts)
    assert not errors,errors
    assert states[-1].startswith('Review saved')
    print('Setup, preview, result image and desktop replay OK')
    live_toggle()


if __name__=='__main__':
    main()
