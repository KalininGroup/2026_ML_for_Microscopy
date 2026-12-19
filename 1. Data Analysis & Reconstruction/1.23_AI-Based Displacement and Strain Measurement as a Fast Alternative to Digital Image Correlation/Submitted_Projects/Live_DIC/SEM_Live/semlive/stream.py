"""Stable-file queue, acquisition metadata and independent run archives."""
import csv
import json
import re
import os
import hashlib
from pathlib import Path
from datetime import datetime
from time import monotonic,perf_counter
from threading import Event
import numpy as np
from PIL import Image
from pipeline import cpu
from q3.model import HEAD
from .visual import WEIGHTS as VISUAL
from q2.model import signature
from .analysis import Monitor,Uncertain

TYPES={'.png','.tif','.tiff','.bmp','.jpg','.jpeg'}
COLUMNS=('file reference modified_ns timestamp_s force_N crosshead_mm state event onset '
         'tracking anchor depth promoted direct_delta scan row_rms inconsistent step_conf step_inconsistent retained total_ok dx dy common_x common_y registration matches correlation vector_conf strain_conf blur loss usable '
         'period_x period_y s1_checked_sites dic_method hybrid_requested dic_sites dic_stable_sites dic_ms candidate_sites image_sites agreement_sites image_ms event_x event_y shear_p95 hot_x hot_y hot_shear feature_shear feature_raw feature_conf feature_jump feature_count analysis_ms saved_ms '
         'age_ms backlog archive detail').split()


def read(path):
    with Image.open(path) as im:
        if getattr(im,'n_frames',1)!=1:
            raise ValueError('Expected one image per file')
        if im.mode in ('P','RGB','RGBA'):
            return np.array(im.convert('L'))
        if im.mode=='L':
            return np.array(im)
        if im.mode.startswith('I;16'):
            return np.array(im,dtype=np.uint16)
        raise ValueError('Unsupported image mode '+im.mode)


def natural(p):
    return [int(z) if z.isdigit() else z.casefold() for z in re.split(r'(\d+)',p.name)]


def stamp(path):
    s=path.stat()
    return s.st_size,s.st_mtime_ns


class Watch:
    def __init__(self,options):
        self.opts=options
        self.pending={}
        self.snapshot=None
        self.done={}
        self.excluded={p.resolve() for p in (options.mask,) if p is not None}

    def poll(self,now):
        o=self.opts
        # On Windows, DirEntry carries size and mtime. Avoid opening every
        # historical frame again on every poll of a growing directory.
        changes={}
        with os.scandir(o.folder) as listing:
            for entry in listing:
                if entry.name.startswith(('.','~')) or not entry.is_file(follow_symlinks=False):
                    continue
                path=Path(entry.path)
                if self.snapshot is not None and path not in self.snapshot:
                    continue
                if path.suffix.lower() not in TYPES or path in self.excluded or not path.match(o.pattern):
                    continue
                try:
                    stat=entry.stat()
                except FileNotFoundError:
                    continue
                sig=stat.st_size,stat.st_mtime_ns
                if self.done.get(path)!=sig:
                    changes[path]=sig
        if o.reference and o.reference not in self.done:
            changes[o.reference]=stamp(o.reference)
        if o.once and self.snapshot is None:
            self.snapshot=set(changes)
        for p in list(self.pending):
            if p not in changes:
                del self.pending[p]
        for p in sorted(changes,key=lambda p:(p!=o.reference,natural(p))):
            sig=changes[p]
            if p not in self.pending or sig!=self.pending[p][0]:
                self.pending[p]=(sig,now)
        if not self.pending:
            return None
        p=next(iter(self.pending))
        sig,since=self.pending[p]
        if now-since<o.settle:
            return None
        try:
            a=read(p)
            if stamp(p)!=sig:
                return None
            error=''
        except (OSError,ValueError,SyntaxError,Image.DecompressionBombError) as exc:
            if now-since<max(o.settle,2.0):
                return None
            a,error=None,str(exc)
        self.done[p]=sig
        del self.pending[p]
        return p,sig,a,error


def metadata(path,name):
    if path is None:
        return {}
    try:
        with path.open(encoding='utf-8-sig',newline='') as f:
            rows=[r for r in csv.DictReader(f) if r.get('file')==name]
        if len(rows)!=1:
            raise ValueError('Expected one CSV row matching file')
        vals={k:float(rows[0][k]) for k in ('timestamp_s','force_N','crosshead_mm') if rows[0].get(k)}
        if not all(np.isfinite(v) for v in vals.values()):
            raise ValueError('Nonfinite test data')
        return vals
    except (OSError,ValueError,csv.Error) as e:
        return dict(detail='Metadata unavailable. '+str(e))


def atomic(folder,name,**arrays):
    temp=folder/(name+'.part')
    with temp.open('xb') as f:
        np.savez(f,**arrays)
    temp.replace(folder/name)


def run(opts,notify,stop=None,hybrid=None):
    import time
    cpu(opts.threads)
    stop=stop or Event()
    watch=Watch(opts)
    out=opts.output/datetime.now().strftime('SEM_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    config=dict(vars(opts),motion_sha256=signature().splitlines(),
                visual_sha256=hashlib.sha256(VISUAL.read_bytes()).hexdigest(),
                q3_sha256=hashlib.sha256(HEAD.read_bytes()).hexdigest(),pitch_px=10,gauge_span_px=20*opts.strain_radius)
    if getattr(opts,'recheck',False) or hybrid is not None:
        from .calibration import MODEL
        config.update(recheck_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest())
    config.update(fast_s1=True,tile_cache_mib=os.getenv('SEM_DIC_TILE_MIB','640'))
    def save_config():
        (out/'run.json').write_text(json.dumps(config,default=str,indent=2),encoding='utf8')
    save_config()
    notify(dict(state='WAITING',folder=out),None,None,None)
    monitor=None
    reference=''
    index=0
    with (out/'timeline.csv').open('x',encoding='utf-8',newline='') as log:
        writer=csv.DictWriter(log,fieldnames=COLUMNS)
        writer.writeheader()
        log.flush()
        while not stop.is_set():
            item=watch.poll(monotonic())
            if item is None:
                if opts.once and not watch.pending:
                    break
                stop.wait(.075)
                continue
            path,sig,raw,error=item
            # Snapshot once, before analysis. Never inspect a Tk variable on this thread.
            refine_frame = hybrid.is_set() if hybrid is not None else getattr(opts,'recheck',False)
            index+=1
            start=perf_counter()
            info=dict(file=path.name,reference=reference,hybrid_requested=int(refine_frame) if monitor is not None else '',modified_ns=sig[1],backlog=len(watch.pending),
                      **metadata(opts.csv,path.name))
            fields=cur=None
            try:
                if error:
                    raise Uncertain(error)
                if monitor and path.name==reference:
                    raise Uncertain('Reference file changed. Restart with immutable images.')
                if monitor is None:
                    mask=read(opts.mask) if opts.mask else None
                    monitor=Monitor(raw,opts.roi,mask,opts.search,opts.pixel_um,opts.plane_strain,opts.feature,opts.incremental,opts.scan,opts.check_every,opts.strain_radius,opts.strain_shape,opts.auto_texture)
                    reference=path.name
                    info.update(reference=reference,state='REFERENCE')
                    if monitor.auto_mask:
                        info['detail']='Automatic reference texture mask'
                        Image.fromarray(monitor.mask.astype('u1')*255).save(out/'reference_mask.png')
                    config.update(image_cutoff=monitor.visual.cut,feature_selected=monitor.feature is not None,auto_texture_mask=monitor.auto_mask,reference_file=path,reference_levels=monitor.levels,roi=monitor.roi,
                                  feature=monitor.feature,reference_scan=monitor.ref_scan,reference_row_rms=monitor.ref_rms,reference_dtype=str(raw.dtype),reference_shape=raw.shape,
                                  thresholds=monitor.quality.thresholds.tolist())
                    save_config()
                    atomic(out,'reference.npz',ref=monitor.ref,mask=monitor.mask,baseline=monitor.events.baseline,row_shift_px=monitor.ref_rows)
                    info['archive']='reference.npz'
                    cur=monitor.ref
                else:
                    values,fields,cur=monitor.analyze(raw,path.name)
                    if refine_frame:
                        from .recheck import solve
                        values.update(solve(monitor.ref,cur,fields,monitor.window,opts.threads))
                    info.update(values,analysis_ms=round((perf_counter()-start)*1000,2))
                    name=f'{index:06d}.npz'
                    atomic(out,name,**fields,aligned=cur,source=path.name,reference=reference)
                    info['archive']=name
            except Uncertain as exc:
                if monitor:
                    monitor.events.gap()
                    monitor.guess=(0,0)
                    # An unreadable or unmatched frame does not invalidate the last trusted keyframe.
                info.update(state='UNAVAILABLE',event='INDETERMINATE',detail=str(exc))
            info.update(saved_ms=round((perf_counter()-start)*1000,2),
                        age_ms=round((time.time_ns()-sig[1])/1e6,1))
            writer.writerow(info)
            log.flush()
            notify(dict(info,folder=out),fields,monitor.ref if monitor else None,cur)
            if monitor is None and (opts.reference or opts.once):
                raise ValueError('Unreadable reference. '+str(error))
    if opts.once and not index:
        raise ValueError('No matching images')
    return out
