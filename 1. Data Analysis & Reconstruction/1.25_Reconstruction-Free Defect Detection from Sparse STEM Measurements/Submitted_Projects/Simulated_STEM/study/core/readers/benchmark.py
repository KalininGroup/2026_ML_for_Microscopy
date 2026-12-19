#!/usr/bin/env python3
"""Offline, grouped, fixed-mask comparison. Outputs use the original field as the sampling unit."""
import argparse,csv,hashlib,io,json,os,platform,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import compare
import numpy as np
import scipy
from fixed_readers import Readers, ARMS, digest
from grouped_metrics import evaluate, summarize, joint, BOOT_SEED, DRAWS
from group_report import render

HEADER = ['field_id','group','role','image','labels']
ROLES = ('train','monitor','calibration','excluded','evaluation')
STRESSES = ('clean','read_noise')


def parse_manifest(path):
    text = compare.readings.bounded(path, 2_000_000)
    data = csv.DictReader(io.StringIO(text,newline=''),strict=True)
    if data.fieldnames!=HEADER:raise ValueError("Expected header "+','.join(HEADER))
    ids=set(); roles={}; paths=set(); rows=[]; counts=dict.fromkeys(ROLES,0)
    for line,q in enumerate(data,2):
        if None in q or any(x is None for x in q.values()):
            raise ValueError(f"Malformed manifest row {line}")
        key,group,role,img,lab = [q[k].strip() for k in HEADER]
        if not re.fullmatch(r"0|[1-9][0-9]{0,9}",key) or int(key)>=2**32 or int(key) in ids:
            raise ValueError(f"Invalid or duplicate field_id at row {line}")
        ids.add(int(key))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}",group) or role not in ROLES:
            raise ValueError(f"Invalid group or role at row {line}")
        if roles.setdefault(group.casefold(),(role,group))!=(role,group):
            raise ValueError("A group has conflicting capitalization or split roles")
        counts[role]+=1
        for member in (img,lab):
            if not member:continue
            resolved=os.path.abspath(path.parent/member)
            if resolved in paths:raise ValueError(f"Repeated or aliased image/label path at row {line}")
            paths.add(resolved)
        if role!='evaluation':continue
        if not img or not lab:raise ValueError("Every evaluation field needs an image and explicit label file")
        rows.append(dict(field_id=int(key),group=group,image=path.parent/img,labels=path.parent/lab))
    if not rows:raise ValueError("No evaluation fields")
    return rows,counts,digest(text.encode())


def read_unchanged(path, decode):
    """Check one local file at its point of use. Labels stay closed until scoring."""
    def fingerprint():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular local file")
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()

    before = fingerprint()
    value = decode(path)
    if fingerprint() != before:
        raise ValueError(f"Input changed while reading {path.name}")
    return value


def read_labels(path):
    # Empty is allowed only as a deliberate zero-byte reference.
    if not path.is_file() or path.is_symlink():raise ValueError("Expected a regular YOLO file")
    text=compare.readings.bounded(path,500000)
    if not text.strip() and path.stat().st_size:
        raise ValueError("Use a zero-byte file to explicitly designate an intact reference")
    y=compare.labels(path)
    if len(np.unique(y,axis=0))!=len(y):raise ValueError("Duplicate reference centers")
    return y


def write_json(path,data):
    with path.open('x',encoding='utf8') as f:json.dump(data,f,allow_nan=False,indent=2)


def table(path,rows):
    with path.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def seal(path,names):
    with path.open('x',encoding='utf8') as f:
        for name in names:
            f.write(f"{digest((path.parent/name).read_bytes())}  {name}\n")


def verify(path):
    for line in path.read_text().splitlines():
        h,name=line.split(maxsplit=1)
        if digest((path.parent/name).read_bytes())!=h:raise ValueError('Changed sealed file '+name)


def manifest_template(root):
    image,xy=compare.illustration.synthetic()
    np.save(root/'example.npy',image,allow_pickle=False)
    with (root/'example.txt').open('x') as f:
        for x,y in xy:f.write(f"0 {x/1024:.17g} {y/1024:.17g} 0.005 0.005\n")
    with (root/'fields.csv').open('x') as f:
        f.write(','.join(HEADER)+'\n1,illustration,evaluation,example.npy,example.txt\n')
    return root/'fields.csv'


def draw(image,field_id,fraction,stress):
    t=time.perf_counter()
    m=compare.prescribed(fraction,field_id)
    mask_ms=1000*(time.perf_counter()-t)
    t=time.perf_counter()
    v=image[m]
    if stress=='read_noise':
        code=len(compare.SPECS[fraction][1])
        rng=np.random.default_rng([24081507,field_id,0,code,955])
        v+=rng.normal(0,.25*v.std(),len(v)).astype('float32')
    z=np.full(m.shape,np.nan,np.float32)
    z[m]=v
    packet_ms=1000*(time.perf_counter()-t)
    return z,m,mask_ms,packet_ms


def predict(rows,readers,out):
    seen={}; idx=[]
    with (out/'predictions.jsonl').open('x') as f:
        for i,item in enumerate(rows):
            field_id=item['field_id']
            raster=read_unchanged(item['image'],compare.field)
            h=digest(raster.tobytes())
            if h in seen:raise ValueError(f"Duplicate raster for {seen[h]} and {field_id}")
            seen[h]=field_id
            idx.append(dict(field_id=field_id,group=item['group'],pixels_sha256=h))
            for j,pct in enumerate(compare.SPECS):
                for k,stress in enumerate(STRESSES):
                    z,m,cost,packet=draw(raster,field_id,pct,stress)
                    reverse=(i+j+k)%2==1
                    result=readers.pair(z,m,pct,reverse)
                    row=dict(field_id=field_id,group=item['group'],fraction=pct,stress=stress,
                             positions=int(m.sum()),mask_ms=cost,packet_ms=packet,
                             support_sha256=digest(m.tobytes()),observed_sha256=digest(z[m].tobytes()),
                             first=ARMS[int(reverse)],**result)
                    f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    table(out/'inputs.csv',idx)
    seal(out/'inference.sha256',['run.json','inputs.csv','predictions.jsonl'])


def score(rows,prices,out):
    verify(out/'inference.sha256')
    grade=[]; refs=[]; labels={}
    for item in rows:
        field_id=item['field_id']
        y=read_unchanged(item['labels'],read_labels)
        labels[field_id]=y
        refs.append(dict(field_id=field_id,group=item['group'],truth=len(y),
                         xy_sha256=digest(y.astype('<f8').tobytes())))
    with (out/'predictions.jsonl').open() as f:
        for line in f:
            record=json.loads(line)
            grade.extend(evaluate(record,labels[record['field_id']],prices))
    summary,delta=summarize(grade)
    table(out/'groups.csv',joint(grade))
    table(out/'references.csv',refs)
    table(out/'views.csv',grade)
    table(out/'summary.csv',summary)
    table(out/'paired.csv',delta)
    return summary,delta


def run(args, reader_factory=None):
    out=args.out
    if out.is_symlink() or out.exists():raise ValueError('Use a new output directory')
    prices={k:getattr(args,k+'_ms') for k in ('review','false','miss','withdraw')}
    if any(not np.isfinite(x) or x<0 or x>1e10 for x in prices.values()):
        raise ValueError('Use bounded nonnegative prices in ms')
    setup=time.perf_counter()
    readers=Readers(args.private_cnn) if reader_factory is None else reader_factory()
    load_ms=(time.perf_counter()-setup)*1000
    out.mkdir(parents=True)
    if args.mode=='demo':
        source=manifest_template(out)
        example=compare.field(out/'example.npy')
        packet,_,_,_=draw(example,1,'20','clean')
        np.save(out/'packet.npy',packet,allow_pickle=False)
    elif args.mode in ('benchmark','evaluate'):source=args.manifest
    else:raise ValueError('Expected a demonstration or a grouped evaluation manifest')
    rows,counts,manifest_hash=parse_manifest(source)
    start=time.perf_counter()
    code={p.name:digest(p.read_bytes()) for p in sorted(ROOT.glob('*.py'))}
    code['kernels']={p.name:digest(p.read_bytes()) for p in sorted((ROOT/'kernels').glob('*.py'))}
    params=dict(preparation=None,algorithm=readers.name,private_cnn=bool(args.private_cnn),reader=readers.meta,
        synthetic_fixture=args.mode=='demo',evaluation_fields=len(rows),roles=counts,
        groups=len({r['group'] for r in rows}),manifest_sha256=manifest_hash,code=code,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        mask_seed=24081507,noise_seed_suffix=955,noise_sd_multiplier=.25,
        fractions=list(compare.SPECS),cap=150,match_px=3,bootstrap_seed=BOOT_SEED,
        bootstrap_draws=DRAWS,prices_ms=prices,reader_load_ms=load_ms,quantitative_authorization=False)
    write_json(out/'run.json',params)
    predict(rows,readers,out)
    end=time.perf_counter()
    summary,delta=score(rows,prices,out)
    if args.mode=='demo':
        from figure import picture
        picture(out)
    report=render(params,summary,delta)
    (out/'report.html').write_text(report,encoding='utf8')
    write_json(out/'costs.json',dict(prediction_batch_ms=1000*(end-start),
        scoring_and_summary_ms=1000*(time.perf_counter()-end),reader_load_ms=load_ms,
        source_raster_pixels=len(rows)*1024**2,extra_instrument_exposures=0))
    extra=['fields.csv','example.npy','example.txt','packet.npy','overview.png'] if args.mode=='demo' else []
    seal(out/'results.sha256',extra+['inference.sha256','references.csv','views.csv','summary.csv',
                                'paired.csv','groups.csv','costs.json','report.html'])
    for pct,arms in readers.meta.get('list_limits',{}).items():
        for reader,d in arms.items():
            if not d['rank1_endpoint_possible']:
                print('Warning.',pct+'%',reader,'cannot issue a one-site list at this gate.')
    print(f"{readers.name} | fields {len(rows)} | groups {params['groups']} | summaries {len(summary)}")
    for r in summary:
        if r['stress']=='pooled' and r['rule']=='cutoff':
            print(r['fraction']+'%',r['arm'],'hits',r['hits'],'false',r['false_calls'],
                  'missed',r['misses'],'withheld',r['withheld'])
    print('Report',out/'report.html')


