"""Fast local verification of the released record. No data downloads or dependencies.

This tests the consistency of the records. Use reproduce.py to refit from spectra.
"""
from pathlib import Path
import collections,csv,hashlib,json,math,sys
ROOT=Path(__file__).resolve().parent
REV='1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc'
LOCK='65abde11f4698bbc267b43705c68a99344b6b6418c4ea90710c3c80ea8fee936'
REAL='13e1ac60f066a090c76c7d51150d3fc9a5c4aa0119c2597ac8c0878771663327'
FIELDS='theta eps w0w1 theta_sigma eps_sigma w0w1_sigma'.split()
def require(test,detail):
    if not test:raise ValueError(detail)
def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8'))
def hash_file(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
def manifest(name):
    out={}
    for s in (ROOT/name).read_text(encoding='utf-8').splitlines():
        h,k=s.split('  ',1)
        require(not Path(k).is_absolute() and '..' not in Path(k).parts and k not in out,k)
        out[k]=h
    return out
def table(path,headers,count):
    with (ROOT/path).open(encoding='utf-8',newline='') as stream:
        r=csv.DictReader(stream)
        require(r.fieldnames==headers+FIELDS,path+' schema')
        rows=list(r)
    require(len(rows)==count,path+' row count')
    result={}
    for row in rows:
        key='/'.join(row[q] for q in headers)
        require(None not in row and key not in result,path+' repeated or malformed row')
        vals=tuple(float(row[q]) for q in FIELDS)
        require(all(math.isfinite(x) and x>0 for x in vals),path+' invalid entry')
        result[key]=vals
    return result
def validate():
    files=manifest('CHECKSUMS.sha256')
    for k,h in files.items():
        require(hash_file(k)==h,'Changed file '+k)
    print(f'Checked {len(files)} release-file digests.')
    d=read('FREEZE.json');check=read('audit/latest_test.json')
    require(d['data_revision']==check['revision']==REV,'Wrong data revision')
    for k,h in d['v1.1']['sha256'].items():require(hash_file(k)==h,k)
    index=manifest('DATA.sha256')
    test={k:h for k,h in index.items() if k.startswith('pseudo/test/')}
    h=hashlib.sha256(json.dumps(test,sort_keys=True).encode()).hexdigest()
    require(len(test)==1200 and h==check['file_manifest_sha256'],'Test input inventory')
    for key,n,file in [('test',240,'predictions'),('dev',60,'dev_predictions')]:
        root='pseudo/'+key+'/'
        ids=collections.Counter(Path(k).parts[2] for k in index if k.startswith(root+'pe_'))
        path='results/'+file+'.csv'
        t=table(path,['id'],n)
        require(set(ids)==set(t) and set(ids.values())=={5},key+' ID mismatch')
        require(hash_file(path)==d['v1.1'][file+'_sha256'],path)
    require(hash_file('results/predictions.csv')==check['csv_sha256']==LOCK,'Test estimates')
    require(not set(k for k in test if k.endswith('answers.csv')) and check['official_score'] is None,'Test labels')
    print('15 December revision, 1,200 test input records, 240 unique predictions and 60 development rows.')
    for f in ('audit','confirm'):
        a=read('audit/'+f+'.json'); cells=a['cells']
        require(len(cells)==12 and sum(v['n'] for v in cells.values())==a['n']==1032,f)
        wt={'easy':1,'medium':2,'hard':3}
        for source,label in [('baseline','reference'),('proposed','proposed')]:
            hit=sum(wt[k.split()[0]]*v[source+'_near'] for k,v in cells.items())
            total=sum(wt[k.split()[0]]*v['n'] for k,v in cells.items())
            require(math.isclose(hit/total,a[label]['overall'],abs_tol=1e-12),f+' weighted accuracy')
        exact=sum(v['proposed_exact'] for v in cells.values())
        print(f, 'weighted near-hit, starter %.6f, proposed %.6f, exact %d/%d'%
              (a['reference']['overall'],a['proposed']['overall'],exact,a['n']))
    stamp=read('results/real/blind_table_hash.json')
    require(hash_file('real_predictions.csv')==stamp['sha256']==REAL,'Real estimates')
    require(hash_file('results/real/blind_fit.json')==stamp['blind_fit_sha256'],'Real fit record')
    b=read('results/real/blind_fit.json')['panels']
    rows=table('real_predictions.csv',['dataset','panel'],4)
    require(set(b)==set(rows),'Real panels')
    for k,v in rows.items():
        require(all(abs(x-y)<=.00005000001 for x,y in zip(v[:3],b[k]['primary']['mean'])),k)
    seen=set();err=[];const=[]
    for r in read('results/real/measured_comparison.json')['rows']:
        key=r['panel']
        require(key not in seen and r['blind_theta']==rows[key][0],'Published-angle comparison')
        seen.add(key);err.append(abs(r['measured']-rows[key][0]));const.append(abs(r['measured']-1.05))
    require(seen==set(rows),'Incomplete measured table')
    print('Four locked panel estimates, angle MAE %.5f degrees, constant 1.05 MAE %.5f.'%(sum(err)/4,sum(const)/4))
    crops=read('results/pairs/windows.json')
    for k,n in [('native_qmc',177),('native_ipt105',38),('native_ipt104',0),('native_ipt106',0)]:
        q=crops[k]
        require(len(q['angles'])==4 and all(len(r)==49 for r in q['angles']),k)
        require(sum(x!=q['survey'] for r in q['angles'] for x in r)==n,k)
    print('All crop counts agree.')
    follow=read('results/limit/summary.json')
    require(follow['pairs']==405504 and len(follow['families'])==12,'Number of pairs and families')
    for rule in ['previous','single','primary']:
        fp=[];tp=[]
        for grid in ('native','uniform'):
            part=follow[grid][rule]
            for noise in ('normal','high'):
                block=part[noise]
                for i in range(3):
                    for j in range(4):
                        vals=[sum(t[i][j][k]for t in block['rates_by_family'])/12 for k in (0,1)]
                        require(all(abs(a-b)<1.e-12 for a,b in zip(vals,block['mean'][i][j])),'Family means')
                        fp.append(vals[0]);tp.append(vals[1])
                require(abs(max(fp[-12:])-block['max_fpr'])<1.e-12,'Maximum false alarms')
                require(abs(min(tp[-12:])-block['min_tpr'])<1.e-12,'Minimum sensitivity')
        passed=sum(x<.05 and y>=.50 for x,y in zip(fp,tp))
        require(passed==(44 if rule=='previous' else 48),rule)
        print('%s, %d of 48 settings. Maximum false alarms %.2f%%, minimum detection %.2f%%.'%(rule,passed,100*max(fp),100*min(tp)))
    reversed_sweep=read('results/mixpath/summary.json')['all']['native']['DA']['adapted']['mean']
    require(abs(reversed_sweep[1]-.125)<1.e-12,'Reversed sweep')
    print('Separate reversed-sweep test, detection with concurrent changes 12.5%.')
    print('These checks do not infer a competition test score.')
if __name__=='__main__':validate()
