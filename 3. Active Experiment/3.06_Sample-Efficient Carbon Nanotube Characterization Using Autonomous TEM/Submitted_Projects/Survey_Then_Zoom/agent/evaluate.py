import argparse, csv, importlib.util, json, multiprocessing as mp, os, pathlib, re, subprocess, sys, time, traceback

PROJECT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = pathlib.Path(os.environ.get('TEM_CNT_DATA_DIR', PROJECT / 'third_party' / 'tem_cnt_data')).resolve()
PRIOR_DIR = PROJECT / 'agent'


def worker(task):
    sample_path, agent_path, seed, max_budget = task
    import numpy as np
    import temtwin
    sys.path.insert(0, str(PRIOR_DIR))
    from prior import prior_quantiles
    text = pathlib.Path(sample_path).read_text()
    import tomllib
    name = tomllib.loads(text)['name']
    scope, truth = temtwin.open(name, samples=[text], n=512, seed=seed)
    line1 = text.splitlines()[0]
    spec = importlib.util.spec_from_file_location('submitted_agent', agent_path)
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    prior = np.asarray(prior_quantiles(line1), dtype=float)
    estimates = []
    start = time.perf_counter()
    try:
        for t, q in agent.run(scope, line1, max_budget):
            estimates.append({'t': float(t), 'q': np.asarray(q, dtype=float).reshape(-1).tolist()})
    except Exception:
        error = traceback.format_exc()
    else:
        error = None
    if not estimates:
        estimates = [{'t': float(scope.t), 'q': prior.tolist()}]
    return {'sample': pathlib.Path(sample_path).stem, 'estimates': estimates,
            'error': error, 'wall_s': time.perf_counter() - start, 'scope_t': float(scope.t)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agent', required=True); ap.add_argument('--folder', required=True, choices=['train','eval','test'])
    ap.add_argument('--budgets', default='0,15,30,60,120,300'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--out', required=True); ap.add_argument('--samples')
    a = ap.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    budgets = sorted(set(float(x) for x in a.budgets.split(',')))
    files = sorted((DATA_DIR/a.folder).glob('S*.toml'), key=lambda p:int(p.stem[1:]))
    if a.samples:
        want = set(a.samples.split(',')); files = [p for p in files if p.stem in want]
        missing = want - {p.stem for p in files}
        if missing: raise ValueError(f'Unknown samples: {sorted(missing)}')
    out = pathlib.Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    tasks = [(str(p), str(pathlib.Path(a.agent).resolve()), a.seed, max(budgets)) for p in files]
    if a.jobs == 1:
        results = list(map(worker, tasks))
    else:
        try:
            with mp.Pool(processes=a.jobs) as pool: results = pool.map(worker, tasks)
        except PermissionError as exc:
            print(f'multiprocessing unavailable ({exc}); falling back to one process', file=sys.stderr)
            results = list(map(worker, tasks))
    results.sort(key=lambda r:int(r['sample'][1:]))
    allq = {}
    for r in results:
        rows = [{'t':e['t'], 'n_values':len(e['q']), 'median':float(np.median(e['q']))} for e in r['estimates']]
        (out/f"log_{a.folder}_{r['sample']}.json").write_text(json.dumps(rows, indent=2))
        allq[r['sample']] = r['estimates']
    (out/f"run_meta_{a.folder}.json").write_text(json.dumps({r['sample']:{'error':r['error'],'wall_s':r['wall_s'],'scope_t':r['scope_t']} for r in results}, indent=2))
    scores = {}; means=[]
    score_folder = DATA_DIR/a.folder
    staged = None
    if a.samples:
        import shutil
        staged = out/f'_score_samples_{a.folder}'
        staged.mkdir(exist_ok=True)
        for p in files: shutil.copyfile(p, staged/p.name)
        score_folder = staged
    for b in budgets:
        npz = out/f"mine_{a.folder}_b{b:g}.npz"
        arrays = {}
        for r in results:
            es = r['estimates']; eligible=[e for e in es if e['t'] <= b]
            pick = eligible[-1] if eligible else es[0]
            arrays[r['sample']] = np.asarray(pick['q'], dtype=float)
        np.savez(npz, **arrays)
        cmd=[sys.executable, str(DATA_DIR/'score.py'), str(npz), str(DATA_DIR/a.folder)]
        if a.samples: cmd[-1]=str(score_folder)
        proc=subprocess.run(cmd,cwd=PROJECT,text=True,capture_output=True)
        (out/f"score_{a.folder}_b{b:g}.txt").write_text(proc.stdout + proc.stderr)
        if proc.returncode: raise RuntimeError(f"score.py exited {proc.returncode}: {proc.stderr}")
        vals={}
        for line in proc.stdout.splitlines():
            m=re.fullmatch(r'(S\d+) ([0-9.]+)',line.strip())
            if m: vals[m.group(1)]=float(m.group(2))
        mean_match=re.search(r'^mean ([0-9.]+)$',proc.stdout,re.M)
        if not mean_match: raise RuntimeError('Could not parse mean from score.py output')
        scores[b]=vals; means.append(float(mean_match.group(1)))
    with (out/f'summary_{a.folder}.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['budget_s','mean_w1_nm','median_w1_nm','worst_sample'])
        for b in budgets:
            vals=scores[b]; worst=max(vals,key=vals.get); w.writerow([b, f'{np.mean(list(vals.values())):.3f}',f'{np.median(list(vals.values())):.3f}',worst])
    # Score the prior-only snapshots as a separate baseline for the plot.
    prior_npz=out/f'_prior_{a.folder}.npz'
    import tomllib
    sys.path.insert(0, str(PRIOR_DIR))
    from prior import prior_quantiles
    np.savez(prior_npz, **{p.stem:np.asarray(prior_quantiles(pathlib.Path(p).read_text().splitlines()[0])) for p in files})
    prior_txt=subprocess.run([sys.executable,str(DATA_DIR/'score.py'),str(prior_npz),str(score_folder)],cwd=PROJECT,text=True,capture_output=True,check=True).stdout
    prior_mean=float(re.search(r'^mean ([0-9.]+)$',prior_txt,re.M).group(1))
    prior_npz.unlink()
    if staged is not None:
        for p in staged.glob('*.toml'): p.unlink()
        staged.rmdir()
    fig,ax=plt.subplots(figsize=(8,5))
    for s in scores[budgets[0]]: ax.plot(budgets,[scores[b][s] for b in budgets],color='0.75',lw=.7)
    ax.plot(budgets,means,'o-',color='tab:blue',label='Mean W1')
    ax.axhline(prior_mean,color='tab:orange',lw=1,ls='--',label=f'Prior-only mean ({prior_mean:.3f} nm)')
    ax.set(xlabel='Instrument time budget (s)',ylabel='W1 (nm)',title=f'{a.folder}: diameter estimate error'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'w1_vs_time_{a.folder}.png',dpi=160); plt.close(fig)
    print(json.dumps({'folder':a.folder,'samples':len(results),'budgets':budgets,'means':means,'prior_mean':prior_mean,'wall_s':{r['sample']:r['wall_s'] for r in results},'errors':{r['sample']:r['error'] for r in results if r['error']}},indent=2))

if __name__=='__main__': main()
