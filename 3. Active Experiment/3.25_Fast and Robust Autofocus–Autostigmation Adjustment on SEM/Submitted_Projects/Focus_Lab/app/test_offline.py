from pathlib import Path
from playwright.sync_api import sync_playwright
import tempfile,hashlib,os,json,csv
d=Path(__file__).resolve().parent
app=d/'Focus-Lab.html'
root=Path(os.environ['SEM_DATA']) if 'SEM_DATA' in os.environ else None
folder_out=Path(tempfile.mkdtemp(prefix='focus-lab-'))
print('Screenshots',folder_out)
digest=hashlib.sha256(app.read_bytes()).hexdigest()
errors=[]
with sync_playwright() as pw:
    br=pw.chromium.launch(channel='msedge',headless=True)
    for w,h in [(1380,940),(390,844)]:
        page=br.new_page(viewport=dict(width=w,height=h),offline=True)
        page.set_default_timeout(6500)
        page.on('pageerror',lambda e: errors.append(str(e)))
        page.on('request',lambda r: errors.append('network') if r.url.startswith('http') else None)
        page.goto(app.as_uri(),timeout=30000)
        click=page.click;sel=page.select_option;js=page.evaluate
        def nav(k):click('[data-nav="'+k+'"]');size()
        def size():
            assert not errors,errors[:3]
            assert js("document.documentElement.scrollWidth<=innerWidth+1"),(w,js("document.documentElement.scrollWidth"),js('active'))
            assert not js("/undefined|NaN|Infinity/.test(document.body.innerText)")
        def export():
            with page.expect_download() as save:click('#export')
            dl=save.value
            with open(dl.path(),encoding='utf-8-sig',newline='')as f:
                rows=list(csv.DictReader(f));assert rows
                return rows
        def shot(name):
            size();page.screenshot(path=str(folder_out/(name+'.png')))
        def decoded():
            js('Promise.all(Array.from(document.querySelectorAll("main img"),im=>im.decode()))')
        decoded()
        assert js("len===17&&at===16&&D.cases.length===10&&Object.keys(images).length===541")
        shot('wide' if w>500 else 'phone')
        if w>500:
            js("""()=>{let n=0;for(let key in poses)for(let cap of [20,25]){
            let {seq,ok,strict,exit,steps}=unpack(key,cap);
            if(seq.length>cap||correct(seq.at(-1))!==!!ok||travel(seq)!==steps||!!strict!==(!!ok&&!seq.some(r=>r.ext)))throw Error(key)
            n++} if(n!==50692)throw Error('wrong count')}""")
            js("""async()=>{for(const k in images){let t=new Image();t.src=pic(k);await t.decode();if(!t.naturalWidth)throw Error(k)}}""")
        click('#right');click('#zoom');assert js("$('detail').classList.contains('big')");page.keyboard.press('Escape')
        click('#help');assert js("$('guide').open");page.keyboard.press('Escape')
        click('#compare [data-k="1"]');assert js('at===19 && len===20')
        click('#first');click('#next');click('#prev');sel('#speed','4');click('#play')
        page.locator('#prev:enabled').wait_for();click('#play');assert js('!clock')
        click('#last');click('#jumps button:nth-child(2)');assert js("at===12")
        page.keyboard.press('ArrowRight');assert js("at===13")
        for v in ['p32','p15','p10','p35']:
            sel('#case',v)
            for r in ['2','4','6']:
                sel('#reserve',r)
                if page.is_enabled('#last'):click('#last')
                decoded();size()
                assert js("correct(frames.at(-1))&&!correct(base.frames.at(-1))")
        assert len(export())==36
        click('#app section.below button');assert js("active==='Benchmarks'&&br===6&&gv==='vol_35'")
        nav('Replay')
        for i in range(10):
            sel('#case',str(i));click('#last');decoded();size()
            if i==1:
                click('[data-j="20"]');assert 'False confidence' in page.inner_text('#insight')
        nav('Tune');decoded()
        if w>500:shot('Tune')
        click('#steps button:enabled');assert js('historyM.length===2')
        assert 'z' not in export()[0]
        click('#restart');assert js("historyM.length===1")
        click('#new')
        for k in range(10):
            delta=js("historyM.at(-1).p")
            if not any(delta):break
            i=next(i for i,v in enumerate(delta) if v)
            click(f'[data-axis="{i}"][data-step="{-1 if delta[i]>0 else 1}"]')
        click('#stop');assert 'Exact stop' in page.inner_text('.notice')
        click('#review');click('#tNext');size();page.keyboard.press('Escape')
        assert export()[-1]['arm']=='Agreement'
        sel('#manualCap','20');js('()=>{while(!stopped)document.querySelector("#steps button:enabled").click()}')
        assert js("historyM.length===20");size()
        if w>500:
            with tempfile.TemporaryDirectory() as td:
                folder=Path(td)/'vol_01';folder.mkdir()
                (folder/js("poses[bankKeys[1][0]][0]")).write_bytes(b"bad")
                page.set_input_files('#local',str(folder))
                page.locator('#loadMsg').filter(has_text='Checksum mismatch').wait_for()
                assert js('vol===10')
        if w>500 and root is not None:
            page.set_input_files('#local',str(root/'vol_01'))
            page.locator('#loadMsg').filter(has_text='Verified 343').wait_for(timeout=30000)
            assert js("vol===1&&!loading")
            decoded();click('#stop');click('#review');click('#tNext');page.keyboard.press('Escape');click('#builtin');assert js('vol===10')
        nav('Benchmarks');click('[data-k="results"]')
        if w>500:shot('Benchmarks')
        assert '74.72%' in page.inner_text('#bench')
        for s in ['volume','date','dual']:
            sel('#split',s)
            for c in js("Array.from($('cap').options,o=>o.value)"):
                sel('#cap',c);size()
                assert page.locator('#blocks button').count()==(33 if s=='dual' else 40)
                if c=='25':assert {'volume':'85.00%','date':'84.24%','dual':'81.06%'}[s] in page.inner_text('.kpis')
            for m in ['exit','strict','travel','requests','exact']:sel('#metric',m);size()
            click('#blocks button:last-child')
        assert export()[0]['split']=='dual'
        click('[data-k="return"]')
        for cap in [20,25]:
            sel('#gcap',str(cap))
            for r in [2,4,6]:
                sel('#gres',str(r));click('#gb button:first-child');size()
                if r==4:assert ('62.95%' if cap==20 else '75.81%')in page.inner_text('.kpis')
        assert len(export())==41
        click('[data-k="tests"]');size();assert len(export())>40
        nav('Stress')
        if w>500:shot('Stress')
        for group in ['other','paper']:
            sel('#field',group)
            for noise in ['sim','paired']:
                sel('#noise',noise);size()
                assert page.locator('tbody tr').count()==(9 if noise=='sim' else 5)
        for i in range(10):sel('#site',str(i));size()
        page.focus('#foc');page.keyboard.press('End');assert '+15' in page.inner_text('#offset')
        assert len(export())==16
        if w<500:
            for width in [320,360,412,768,960,1024,1280]:
                page.set_viewport_size(dict(width=width,height=820))
                for k in ['Tune','Benchmarks','Stress','Replay']:nav(k)
        assert not errors,errors
        print('Passed offline Edge',w,h,flush=True)
        page.close()
    print('Edge',br.version,'SHA-256',digest)
    (folder_out/'tested.json').write_text(json.dumps(dict(browser='Edge '+br.version,app_sha256=digest,qa_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),errors=errors),indent=2))
    br.close()
