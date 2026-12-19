"""Private browser QA for the local offline page."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
wd=Path(__file__).parent.resolve()
site=(wd/'Inspect.html').as_uri()
with sync_playwright()as pw:
    path=next((Path.home()/'AppData/Local/ms-playwright/chromium_headless_shell-1248').rglob('chrome-headless-shell.exe'),None)
    browser=pw.chromium.launch(executable_path=str(path) if path else None,headless=True)
    for x,y in [(1240,880),(390,844)]:
        page=browser.new_page(viewport=dict(width=x,height=y))
        page.route('https://**',lambda route:route.abort())
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(site)
        page.wait_for_function('document.querySelectorAll(".bar").length==7',timeout=6500)
        page.screenshot(path=str(wd/('preview-'+str(x)+'.png')),full_page=True)
        n=page.evaluate("""async()=>{let n=0;
        for(const bar of document.querySelectorAll('.bar')){
            bar.click();
            let choice=document.querySelector('#pick'),policy=document.querySelector('#policy');
            for(const opt of choice.options){
                choice.value=opt.value;choice.onchange();
                for(let i=0;i<2;++i){
                    policy.value=String(i);policy.onchange();
                    if(document.body.scrollWidth>window.innerWidth)throw Error('overflow');
                    await Promise.all([...document.images].map(x=>x.decode()));
                    if(![...document.images].every(x=>x.naturalWidth===388 && x.naturalHeight===388))throw Error('frame');
                    if(/undefined|NaN|Infinity/.test(document.body.innerText))throw Error('field');
                    if(document.querySelectorAll('#detail td').length!==8)throw Error('row');
                    n++;
                }
            }
        }
        document.querySelector('details').open=true;return n;}""")
        assert not errors and n>=14,errors
        print('Passed',n,'settings for',x,'px')
        page.close()
    browser.close()

