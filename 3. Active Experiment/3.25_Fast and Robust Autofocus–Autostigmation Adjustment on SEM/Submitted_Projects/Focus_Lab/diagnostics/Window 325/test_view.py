"""Headless, local-only Playwright CLI smoke test for the packaged offline view."""
from pathlib import Path
from playwright.sync_api import sync_playwright
here=Path(__file__).resolve().parent
out=here/'output/playwright'
out.mkdir(parents=True,exist_ok=True)
with sync_playwright()as pw:
    path=next((Path.home()/'AppData/Local/ms-playwright/chromium_headless_shell-1248').rglob('chrome-headless-shell.exe'),None)
    browser=pw.chromium.launch(executable_path=str(path) if path else None,headless=True)
    for x,y in [(1240,880),(390,844)]:
        page=browser.new_page(viewport=dict(width=x,height=y),offline=True)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((here/'Replay.html').as_uri())
        snap=page.locator('body').aria_snapshot()
        (out/('page-'+str(x)+'.txt')).write_text(snap,encoding='utf8')
        assert 'Show full grid at request 7' in snap and 'Hybrid' in snap
        assert page.locator('#status').inner_text()=='Exit' and page.locator('#image').is_hidden()
        page.screenshot(path=str(out/('exit-'+str(x)+'.png')),full_page=True)
        page.get_by_role('button',name='Show full grid at request 7').click()
        page.wait_for_function('document.querySelector("#image").naturalWidth===388')
        assert page.locator('#counter').inner_text()=='Request 7 of 24'
        page.screenshot(path=str(out/('image-'+str(x)+'.png')),full_page=True)
        for i in range(5):
            page.get_by_role('combobox').select_option(str(i))
            page.get_by_role('button',name='Show last request').click()
            assert page.locator('#status').inner_text()==('Exit' if i==1 else 'Exact stop')
            page.get_by_role('button',name='Previous request').click()
            assert page.locator('#status').inner_text()=='Frame acquired'
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert not errors,errors
        print('controls, image and layout passed',x)
    page=browser.new_page(viewport=dict(width=1160,height=664),offline=True)
    for name in ('wall','translated'):
        page.goto((here/(name+'.svg')).as_uri())
        page.screenshot(path=str(out/(name+'.png')))
    browser.close()
