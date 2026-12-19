"""Exercise the local artifact in offline headless Chromium, including empty filters."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
base=Path(__file__).parent.resolve()
directory=Path(sys.argv[1])
directory.mkdir(exist_ok=True,parents=True)
browser_path=next((Path.home()/'AppData/Local/ms-playwright/chromium_headless_shell-1248').rglob('chrome-headless-shell.exe'),None)
with sync_playwright() as pw:
 br=pw.chromium.launch(executable_path=str(browser_path) if browser_path else None,headless=True)
 for name,width in [('large',1220),('small',390)]:
    pg=br.new_page(viewport=dict(width=width,height=1000),offline=True)
    errors=[]
    pg.on('pageerror',lambda e: errors.append(str(e)))
    pg.set_default_timeout(10000)
    pg.goto((base/'Map.html').as_uri())
    pg.wait_for_function('document.getElementById("rate").textContent.length > 10')
    assert pg.locator('#field option').count()==18
    assert pg.locator('#truth').is_hidden()
    assert pg.evaluate("document.body.scrollWidth <= window.innerWidth")
    pg.screenshot(path=str(directory/(name+'.png')),full_page=True)
    first=pg.locator('#name').inner_text()
    pg.locator('#next').click()
    assert pg.locator('#name').inner_text()!=first
    pg.locator('#prev').click()
    assert pg.locator('#name').inner_text()==first
    pg.locator('#overview').click()
    pg.locator('#reveal').click()
    assert 'Fitted discrepancy' in pg.locator('#truth').inner_text()
    for i in [1,6,9,13,17]:
        pg.locator('#field').select_option(str(i))
        pg.wait_for_function('im.complete && im.naturalWidth>0 && rows.length>1 && rows[0]===f.points[0]')
        for k in ('0','1','2','-1'):
            pg.locator('#filter').select_option(k)
            assert pg.evaluate('rows.length===0 || rows.every(q=>+$("filter").value<0||cat(q)==+$("filter").value)')
    assert pg.evaluate("document.body.scrollWidth <= window.innerWidth")
    assert not errors,errors
    pg.close()
    print(name,'passed')
 if len(sys.argv)>2:
    pg=br.new_page(offline=True)
    pg.goto(Path(sys.argv[2]).resolve().as_uri())
    pg.wait_for_function('document.getElementById("rate").textContent.length > 10',timeout=8000)
    assert pg.locator('#reveal').is_hidden()
    print('Single image, hidden reference,',pg.locator('#rate').inner_text())
 br.close()
