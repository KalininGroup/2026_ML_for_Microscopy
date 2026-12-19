from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=__import__('os').environ.get('CHROMIUM_PATH'),args=['--no-sandbox'])
 page=b.new_page(viewport={'width':1536,'height':960},device_scale_factor=1,accept_downloads=True)
 errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 page.set_content((Path(__file__).resolve().parents[1] / 'index.html').read_text());page.wait_for_timeout(500)
 print('initial',page.locator('#rawMAE').inner_text(),page.locator('#outMAE').inner_text(),page.locator('#demoF1').inner_text(),page.locator('#flagCount').inner_text())
 assert page.locator('#rawMAE').inner_text()=='20.49';assert page.locator('#outMAE').inner_text()=='8.91';assert page.locator('#flagCount').inner_text()=='2'
 page.locator('[data-preset=neutral]').click();page.wait_for_timeout(250);assert page.locator('#demoF1').inner_text()=='N/A'
 page.locator('[data-preset=warm]').click();page.wait_for_timeout(250);assert page.locator('#rawMAE').inner_text()=='20.49'
 page.locator('[data-preset=hard]').click();page.wait_for_timeout(300);print('hard',page.locator('#rawMAE').inner_text(),page.locator('#outMAE').inner_text(),page.locator('#demoF1').inner_text())
 page.locator('#engine').select_option('spatial');page.wait_for_timeout(300);print('spatial',page.locator('#outMAE').inner_text(),page.locator('#demoF1').inner_text())
 page.locator('[data-view=split]').click();page.locator('#wipe').fill('30');assert '30%' in page.locator('#splitOut').get_attribute('style')
 page.locator('[data-view=map]').click();assert page.locator('#correctTitle').inner_text().lower().endswith('map')
 page.locator('#wellGrid button').filter(has_text='A1').click();assert page.locator('#wellId').inner_text()=='A1'
 page.locator('#artifact').select_option('occlusion');page.locator('#inject').click();page.wait_for_timeout(250);assert page.locator('#wTruth').inner_text()=='Dark obstruction'
 with page.expect_download() as d:page.locator('#export').click()
 print('export',d.value.suggested_filename);assert d.value.suggested_filename.endswith('.json')
 with page.expect_download() as png:page.locator('#snapshot').click()
 assert png.value.suggested_filename.endswith('.png');print('PNG export PASS')
 page.locator('[data-page=batch]').click();page.locator('#runBatch').click();page.wait_for_function("document.querySelector('#batchN').textContent==='12'",timeout=30000);print('batch',page.locator('#batchRaw').inner_text(),page.locator('#batchGlobal').inner_text(),page.locator('#batchSpatial').inner_text())
 with page.expect_download() as d:page.locator('#downloadBatch').click()
 print('csv',d.value.suggested_filename)
 page.locator('#batchRows button').first.click();page.wait_for_timeout(300);assert page.locator('#lab').is_visible()
 page.locator('[data-page=evidence]').click();assert page.locator('#evidence').is_visible();page.locator('[data-page=about]').click();assert page.get_by_text('Mohamed Othman Awsat Ayari').is_visible()
 page.set_viewport_size({'width':390,'height':844});page.locator('[data-page=lab]').click();page.locator('#reset').click();page.wait_for_timeout(300);print('mobile width',page.evaluate('document.documentElement.scrollWidth'),page.evaluate('innerWidth'))
 assert page.evaluate('document.documentElement.scrollWidth')==page.evaluate('innerWidth')
 print('errors',errors);assert not errors
 b.close()
