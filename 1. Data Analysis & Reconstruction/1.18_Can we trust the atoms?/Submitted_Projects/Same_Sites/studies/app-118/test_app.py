"""Headless run of app.py under Streamlit. Usage: <app python> -E -B test_app.py"""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
at=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=180).run();n=0
def ok(tag):
    global n
    assert not at.exception,(tag,[e.value for e in at.exception]);n+=1;print('ok',tag,'|',[m.value for m in at.metric])
ok('default')
for c in(0.05,0.10,0.40):at.select_slider(key='cut').set_value(c).run();ok('cutoff %.2f'%c)
for s in(2.0,0.5):at.slider(key='sigma').set_value(s).run();ok('width %.1f'%s)
[b for b in at.button if 'Starter' in b.label][0].click().run();ok('reset');assert at.session_state['cut']==0.25 and at.session_state['sigma']==1.0
for i in range(10):at.selectbox(key='frame').set_value(i).run();ok('frame %d'%(i+1))
at.number_input(key='pixel').set_value(15.0).run();ok('pixel size 15');assert any('raw_pm' in str(d.value.columns) for d in at.dataframe)
at.number_input(key='apparent').set_value(0.0).run();ok('apparent 0');at.number_input(key='apparent').set_value(25.0).run();ok('apparent 25')
at.number_input(key='apparent').set_value(-10.0).run();ok('apparent -10');assert any(m.value.startswith('-') for m in at.metric),[m.value for m in at.metric]
at.number_input(key='apparent').set_value(10.0).run()
for o in('stays','follows','moves opposite','unknown'):at.selectbox(key='oxygen').set_value(o).run();ok('oxygen '+o)
at.selectbox(key='oxygen').set_value('moves opposite').run()
at.selectbox(key='oxygen').set_value('stays').run()
at.slider(key='range').set_value((9.0,16.0)).run();ok('range with no valid plane');assert any('failed a gate' in i.value for i in at.info),[i.value for i in at.info]
at.slider(key='range').set_value((3.1,25.0)).run();ok('full range');assert any('failed a gate' in i.value for i in at.info)
at.slider(key='range').set_value((3.1,3.1)).run();z=[m.value for m in at.metric if '–' in m.value]
at.selectbox(key='focus').set_value('within 4 nm').run();ok('focus within 4 nm');w=[m.value for m in at.metric if '–' in m.value];assert z and w and z!=w,(z,w)
at.selectbox(key='focus').set_value('unknown').run();ok('focus unknown');assert any('focus unknown' in i.value for i in at.info)
at.slider(key='range').set_value((3.1,6.2)).run();at.selectbox(key='focus').set_value('within 4 nm').run();ok('focus within 4 nm, two planes');assert any('3.1 nm only' in i.value for i in at.info)
at.selectbox(key='focus').set_value('zero').run();ok('focus zero');assert any('zero defocus' in c.value for c in at.caption)
for v in(3.1,9.4,25.0):at.select_slider(key='plane').set_value(v).run();ok('plane %.1f'%v)
at.button_group(key='show').set_value(['lost']).run() if hasattr(at,'button_group') else None;ok('pills lost only')
if hasattr(at,'button_group'):at.button_group(key='show').set_value([]).run();ok('pills none');assert any('No spacing' in i.value for i in at.info)
at.button_group(key='source').set_value('Upload').run();ok('upload with no file');print('infos',[i.value[:50] for i in at.info])
at.button_group(key='source').set_value('Saved frame').run();ok('back to saved frame')
if any(getattr(b,'key',None)=='weights' for b in getattr(at,'button_group',[])):
    at.button_group(key='weights').set_value('Retrained').run();ok('ensemble, retrained weights');assert at.session_state['weights']=='Retrained' and sum(' of ' in m.value for m in at.metric)>=3,[m.value for m in at.metric]
else:assert any('PyTorch' in i.value for i in at.info);print('ensemble tab: PyTorch not installed, hint shown')
print('PASSED',n,'steps; errors',len(at.error))
