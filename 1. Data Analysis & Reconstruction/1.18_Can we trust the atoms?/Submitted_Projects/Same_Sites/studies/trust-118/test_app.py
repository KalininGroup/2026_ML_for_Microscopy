"""Headless run of app.py under Streamlit. Usage: <app python> -E -B test_app.py"""
import sys,io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
from streamlit.testing.v1 import AppTest
M=lambda at:[(m.label,m.value) for m in at.metric];msg=lambda at:[x.value for x in list(at.warning)+list(at.success)]
at=AppTest.from_file('app.py',default_timeout=300).run();assert not at.exception,[e.value for e in at.exception]
print('saved frame:',M(at));assert len(at.metric)==3 and len(at.dataframe)==2
at.sidebar.slider[0].set_value(4.0).run();assert not at.exception;print('threshold 4.0:',M(at));assert at.metric[1].value=='0'
at.sidebar.radio[0].set_value('Simulated SrTiO₃ scene').run();assert not at.exception,[e.value for e in at.exception]
print('null scene:',msg(at));assert any(x.startswith('Uncalibrated') for x in msg(at))
def scene(name):
    at.sidebar.selectbox[0].set_value(name).run();assert not at.exception,[e.value for e in at.exception];return msg(at)
r=scene('Ti moves 10 pm, O stays');print('Ti+10:',M(at),r,[m.value for m in at.markdown if 'imposed' in m.value]);assert any('true Ti shift' in x for x in r) and at.metric[0].value=='49'
r=scene('O moves 10 pm, Ti stays');print('O+10:',r);assert any('oxygen behaviour unknown' in x for x in r)
r=scene('Ti and O move 10 pm together');print('joint+10:',r);assert any('true Ti shift' in x for x in r)
at.sidebar.select_slider[0].set_value(2).run();assert not at.exception;print('9.4 nm:',msg(at));assert any('failed a gate' in x for x in msg(at))
at.sidebar.toggle[1].set_value(False).run();assert not at.exception and len(at.metric)==0
at.sidebar.radio[0].set_value('Upload').run();assert not at.exception;print('upload:',[x.value for x in at.info])
print('app test passed')
