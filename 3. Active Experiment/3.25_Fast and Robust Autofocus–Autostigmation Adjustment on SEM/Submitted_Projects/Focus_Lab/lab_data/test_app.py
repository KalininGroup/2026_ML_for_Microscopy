"""Exercise the local Streamlit interface with the upstream dataset disconnected."""
from pathlib import Path
import sys,os,zipfile,hashlib,io
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

root=Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.pop("SEM_DATA",None)
assert __debug__
with np.load(root/"control-study/features/vol_01.npz",allow_pickle=False) as data:
    expected={tuple(u):k.decode() for u,k in zip(data["xyz"],data["keys"])}
with zipfile.ZipFile(root/"lab_data/vol_01.zip") as z:
    assert len(z.namelist())==len(expected)==343
    for q,h in expected.items():
        im=Image.open(io.BytesIO(z.read("_".join(map(str,q))+".png")))
        assert hashlib.sha256(np.asarray(im.convert("L")).tobytes()).hexdigest()==h
print("343 recorded PNGs verified")
t=AppTest.from_file(str(root/'app.py'),default_timeout=30)
runs=0
def check():
    global runs
    t.run()
    assert len(t.exception)==0,[e.message for e in t.exception]
    runs+=1

check()
assert len(t.error)==1 and 'Request 7' in t.error[0].value
assert [x.value for x in t.metric]==['76.37%','47.94%','79.01%','82.47%']
t.toggle(key="use_guard").set_value(True)
check()
assert not t.error and any("23 requests" in m.value for m in t.markdown)
t.button(key="wall_requestend").click()
check()
assert t.slider(key="wall_request").value==24
t.slider(key="wall_limit").set_value(3)
check()
t.toggle(key="use_guard").set_value(False)
check()
assert not t.error
t.button_group(key="view").set_value("equal")
check()
assert "0.43" in t.metric[0].value and t.metric[2].value=='4 of 7'
assert any("Only volume 01" in c.value for c in t.caption)
assert any("fifth arm stayed closed" in c.value for c in t.caption)
assert any("93.86%" in str(df.value) for df in t.dataframe)
t.slider(key="eqtarget").set_value(63)
t.slider(key="eqstart").set_value(0)
check()
t.selectbox(key="eqdate").set_value("2026-08-27")
check()
assert t.selectbox(key="eqvol").value in ('vol_16','vol_17')
assert any("Coordinates only" in i.value for i in t.info)
t.button_group(key="view").set_value("native")
check()
assert '183' in t.info[0].value
assert any("Diagnostic failure case" in c.value for c in t.warning)
for setting in ('strict','clamp','open'):
    t.radio(key="rlenv").set_value(setting)
    check()
    t.toggle(key="rlguard").set_value(not t.toggle(key="rlguard").value)
    check()
t.selectbox(key='rldate').set_value('2026-04-03')
check()
t.button_group(key="view").set_value("audit")
check()
assert t.metric[0].value.startswith('1.56')
for key in ('wall','translated','custom'):
    t.selectbox(key="audit_design").set_value(key)
    check()
    assert not t.error
t.text_area[0].set_value('[]')
check()
assert t.error
print(runs,'Streamlit states passed without SEM_DATA')
