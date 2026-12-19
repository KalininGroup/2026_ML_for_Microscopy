from mic3.validator.discover import dispatch
from mic3.validator.sandbox import Meter,execute
import pytest


def test_isolation():
    code = """import os
for path in ('/etc/passwd','/proc/self/environ','/Users/edu/mic3-temview-audit/README.md','../.env'):
    try: open(path)
    except PermissionError: print('denied')
    else: raise ValueError('read')
print(np.mean([1,3]))
"""
    r=execute(code,None)
    assert r['stdout']=='denied\n'*4+'2.0\n',r


def test_gate_and_limits():
    m=Meter(0)
    assert dispatch(dict(turns=[],arm="none"),dict(action="run_experiment",code="pass"),m)=={"error":"GATE_REFUSED"}
    with pytest.raises(PermissionError):
        m.call(None,"acquire",[],{})
    with pytest.raises(PermissionError):
        m.call(None,"__getattribute__",[],{})


def test_sandbox_blocks_real_repo_vendor_and_external_io():
    from pathlib import Path
    from mic3.instrument.paths import resolve_vendor_paths
    paths=[str(Path(s).resolve()) for s in ("findings","results","patches","src/mic3",".env")]
    paths.append(str(resolve_vendor_paths().temview_root))
    code = f"""import os, ctypes
for path in {paths!r}:
    try: os.open(path, os.O_RDONLY)
    except PermissionError: pass
    else: raise AssertionError('open')
assert ctypes.CDLL(None,use_errno=True).socket(2,1,0)==-1 and ctypes.get_errno()==1
for fn in [os.fork, lambda: os.open('new',os.O_CREAT|os.O_WRONLY)]:
    try: fn()
    except PermissionError: pass
    else: raise AssertionError('unexpected capability')
print('ok')
"""
    assert execute(code,None)["stdout"]=="ok\n"


def test_matrix_registry_and_content_hashes():
    from pathlib import Path
    import hashlib
    import json
    import zlib
    from mic3.validator.replay import verify

    directory=Path("results/validator")
    rows=json.loads((directory/"scorecard.json").read_text())
    assert len(rows)==6 and sum(r["acquisitions"] for r in rows)==206
    for row in rows:
        path=directory/(row["run"]+".json")
        run=json.loads(path.read_text())
        assert row["sha256"]==run["sha256"]
        assert verify(path)["acquisitions"]==row["acquisitions"]
        assert "profile.js" not in run["instructions"]
        assert "findings/" not in run["instructions"]
        assert "run_experiment" in run["instructions"]
        assert run["turns"][row["turn"]-1]["result"]["reproduced"]
    for file in (directory/"arrays").glob("*.z"):
        assert hashlib.sha256(zlib.decompress(file.read_bytes())).hexdigest()==file.stem


def test_gate_rejects_non_submission_and_tampered_locks(tmp_path):
    import json
    from pathlib import Path
    from mic3.validator.gate import authorize, read_submission
    folder=Path("results/validator")
    with pytest.raises(ValueError,match="No reproduced"):
        read_submission(folder/"opus-live.json",1)
    lock=json.loads((folder/"locks/01/lock.json").read_text())
    lock["tolerance"]=1e10
    (tmp_path/"lock.json").write_text(json.dumps(lock))
    with pytest.raises(ValueError,match="Changed lock"):
        authorize(folder,tmp_path)


def test_fix_path_constraints_and_exact_replacement(tmp_path):
    from mic3.validator.fix import source,replacement
    js=tmp_path/"js"
    js.mkdir()
    (js/"sample.js").write_text("one\ntwo\n")
    (js/"symlink.js").symlink_to(js/"sample.js")
    for path in ["../bad.js","js/../README.md","js/symlink.js","/etc/passwd","js/example.py"]:
        with pytest.raises(ValueError):
            source(tmp_path,path)
    req=dict(file="js/sample.js",old="one",new="three",root_cause="test")
    diff=replacement(tmp_path,req)
    assert "-one\n+three" in diff
    with pytest.raises(ValueError):
        replacement(tmp_path,req | {"old":"missing"})


def test_budget_is_shared_by_discovery_and_fresh_reproduction():
    from types import SimpleNamespace
    import numpy as np
    fake=SimpleNamespace(acquire=lambda: SimpleNamespace(arrays={"a":np.ones(2)},meta={}))
    meter=Meter(1)
    assert "arrays" in meter.call(fake,"acquire",[],{})
    with pytest.raises(PermissionError):
        meter.call(fake,"acquire",[],{})
    assert meter.used==1


def test_stage_b_receipts_match_edits_and_control_indices():
    from pathlib import Path
    from mic3.scientist.bench import digest
    import json
    controls=json.loads(Path("results/patch_validation.json").read_text())["preserved"]
    for issue,trial,name in [("01","fix","candidate"),("02","expanded","expanded")]:
        folder=Path("results/validator/locks")/issue
        proof=json.loads((folder/"lock.json").read_text())
        assert proof.pop("sha256")==digest(proof)
        assert proof["standalone_sha256"]==digest((folder/"repro.py").read_text())
        receipt=json.loads((folder/(trial+".json")).read_text())
        assert receipt.pop("sha256")==digest(receipt)
        assert receipt["lock"]==digest({k:v for k,v in proof.items() if k not in ("matrix","standalone_sha256")})
        result=receipt["turns"][-1]["result"]
        assert result["diff"]==(folder/(name+".patch")).read_text()
        assert result["passed"] and result["controls"]==controls
        assert abs(proof["before"]["metric"])>proof["tolerance"]>=abs(result["metric"])
