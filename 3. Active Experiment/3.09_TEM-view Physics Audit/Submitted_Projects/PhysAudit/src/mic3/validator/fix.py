"""Stage B. A new conversation sees only locked evidence and scoped source tools."""
import argparse
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from mic3.instrument.paths import resolve_vendor_paths
from mic3.scientist import api
from mic3.scientist.bench import digest, encode
from mic3.scientist.run import record
from .discover import action, PIN
from .gate import authorize
from .replay import require

GUIDE = """Localize and correct only this experimentally proven simulator issue. Give one JSON
action at a time, with a brief public justification. You have ten decisions and up to three tests.
{"action":"search_simulator_code","query":"literal substring"} searches JS, ignoring case.
{"action":"read_simulator_file","file":"js/example.js","start":100,"count":35} (1-based).
{"action":"test_patch","file":"js/example.js","old":"unique exact text","new":"replacement",
"root_cause":"explain the relevant file, line and mechanism"} produces and tests a unified diff on
a fresh copy of the pin. One minimal edit per attempt. No hardcoded answers, file or system APIs,
test changes or unrelated refactoring. Preserve all unaffected physics. Stop after a passing test.
{"action":"finish","summary":"explanation with file and line"}. No access to other investigations."""


def source(root, name):
    require(isinstance(name,str) and re.fullmatch(r"js/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+[.]js",name),
            "Use a JS file within js/")
    path=root/name
    require(path.is_file() and path.resolve()==path and path.is_relative_to(root/"js"),"Invalid source path")
    return path


def view(root, req):
    if req["action"]=="search_simulator_code":
        term=req["query"].lower().strip()
        require(len(term)>=3,"Specify a more precise query")
        hits=[]
        for path in sorted((root/"js").rglob("*.js")):
            if path.resolve()!=path:
                continue
            for i,line in enumerate(path.read_text().splitlines(),1):
                j=line.lower().find(term)
                if j>=0:
                    hits.append(f"{path.relative_to(root)}:{i} {line[max(0,j-100):j+180]}")
                    if len(hits)>=22:
                        return hits
        return hits
    path=source(root,req["file"])
    start=max(1,int(req["start"]))
    end=start+min(55,max(1,int(req.get("count",35))))
    return "\n".join(f"{i} {line}" for i,line in enumerate(path.read_text().splitlines(),1)
                     if start<=i<end)[:9000]


def replacement(root, req):
    require(req.get("root_cause"),"Explain the localized cause")
    edits=req.get("edits",[req])
    require(isinstance(edits,list) and 1<=len(edits)<=12,"Use one to twelve exact edits")
    originals, work = {}, {}
    for edit in edits:
        name=edit.get("file",req.get("file"))
        if name not in originals:
            originals[name]=work[name]=source(root,name).read_text()
        old,new=edit["old"],edit["new"]
        require(isinstance(old,str) and old and work[name].count(old)==1,
                f"Old text must match once in {name}: {str(old)[:100]}")
        require(isinstance(new,str) and new!=old and max(len(old),len(new))<=6000,"Keep edits small")
        work[name]=work[name].replace(old,new,1)
    return "".join(line for name in work for line in difflib.unified_diff(
        originals[name].splitlines(True),work[name].splitlines(True),"a/"+name,"b/"+name))


def test_edit(root, diff, proof):
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        clone=work/"pin"
        shutil.copytree(root,clone,symlinks=True)
        subprocess.run(["git","apply","-"],input=diff,text=True,cwd=clone,check=True,capture_output=True)
        shim=work/"node"
        shim.write_text("#!"+sys.executable+" -I\n"+Path(__file__).with_name("node_guard.py").read_text())
        shim.chmod(0o700)
        env=dict(PATH=str(work)+os.pathsep+os.environ["PATH"],TEMVIEW_ROOT=str(clone),
                 TEMVIEW_KIT=str(resolve_vendor_paths().kit_dir),AUDIT_NODE=shutil.which("node"),
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",NUMBA_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
        trial=subprocess.run([sys.executable,"campaign/check_candidate.py"],env=env,input=encode(proof),
                             capture_output=True,text=True,timeout=600)
        if trial.returncode:
            return dict(passed=False,error=trial.stderr[-750:].replace(str(work),"<temp>"))
        result=json.loads(trial.stdout.splitlines()[-1])
        result["passed"]=bool(result["within_tolerance"] and result.get("independent",{}).get("after")=="PASS"
                              and sum(r["passed"] for r in result.get("controls",{}).values())==107)
        return result


def export(root):
    paths=resolve_vendor_paths()
    root.mkdir()
    with tempfile.TemporaryFile() as f:
        subprocess.run(["git","-C",paths.temview_root,"archive",PIN],stdout=f,check=True)
        f.seek(0)
        subprocess.run(["tar","-xf","-","-C",root],stdin=f,check=True)
    env=dict(os.environ,TEMVIEW_ROOT=str(root))
    subprocess.run([sys.executable,"-c","from mic3.instrument.client import Instrument; Instrument().close()"],
                   env=env,check=True,timeout=45)


EXPANDED = """
This second engineering trial tests the full independently proven scope of finding 02.
The acceptance suite requires fresh shot noise on realistic exports of TEM and STEM images
(unit-gain control: expected normalized RMS sqrt(mean image / (dose * pixel_A^2))), diffraction,
CBED and Ronchigram patterns, and raw 4D plus virtual image. For 4D recompute virtual and
centre-of-mass arrays from the same raw draw, with detector_mrad_per_px calibration.
Do not change ideal data or double-noise other modes. Account for units and avoid mutation of
cached arrays. Read the relevant export path before editing. test_patch accepts multiple edits:
{"action":"test_patch","file":"js/example.js","edits":[{"old":"...","new":"..."},...],
"root_cause":"specific file, line and mechanism"}. Use compact exact anchors. Each attempt starts
again from pristine code. You have 14 decisions and 3 tests. Prioritize a complete first attempt."""


def fix(directory, proof_dir, model, expanded=False):
    proof=authorize(directory,proof_dir)
    require(not expanded or proof["issue"]=="02","Expanded test is only for 02")
    target=proof_dir/("expanded.json" if expanded else "fix.json")
    target.touch(exist_ok=False)
    history=[]
    brief=GUIDE+"\nLocked evidence: "+encode({k:proof[k] for k in ("finding","before","tolerance")})
    if expanded:
        brief+=EXPANDED
    run=dict(pin=PIN,model=model,header=brief,lock=digest(proof),turns=history)
    count=0
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()/"pin"
        export(root)
        limit=14 if expanded else 10
        for i in range(limit):
            context=[[t["request"],{k:v for k,v in t["result"].items() if k not in ("controls","diff")}]
                     for t in history]
            prompt=brief+"\nHistory: "+encode(context)+f"\nTurn {i+1}/{limit}, tests left {3-count}"
            reply=api.ask(model,prompt,max_output=9000 if expanded else 6144)
            req={"action":"invalid"}
            result={}
            try:
                req=action(reply["text"])
                op=req["action"]
                if op in ("search_simulator_code","read_simulator_file"):
                    result["source"]=view(root,req)
                elif op=="test_patch" and count<3:
                    count+=1
                    diff=replacement(root,req)
                    result=test_edit(root,diff,proof)
                    result["diff"]=diff
                    if result["passed"]:
                        (proof_dir/("expanded.patch" if expanded else "candidate.patch")).write_text(diff)
                elif op=="finish":
                    result["finished"]=True
                else:
                    raise ValueError("Invalid tool or no tests left")
            except (ValueError,TypeError,KeyError,subprocess.SubprocessError) as e:
                result["error"]=str(e)[:400]
            history.append(dict(request=req,reply=reply,prompt_sha256=digest(prompt),result=result))
            record(target,run)
            print(i+1,req.get("action"),result.get("passed"),result.get("error",""),flush=True)
            if result.get("passed") or result.get("finished") or count>=3:
                break
    run["sha256"]=digest(run)
    record(target,run)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--paid",action="store_true",required=True)
    p.add_argument("--directory",type=Path,default=Path("results/validator"))
    p.add_argument("--proof",type=Path,required=True)
    p.add_argument("--model",choices=api.RATES,default="claude-opus-5-5")
    p.add_argument("--expanded",action="store_true")
    args=p.parse_args()
    fix(args.directory,args.proof,args.model,args.expanded)
