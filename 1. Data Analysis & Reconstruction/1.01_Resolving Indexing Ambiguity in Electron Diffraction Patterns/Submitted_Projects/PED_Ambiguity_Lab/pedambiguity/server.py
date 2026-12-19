"""Localhost-only upload/run service. Inputs stay on this computer."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from pathlib import Path
import uuid,json,threading,re,shutil,os,csv
from .pipeline import run,validated
from .manual import editor,revise,frame_view
JOBS={};EDIT_LOCK=threading.Lock();ROOT=Path("runs").resolve();HTML=Path(__file__).with_name("index.html");TOKEN=uuid.uuid4().hex;LOCK=threading.Lock()
def completed_runs():
    """List only prior fully completed runs in this installation."""
    out=[]
    if not ROOT.exists():return out
    for folder in ROOT.iterdir():
        summary=folder/"output"/"summary.json"
        manifest=folder/"output"/"manifest.json"
        if not folder.is_dir() or not re.fullmatch(r"[0-9a-f]{32}",folder.name) or not summary.is_file() or not manifest.is_file():continue
        try:
            info=json.loads(summary.read_text(encoding="utf-8"));m=json.loads(manifest.read_text(encoding="utf-8"))
            out.append(dict(id=folder.name,processed=info["processed"],name=", ".join(x["name"] for x in m["input_files"][:-1]),mtime=summary.stat().st_mtime))
        except (OSError,ValueError,KeyError):continue
    return sorted(out,key=lambda x:-x["mtime"])[:50]

def reopen_run(jid):
    if not re.fullmatch(r"[0-9a-f]{32}",jid):raise ValueError("Invalid run ID")
    if jid in JOBS:
        if JOBS[jid]["state"]!="completed":raise ValueError("Run is not complete")
        return
    path=ROOT/jid;out=path/"output"
    summary=json.loads((out/"summary.json").read_text(encoding="utf-8"));manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    saved=manifest["input_files"]
    available=sorted((x for x in (path/"inputs").glob("*/*") if x.is_file() and x.parent.name.isdigit()),key=lambda x:int(x.parent.name))
    # Original UI uploads CIF first then patterns in the user-selected order.
    cifs=[x for x in available if x.suffix.lower()==".cif"];files=[x for x in available if x.suffix.lower()!=".cif"]
    if len(cifs)!=1 or [(x.name,x.stat().st_size) for x in files+cifs]!=[(x["name"],x["size"]) for x in saved]:raise ValueError("Saved input files missing or changed")
    rows=[]
    with (out/"frames.csv").open(encoding="utf-8",newline="") as f:
        for raw in csv.DictReader(f):
            row={}
            for k,v in raw.items():
                if k in ("frame","detected","paired","inequivalent","proposal_count"):row[k]=int(v) if v else 0
                elif k in ("geom_rms_A","geom_rms_B","intensity_rms_A","intensity_rms_B","center_x","center_y"):row[k]=float(v) if v else None
                else:row[k]=v
            rows.append(row)
    if len(rows)!=summary["processed"]:raise ValueError("Saved frame results incomplete")
    JOBS[jid]=dict(state="completed",files=files,cif=cifs[0],dir=path,config=validated(manifest["parameters"]),processed=len(rows),rows=rows,error="",summary=summary)

class Handler(BaseHTTPRequestHandler):
    def respond(self,obj,status=200):
        b=json.dumps(obj).encode();self.send_response(status);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(b)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(b)
    def file(self,path,mime):
        if not path.is_file():return self.respond({"error":"Not found"},404)
        self.send_response(200);self.send_header("Content-Type",mime);self.send_header("Content-Length",str(path.stat().st_size));self.end_headers()
        with path.open("rb") as f:shutil.copyfileobj(f,self.wfile)
    def jsonbody(self):
        n=int(self.headers.get("Content-Length","0"))
        if n>65536:raise ValueError("Request body too large")
        return json.loads(self.rfile.read(n))
    def do_GET(self):
        u=urlparse(self.path);parts=u.path.strip("/").split("/")
        if u.path=="/":
            body=HTML.read_text(encoding="utf-8").replace("__SESSION_TOKEN__",TOKEN).encode("utf-8")
            self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8");self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(body);return
        if u.path=="/api/runs":return self.respond(completed_runs())
        if len(parts)>=3 and parts[:2]==["api","jobs"] and parts[2] in JOBS:
            job=JOBS[parts[2]]
            if len(parts)==3:
                with LOCK:obj={k:v for k,v in job.items() if k not in ("files","cif","dir")}
                return self.respond(obj)
            if len(parts)==6 and parts[3]=="editor" and parts[4].isdigit() and parts[5]=="view":
                if self.headers.get("X-Session")!=TOKEN:return self.respond({"error":"Invalid local session"},403)
                if job["state"]!="completed":return self.respond({"error":"Finish the batch before editing"},409)
                try:
                    query=parse_qs(u.query)
                    if any(len(v)!=1 for v in query.values()):raise ValueError("Duplicate view parameter")
                    with EDIT_LOCK:body=frame_view(job,int(parts[4]),{k:v[0] for k,v in query.items()})
                    self.send_response(200);self.send_header("Content-Type","image/png");self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(body)
                except (ValueError,OSError,RuntimeError) as exc:
                    if isinstance(exc,(BrokenPipeError,ConnectionResetError,ConnectionAbortedError)):return
                    return self.respond({"error":str(exc)},400)
                return
            if len(parts)==5 and parts[3]=="editor" and parts[4].isdigit():
                if job["state"]!="completed":return self.respond({"error":"Finish the batch before editing"},409)
                try:
                    with EDIT_LOCK:result=editor(job,int(parts[4]))
                    return self.respond(result)
                except (ValueError,OSError,RuntimeError) as exc:return self.respond({"error":str(exc)},400)
            if len(parts)>=6 and parts[3]=="manual" and parts[4].isdigit():
                directory=job["dir"]/"output"/"manual"/f"{int(parts[4]):06d}"
                if len(parts)==6 and parts[5]=="raw.png":return self.file(directory/"raw.png","image/png")
                if len(parts)==7 and re.fullmatch(r"[0-9a-f]{32}",parts[5]) and parts[6] in ("preview.png","spots.csv","audit.json"):
                    return self.file(directory/parts[5]/parts[6],{"preview.png":"image/png","spots.csv":"text/csv","audit.json":"application/json"}[parts[6]])
            if len(parts)==4 and parts[3] in {"frames.csv","observed_spots.csv","branch_evidence.json","manifest.json","summary.json"}:
                return self.file(job["dir"]/"output"/parts[3],"text/csv" if parts[3].endswith(".csv") else "application/json")
            if len(parts)==5 and parts[3]=="previews" and re.fullmatch(r"\d{6}\.png",parts[4]):return self.file(job["dir"]/"output"/"previews"/parts[4],"image/png")
        return self.respond({"error":"Not found"},404)
    def do_POST(self):
        if self.headers.get("X-Session")!=TOKEN:return self.respond({"error":"Invalid local session"},403)
        u=urlparse(self.path);parts=u.path.strip("/").split("/")
        try:
            if u.path=="/api/reopen":
                jid=self.jsonbody().get("id","")
                with LOCK:reopen_run(jid)
                return self.respond({"id":jid})
            if u.path=="/api/jobs":
                cfg=validated(self.jsonbody());jid=uuid.uuid4().hex;path=ROOT/jid;path.mkdir(parents=True)
                (path/"inputs").mkdir()
                JOBS[jid]=dict(state="uploading",files=[],cif=None,dir=path,config=cfg,processed=0,rows=[],error="")
                return self.respond({"id":jid})
            if len(parts)==5 and parts[:2]==["api","jobs"] and parts[2] in JOBS and parts[3]=="editor" and parts[4].isdigit():
                job=JOBS[parts[2]]
                if job["state"]!="completed":return self.respond({"error":"Finish the batch before editing"},409)
                body=self.jsonbody()
                if not isinstance(body,dict):raise ValueError("Expected manual review settings")
                if not EDIT_LOCK.acquire(blocking=False):return self.respond({"error":"Another spot edit is being processed"},409)
                try:return self.respond(revise(job,int(parts[4]),body))
                finally:EDIT_LOCK.release()
            if len(parts)!=4 or parts[:2]!=["api","jobs"] or parts[2] not in JOBS:return self.respond({"error":"Not found"},404)
            jid=parts[2];job=JOBS[jid]
            if job["state"]!="uploading":raise ValueError("Job already started")
            if parts[3]=="upload":
                qs=parse_qs(u.query);name=qs.get("name",[""])[0];role=qs.get("role",[""])[0]
                if not name or len(name)>180 or Path(name).name!=name or "\\" in name or any(ord(c)<32 for c in name):raise ValueError("Invalid filename")
                ext=Path(name).suffix.lower()
                if (role=="cif" and ext!=".cif") or (role=="patterns" and ext not in (".tif",".tiff",".zip",".blo")) or role not in ("cif","patterns"):raise ValueError("Unsupported input")
                if role=="cif" and job["cif"] is not None:raise ValueError("Only one CIF")
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<8*1024**3:raise ValueError("Invalid file length/8 GB prototype limit")
                # Preserve original basename, isolate filename collisions in numbered folders.
                directory=job["dir"]/"inputs"/str(len(job["files"])+(1 if job["cif"] else 0));directory.mkdir(exist_ok=True);dest=directory/name
                with dest.open("xb") as f:
                    left=n
                    while left:
                        b=self.rfile.read(min(1024*1024,left))
                        if not b:raise ValueError("Upload ended early")
                        f.write(b);left-=len(b)
                if role=="cif":job["cif"]=dest
                else:job["files"].append(dest)
                return self.respond({"name":name,"bytes":n})
            if parts[3]=="start":
                if job["cif"] is None or not job["files"]:raise ValueError("CIF and diffraction inputs required")
                job["state"]="running"
                def progress(p):
                    with LOCK:job["processed"]=p["processed"];job["elapsed_s"]=p["elapsed_s"];job["rows"].append(p["row"])
                def worker():
                    try:
                        summary=run(job["files"],job["cif"],job["dir"]/"output",job["config"],progress)
                        with LOCK:job.update(state="completed",summary=summary)
                    except Exception as exc:
                        with LOCK:job.update(state="failed",error=str(exc))
                threading.Thread(target=worker,daemon=True).start()
                return self.respond({"state":"running"})
            return self.respond({"error":"Not found"},404)
        except (ValueError,OSError,KeyError,TypeError,RuntimeError) as exc:return self.respond({"error":str(exc)},400)
def serve(port):
    ROOT.mkdir(exist_ok=True);http=ThreadingHTTPServer(("127.0.0.1",port),Handler);print(f"Open http://127.0.0.1:{port} in your browser. Ctrl+C to stop.",flush=True)
    try:http.serve_forever()
    except KeyboardInterrupt:pass
    finally:http.server_close()
