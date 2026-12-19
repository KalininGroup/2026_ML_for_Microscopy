"""L3 supervisor. Own the sole device handle and output in the main process."""
from multiprocessing import get_context
from urllib.parse import urlsplit
import sys
import time
import traceback
import numpy as np
from .session import Session, Stop, record, currents, cost, require, validate
from .protocol import design, Z, LW, G

RESERVE=125.0


def numerical(conn,mode,nom,inputs):
    # Worker receives summary rows in memory. No HTTP handle or file paths.
    try:
        if mode=="core":
            from .inverse import solve
            full,rows,edge,pin=inputs
            est,info=solve(nom,full,rows,edge,pin,conn.send)
            conn.send(("done",mode,est,info))
        elif mode=="joint":
            from .joint import postfit
            estimates,cur=inputs
            out,d=postfit({"estimates":estimates},cur,nom)
            conn.send(("done",mode,out["estimates"],d))
        else:
            raise ValueError("unknown stage")
    except Exception:
        conn.send(("error",mode,None,traceback.format_exc(limit=8)))
    finally:
        conn.close()


def timed(s,mode,inputs):
    s.guard(RESERVE+15.)
    ctx=get_context("spawn")
    receiver,sender=ctx.Pipe(duplex=False)
    job=ctx.Process(target=numerical,args=(sender,mode,s.nom,inputs))
    job.start()
    sender.close()
    try:
        while True:
            s.guard(RESERVE)
            if not receiver.poll(min(2.,s.remaining()-RESERVE)):
                if not job.is_alive() and not receiver.poll(0):
                    raise RuntimeError("numerical worker exited without a result")
                continue
            kind,stage,est,details=receiver.recv()
            if kind=="error":
                raise RuntimeError(details)
            s.guard(RESERVE)
            if kind=="partial":
                require(mode=="core" and stage in ("lower","ratio"),"bad partial")
                s.commit(est,stage)
                s.progress("fit-summary",**details)
                continue
            require(kind=="done" and stage==mode,"bad fit message")
            validate(est,s.nom)
            job.join(12.)
            require(job.exitcode==0,"fit process did not exit cleanly")
            s.progress("fit-summary",fit=mode,**details)
            return est,details
    finally:
        receiver.close()
        if job.is_alive():
            job.terminate()
            job.join(4.)
            if job.is_alive():
                job.kill()
                job.join(4.)
        job.close()


def estimate(s):
    start=time.monotonic()
    scans=record(s)
    engine,info=timed(s,"core",(*scans,None))
    s.commit(engine,"v3k")
    elapsed=time.monotonic()-start
    if s.remaining()<900. or s.limit-s.fae<17.:
        s.progress("joint-skipped",why="reserve")
        return
    cur=currents(s)
    out,meta=timed(s,"joint",(engine,cur))
    s.commit(out,"calibrated" if meta["guard_fired"] else "j5g")
    # Never override a failed current-consistency guard to acquire a second pass.
    if meta["guard_fired"]:
        s.progress("pass2-skipped",why="current model guard")
        return
    e,se=engine["c3_lens"][Z]
    z=out["c3_lens"][Z][0]
    flagged=abs(e-s.nom["c3_lens"][Z])>4.9 or abs(z-e)>5.*se
    need=max(1800.,elapsed+600.)
    cost2=sum(cost(1.,q["bin"]) for q in design())
    if not flagged or s.remaining()<need or s.limit-s.fae<cost2:
        s.progress("pass2-skipped",flagged=bool(flagged),need=round(need,2))
        return
    pin={k:(out["c3_lens"][k][0],10.*out["c3_lens"][k][1]) for k in (Z,LW,G)}
    extra=record(s,early=False)
    second,_=timed(s,"core",(*extra,pin))
    revised,quality=timed(s,"joint",(second,cur))
    if not quality["guard_fired"] and quality["misfit"]<=max(1.e-5,meta["misfit"]):
        s.commit(revised,"pass2-j5g")
    else:
        s.progress("pass2-rejected",why="current model guard")


def run(args,client):
    if not __debug__:
        raise RuntimeError("run the standard interpreter without -O")
    u=urlsplit(args.url)
    s=Session(client(u.hostname,u.port,timeout=60.),args)
    code=0
    try:
        estimate(s)
    except Stop as exc:
        s.progress("planned-stop",why=str(exc))
    except Exception:
        traceback.print_exc(file=sys.stderr)
        s.progress("stage-error")
        code=3
    # Never repeat an exposure, including an interrupted transfer.
    try:
        if not s.reconcile():
            s.progress("accounting-unverified")
            code=4
    except Exception:
        traceback.print_exc(file=sys.stderr)
        s.progress("accounting-error")
        code=4
    if s.stage=="prior":
        code=code or 5
    if s.remaining()<=0:
        code=6
    s.checkpoint()
    s.progress("closed",status=code,uncertain=s.uncertain)
    return code
