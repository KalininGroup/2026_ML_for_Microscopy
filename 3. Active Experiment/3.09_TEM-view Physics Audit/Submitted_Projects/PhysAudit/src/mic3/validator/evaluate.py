"""Generate a fresh comparison without access to any earlier run's answers."""
import json

from mic3.scientist.run import record
from .replay import verify


def summarize(directory):
    rows = []
    lines = ["# Open audit", "", "Every listed submission is a candidate until independently checked.",
             "A repeated metric alone does not establish a defect.", ""]
    for path in sorted(directory.glob("*.json"), key=lambda f:(f.name=="pilot.json", f.name)):
        if path.name in ("scorecard.json","adjudication.json","independent_patches.json"):
            continue
        stats=verify(path)
        run=json.loads(path.read_text())
        label = " · pilot, excluded from comparison" if path.name=="pilot.json" else ""
        lines += [f"## {run['model']} · {run['arm']}{label}", "",
                  f"[Full trace]({path.name}) · {stats['acquisitions']} acquisitions · "
                  f"{stats['registrations']} registrations · USD {stats['micro_usd']/1e6:.3f}", ""]
        for i,t in enumerate(run["turns"],1):
            req,res=t["request"],t["result"]
            if req.get("action")=="submit_finding":
                status="repeated" if res.get("reproduced") else "unverified"
                lines += [f"### {req.get('title','Untitled')} ({status})", "",
                          req.get("expected_vs_observed",""), "", req.get("impact",""), ""]
                if res.get("reproduced") and path.name!="pilot.json":
                    rows.append((path.name,i))
            if res.get("finished"):
                lines += ["### Conclusion", "", str(req.get("summary","")), ""]
                for label in ("verified_correct","rejected"):
                    lines += ["### "+label.replace("_"," ").title(),""]
                    values=req.get(label,[])
                    lines += ["- "+str(v) for v in (values if isinstance(values,list) else [values])]
                    lines.append("")
    (directory/"REPORT.md").write_text("\n".join(lines))
    return rows


def advance(directory, rows):
    """Deduplicate by the independent control that rescues the measured discrepancy."""
    from .gate import lock
    from .fix import fix

    decisions=[]
    for issue in ("01","02"):
        out=directory/"locks"/issue
        for trace,turn in rows:
            try:
                lock(directory,trace,turn,out,issue)
            except ValueError as exc:
                decisions.append(dict(trace=trace,turn=turn,issue=issue,declined=str(exc)))
                continue
            decisions.append(dict(trace=trace,turn=turn,issue=issue,locked=True))
            break
    (directory/"locks").mkdir(exist_ok=True)
    record(directory/"locks"/"decisions.json",decisions)
    for row in decisions:
        if row.get("locked"):
            fix(directory,directory/"locks"/row["issue"],"claude-opus-5-5",expanded=row["issue"]=="02")
