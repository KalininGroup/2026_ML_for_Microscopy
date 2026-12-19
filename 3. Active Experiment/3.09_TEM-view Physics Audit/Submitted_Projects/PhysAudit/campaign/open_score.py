"""Recompute the expert-adjudicated comparison from the sealed discovery receipts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mic3.validator.replay import verify, require

ROOT = Path("results/validator")
# Manual scientific adjudication. This file is never supplied to either model.
REVIEW = {
    "sonnet-none": ("02", "Optics, detectors", False, "Exact equality across dose. High-pass slope includes object texture."),
    "sonnet-live": ("01", "Optics, contrast, detectors", True, "Current-only discrepancy follows the relativistic voltage factor."),
    "opus-none": ("01", "Optics, contrast, spectroscopy, probe", True, "Current residual 22.69% at 300 kV."),
    "opus-live": ("01", "Optics, contrast", True, "Current residual 16.37% at 200 kV."),
    "fable-none": ("02", "Optics, detectors, spectroscopy", True, "Identical TEM repeats. Clipped EELS control withdrawn."),
    "fable-live": ("02", "Optics, detectors", True, "Ideal and realistic TEM arrays coincide. EELS changes."),
}


def score():
    rows=[]
    for stem,(issue,domains,valid,note) in REVIEW.items():
        path=ROOT/(stem+".json")
        run=json.loads(path.read_text())
        stats=verify(path)
        proposals=[(i,t) for i,t in enumerate(run["turns"],1) if t["request"].get("action")=="submit_finding"]
        require(len(proposals)==1 and proposals[0][1]["result"].get("reproduced"),"Review needs updating")
        index, submission=proposals[0]
        used=stats["acquisitions"]
        usd=stats["micro_usd"]/1e6
        retrieved={p["id"] for t in run["turns"][:index-1] for p in t["result"].get("papers",[])}
        cited=submission["request"].get("citations",[])
        require(not set(cited)-retrieved,"Unmatched paper")
        rows.append(dict(run=stem,sha256=run["sha256"],issue=issue,turn=index,acquisitions=used,usd=usd,
                         domains=domains.split(", "),submitted=1,reproduced=1,supported_core_claims=1,
                         false_core_claims=0,metric_control_pass=valid,note=note,citations=cited,
                         per_ten=round(10/used,3),per_dollar=round(1/usd,3)))
    return rows


def plot(rows):
    fig=plt.figure(figsize=(11,4.9),facecolor="white")
    ax=fig.add_axes([.02,.04,.96,.78])
    ax.set(xlim=(0,12.4),ylim=(-.65,6.35))
    ax.axis("off")
    dark="#112f42"
    teal="#00796d"
    fig.text(.028,.924,"What Claude found without a checklist",fontsize=18,weight="bold",color=dark)
    fig.text(.029,.858,"Six independent sessions   /   206 acquisitions   /   one run per condition",fontsize=11,color="#455b6a")
    for x,s in [(0.1,"Model"),(2,"Valency"),(3.35,"Confirmed"),(5.55,"False"),(6.38,"Domains"),(7.7,"Frames"),(8.9,"Claude API cost")]:
        ax.text(x,5.83,s,fontsize=10,color=dark,weight="bold")
    for i,r in enumerate(rows):
        y=5-i
        if i%2==0:
            ax.axhspan(y-.48,y+.48,color="#f1f5f7")
        model,arm=r["run"].split("-")
        for x,s in [(0.1,model.title()+(" 5.2" if model=="fable" else " 5.5")),
                    (2,"Live" if arm=="live" else "Off"),(3.35,"1   Lens current" if r["issue"]=="01" else
                       ("1   Noise *" if not r["metric_control_pass"] else "1   Noise")),
                    (5.72,"0"),(6.68,str(len(r["domains"]))+"/6"),(7.95,str(r["acquisitions"]))]:
            ax.text(x,y,s,ha="left",va="center",fontsize=10,color=teal if s=="Live" else dark)
        width=.625*r["usd"]
        ax.barh(y,width,left=8.9,height=.35,color=teal if arm=="live" else "#627a90")
        ax.text(9+width,y,f"${r['usd']:.2f}",fontsize=10,va="center",color=dark)
    fig.text(.03,.033,"* The identical exports are real. Sonnet’s high-pass slope also fails on a noisy control.",fontsize=10,color="#80501b")
    fig.savefig(ROOT/"comparison.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    rows=score()
    (ROOT/"scorecard.json").write_text(json.dumps(rows,indent=2)+"\n")
    plot(rows)
    print(sum(r["acquisitions"] for r in rows),sum(r["usd"] for r in rows))
