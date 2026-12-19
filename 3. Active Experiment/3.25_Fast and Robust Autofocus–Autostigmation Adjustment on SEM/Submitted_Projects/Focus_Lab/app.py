"""Travel Limits. Run streamlit run app.py from the repository root."""
import csv
import gzip
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from auditor.diagnose import diagnose, grids, placements, translated_ceiling
from limit_guard.replay_check import replay

st.set_page_config(page_title="Travel Limits • SEM control", layout="wide")
EQ = ROOT / "equal_tuning/results"
BR = ROOT / "bridge/results"
OLD = ROOT / "diagnostics/Window 325/results"
CUBE = np.array(list(np.ndindex(4,4,4)))
NAMES = ["classical", "hybrid", "zero", "four_scale"]
PRETTY = ["Tuned classical", "Learned hybrid", "Zero correction", "Four-scale search"]
POLICIES = {"actor":"Pretrained RL", "guard":"RL + guard", "gradient":"Unit gradient"}
ENV = {"open":"Synthetic margin 2", "strict":"Recorded limits", "clamp":"Clamp"}
STOP = {"success":"Exact stop", "wrong_stop":"Wrong stop", "left_area":"Area exit", "truncated":"Budget exhausted"}


@st.cache_data(show_spinner=False)
def read_json(path):
    return json.loads(Path(path).read_bytes())


@st.cache_data(show_spinner=False)
def metadata():
    with (ROOT/"control-study/volumes.csv").open(encoding="utf-8-sig", newline="") as f:
        return {r["volume_id"]:r["acquired_date"] for r in csv.DictReader(f)}


@st.cache_data(show_spinner=False)
def window_values():
    with (OLD/"overall.csv").open(newline="") as f:
        return {(r["side"],r["arm"]):float(r["rate"]) for r in csv.DictReader(f) if r["kind"]=="wall"}


@st.cache_data(show_spinner=False)
def replay_data(volume):
    with np.load(ROOT/"equal_tuning/scores.npz") as scores, np.load(ROOT/"limit_guard/commands.npz") as moves:
        return scores[volume][3], moves[volume]


@st.cache_data(show_spinner=False)
def matched(volume):
    with np.load(EQ/"receipts"/(volume+".npz")) as f:
        return f["records"][:4], f["paths"][:4], f["choices"][:4]


@st.cache_data(show_spinner=False)
def rl_records(volume):
    with gzip.open(BR/(volume+".json.gz")) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def source_files(folder):
    files = {tuple(map(int,re.findall(r'[+-]?\d+',f.name))):f
             for f in Path(folder).glob("img_Z*_X*_Y*.png")}
    if not files:
        return {}
    axes = [sorted({p[i] for p in files}) for i in range(3)]
    if not all(0 in a for a in axes):
        return {}
    return {tuple(axis.index(v)-axis.index(0) for axis,v in zip(axes,coord)):f
            for coord,f in files.items()}


@st.cache_data(show_spinner=False, max_entries=90)
def frame(volume, q, location):
    if volume=="vol_01":
        with zipfile.ZipFile(ROOT/"lab_data/vol_01.zip") as z:
            return z.read("_".join(map(str,q))+".png")
    if location:
        file = source_files(str(Path(location)/volume)).get(q)
        if file:
            import hashlib
            payload = file.read_bytes()
            with np.load(ROOT/"control-study/features"/(volume+".npz")) as data:
                key = {tuple(x):k.decode() for x,k in zip(data["xyz"],data["keys"])}[q]
            if hashlib.sha256(np.asarray(Image.open(io.BytesIO(payload)).convert("L")).tobytes()).hexdigest()==key:
                return payload
    return None


def image_at(volume, q, caption):
    data = frame(volume, tuple(map(int,q)), os.environ.get("SEM_DATA",""))
    if data:
        st.image(data, width="stretch", caption=caption, output_format="PNG")
    else:
        st.info("Coordinates only. Volume 01 includes the original images. To view other volumes set SEM_DATA to the verified V1.0 folder.")
        st.caption(caption)


def coord(q):
    return "  ·  ".join(f"{axis} {int(v):+d}" for axis,v in zip("ZXY",q))


def distance(path):
    return int(np.abs(np.diff(np.asarray(path,dtype=int),axis=0)).sum())


def timeline(path, limit, key, wall_x=None):
    df = pd.DataFrame(path[:limit], columns=["Focus","Stig. X","Stig. Y"])
    df.insert(0,"Request",range(1,len(df)+1))
    long = df.melt("Request",var_name="Axis",value_name="Offset")
    chart = alt.Chart(long).mark_line(point=True,strokeWidth=2.4).encode(
        x=alt.X("Request:Q",scale=alt.Scale(domain=[1,max(2,len(path))]),axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Offset:Q",title="Grid offset",axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Axis:N",scale=alt.Scale(range=["#00736b","#c0631b","#4e65af"]),legend=alt.Legend(orient="top")),
        tooltip=["Request","Axis","Offset"]).properties(height=185)
    if wall_x is not None:
        rule = alt.Chart(pd.DataFrame({"X limit":[wall_x]})).mark_rule(
            strokeDash=[5,4],color="#bd4912",strokeWidth=1.6
        ).encode(y=alt.Y("X limit:Q",title="Grid offset"),tooltip=["X limit"])
        chart = chart + rule
    st.altair_chart(chart,width="stretch",key=key)


def change(key,value):
    st.session_state[key] = value


def scrub(key, n, default=1):
    if n==1:
        st.caption("One acquisition before stopping.")
        return 1
    st.session_state[key] = min(n,max(1,st.session_state.get(key,default)))
    val = st.session_state[key]
    back,slide,fwd,end=st.columns([1.2,6,1.2,1.4],vertical_alignment="center")
    back.button("←", key=key+"b",disabled=val==1,on_click=change,args=(key,val-1),width="stretch",help="Previous request")
    slide.slider("Request number",1,n,key=key,label_visibility="collapsed")
    fwd.button("→",key=key+"f",disabled=val==n,on_click=change,args=(key,val+1),width="stretch",help="Next request")
    end.button("End",key=key+"end",on_click=change,args=(key,n),width="stretch")
    return val


def select_volume(prefix):
    st.caption("Only volume 01 has bundled SEM images. Other volumes show recorded coordinates unless SEM_DATA points to the complete V1.0 dataset. Replays use saved scores and corrections. New volumes need feature extraction and inference.")
    meta=metadata()
    a,b=st.columns(2)
    date=a.selectbox("Acquisition date",["All dates",*sorted(set(meta.values()))],key=prefix+"date")
    v=b.selectbox("Recorded volume",[v for v,d in meta.items() if date in ("All dates",d)],key=prefix+"vol")
    return date,v


def wall():
    st.subheader("What happens when the same move meets a closer wall?")
    st.caption("The boundary is the edge of a sampled focus–stigmation volume. Its location can reveal the target. It does not measure a hardware travel limit.")
    st.caption("Volume 01   /   Recorded SEM frames   /   Learned two-probe hybrid   /   25 charged requests")
    with st.container(border=True):
        a,b,c=st.columns([2,2,1.5],vertical_alignment="center")
        limit=a.slider("Upper X limit relative to the expert",0,3,1,key="wall_limit")
        start=b.selectbox("Start (Z, X, Y)",[(-1,0,2),(0,-1,1),(2,-2,-1),(-2,-2,-2),(0,0,0)],key="start")
        guarded=c.toggle("Apply limit guard",key="use_guard")
        c.caption("Skip invalid probes and neighbors. Clip landings.")
    scores,jumps = replay_data("vol_01")
    runs=[replay(scores,jumps,start,(-3,)*3,(3,x,3),guard,True,(1,)) for x,guard in [(3,False),(limit,guarded)]]
    paths=[(np.asarray(r.path)+start).tolist() for r in runs]
    n=scrub("wall_request",max(map(len,paths)),7)
    a,b,c=st.columns([1,1,1.08],gap="medium")
    for idx,(col,label) in enumerate([(a,"Full grid"),(b,"Adjusted grid")]):
        r=runs[idx]
        p=paths[idx]
        i=min(n,len(p))-1
        exited=r.reason=="exit" and i==len(p)-1
        outcome="Area exit" if r.reason=="exit" else "Exact stop" if not any(p[-1]) else "Wrong stop"
        with col:
            st.markdown(f"**{label}** · X ≤ +{3 if idx==0 else limit}")
            if exited:
                image_at("vol_01",p[i-1],f"Last valid frame · request {i}")
            else:
                image_at("vol_01",p[i],f"Request {i+1} · {r.operations[i]} · {coord(p[i])}")
            st.caption(f"Through this request · {distance(p[:i+1])} steps")
            st.markdown(f"**{outcome}** · {len(p)} requests · {r.travel} steps total")
    with c:
        st.markdown("**Adjusted path**")
        k=min(n,len(paths[1]))
        pt=paths[1][k-1]
        st.caption(f"Request {k} of {len(paths[1])}  /  {coord(pt)}")
        timeline(paths[1],k,"wall_line",limit)
        if runs[1].reason=="exit" and n>=len(paths[1]):
            st.error(f"Request {k} crossed the wall. No frame was acquired.")
        elif guarded:
            st.info("The controller knows the limits. Compare the next legal move with the unguarded path.")
        else:
            st.caption("Only the operating window moves. The expert target remains at (0, 0, 0).")
        st.caption("Dashed line · upper X limit. Read it against the orange X series only.")
        if guarded:
            baseline=replay(scores,jumps,start,(-3,)*3,(3,limit,3),True,False,(3,1))
            st.markdown(f"**Same limits, tuned search** · {baseline.requests} requests · {baseline.travel} steps")
            st.caption(f"Guarded hybrid minus search · {runs[1].travel-baseline.travel:+d} grid steps. This compares different controllers.")
    w=window_values()
    with st.container(border=True):
        st.markdown("**Archived one-wall experiment** · 40,110 paired placements · seven dates")
        for col,(label,key) in zip(st.columns(4),[("Full grid",("0","learn")),("Hidden wall",("1","learn")),
                                      ("Guarded hybrid",("1","safeH")),("Tuned bounded search",("1","safeTuned"))]):
            col.metric(label,f"{w[key]:.2f}%")
        st.caption("These fixed rates average the original six wall placements. The controls above change one example selected after scoring. Grid travel measures requested motion, including a failed attempt. It cannot establish physical time or wear.")
        st.write("The guard recovered 11,125 of 11,367 previously successful paths. The guarded hybrid used 33.53 grid steps and 18.26 requests on average. Tuned bounded search used 51.66 steps and 18.19 requests.")
    with st.expander("Inspect requested positions"):
        st.dataframe(pd.DataFrame([dict(condition=kind,request=i+1,operation=run.operations[i],Z=q[0],X=q[1],Y=q[2],
                                  acquired=not (run.reason=='exit' and i==len(path)-1))
                                  for kind,run,path in zip(["Full","Adjusted"],runs,paths) for i,q in enumerate(path)]),
                                  hide_index=True,width="stretch")


def equal():
    d=read_json(EQ/"decision.json")
    st.subheader("Did learned correction earn its cost?")
    a,b,c=st.columns(3)
    a.metric("Hybrid minus classical",f'{d["primary"]["mean"]:+.2f} pp')
    low,high=d["primary"]["interval95"]
    b.metric("Descriptive 95% interval",f"{low:+.2f} to {high:+.2f} pp")
    c.metric("Dates improved",f'{d["positive_dates"]} of 7')
    st.warning("The hybrid missed all three tests. We required +5 points, six positive dates and a positive gain after omitting any date.")
    st.caption("Known 4 × 4 × 4 windows · 163,840 placements per arm · equal date weights · 25 requests. The existing volumes were previously studied. Dates can share specimens.")
    date,v=select_volume("eq")
    rec,paths,menu=matched(v)
    stats=[]
    for i,name in enumerate(NAMES):
        s=d['arms'][name] if date=="All dates" else d['by_date'][date][name]
        metric=s['mean'] if date=="All dates" else s["exact_pct"]
        config=int(menu[i])
        stats.append({"Policy":PRETTY[i],"Selected dates":f"{metric:.2f}%",
                      "This volume":f"{rec[i,:,:,0].mean()*100:.2f}%",
                      "Mean requests":f"{rec[i,:,:,1].mean():.2f}","Grid travel":f"{rec[i,:,:,2].mean():.2f}",
                      "Score":("Raw","Half","Blur","Multiscale")[config//3],
                      "Steps":("1","2 → 1","3 → 1")[config%3]})
    st.dataframe(pd.DataFrame(stats),width="stretch",hide_index=True)
    st.caption("Costs and choices refer to this volume. Classical selected the four-scale score and steps 2 then 1 on every fold, matching the restricted four-scale arm. Zero correction pays for eligible pairs and landings. Its mean cost across dates was 16.14 requests versus 13.82 for the hybrid.")
    with st.expander("Seven paired differences and omission test"):
        st.dataframe(pd.DataFrame([{"Date":day,"Hybrid %":round(t["hybrid"]["exact_pct"],3),
                         "Search %":round(t["classical"]["exact_pct"],3),"Difference (pp)":round(t["delta_pp"],3),
                         "Without this date (pp)":round(d["leave_one_date_out_pp"][day],3)} for day,t in d["by_date"].items()]),
                         hide_index=True,width="stretch")
        st.caption("Intervals summarize seven paired date effects using Student t, six degrees of freedom. Overlapping training and uncertain specimen identity limit inference.")
    with st.expander("Follow-up · One extra joint probe after classical search"):
        follow=read_json(ROOT/"diagonal/results/decision.json")["25"]
        rows=[]
        for key,label in (("classical","Unchanged search"),("ranked","Ranked diagonal"),
                          ("random_diagonal","Random diagonal"),("random_unseen","Random unseen setting")):
            row=follow["arms"][key]
            rows.append({"Policy":label,"Exact stops":f"{row['exact_pct']:.2f}%",
                         "Mean requests":round(row["requests"],2),"Grid steps":round(row["travel"],2)})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
        st.caption("All seven dates, independent of filters. The ranked probe added 4.78 points at 2.19 extra requests. The five-point gate failed and the fifth arm stayed closed. Each random branch has the same cap. Acquisition costs include returns.")
    st.markdown("**Compare a matched start**")
    x,y=st.columns(2)
    k=x.slider("Target position index",0,63,21,key="eqtarget")
    start=y.slider("Start position index",0,63,42,key="eqstart")
    st.caption(f"Local target {coord(CUBE[k])}   /   Local start {coord(CUBE[start])}. Both indices enumerate 4³ positions with Y changing fastest.")
    n=scrub("eqreq",int(rec[:,k,start,1].max()))
    for i,col in enumerate(st.columns(4)):
        h,count,travel,g,_=map(int,rec[i,k,start])
        j=min(n,count)-1
        q=CUBE[paths[i,k,start,j]]-CUBE[k]
        with col:
            st.markdown(f"**{PRETTY[i]}**")
            image_at(v,q,f"#{j+1} · {coord(q)}")
            st.caption(f"{'Exact' if h else 'Wrong'} · {count} requests · {travel} steps"+(" · budget guard" if g else ""))
    st.download_button("Download per-date results",data=(EQ/"decision.json").read_bytes(),
                       file_name="equal_tuning.json",mime="application/json")

def native():
    st.subheader("When does the RL guard hurt accuracy?")
    st.warning("Diagnostic failure case. At margin two, the original actor reached 555/640 exact stops. Clipping and stopping on a fully blocked step reached 372/640. This rule is unsuitable for deployment.")
    st.caption("Upstream 50-acquisition simulator · 16 seeded starts per volume · 40 volumes. The pretrained RL actor saw all 40. These results belong to a different experiment from the 25-request comparison.")
    data=read_json(BR/"comparison.json")
    mode=st.radio("Boundary rule",list(ENV),format_func=ENV.get,horizontal=True,key="rlenv")
    text={"open":"Synthetic frames beyond the recorded grid are available up to two steps. The guarded actor stays inside the recorded range.",
          "strict":"The first unsupported request ends a run. A guard may turn an area exit into a wrong stop.",
          "clamp":"The simulator clamps movement at the edge and charges the request. The guard stops when it cannot move."}
    st.caption(text[mode])
    date,v=select_volume("rl")
    subset=data[mode] if date=="All dates" else data["by_date"][date][mode]
    records=[r for r in rl_records(v) if r["condition"]==mode]
    results=[]
    for arm,label in POLICIES.items():
        stats=subset[arm]
        rows=[r for r in records if r["arm"]==arm]
        results.append({"Controller":label,"Exact stops":f"{stats['hit']} / {stats['n']}",
                        "Rate":f"{stats['exact_pct']:.2f}%", "This volume":f"{sum(r['success'] for r in rows)} / 16",
                        "Exits":stats["exit"],"Wrong":stats["wrong"],"Timeout":stats["timeout"],
                        "Mean requests":round(stats["requests"],2),"Grid steps":round(stats["travel"],2)})
    st.dataframe(pd.DataFrame(results),hide_index=True,width="stretch")
    st.caption("All columns except ‘This volume’ use the selected dates. The gradient policy is a unit-step baseline. It differs from the training-selected classical search. Grid steps include failed exit requests.")
    change_data=data[mode]["guard_minus_actor"]
    st.info(f"Across all dates the guard gained {change_data['wins']} exact stops and lost {change_data['losses']} against the original actor ({change_data['delta_pp']:+.2f} pp). Preventing exits does not guarantee a correct stop.")
    a,b=st.columns([2,1])
    starts=[tuple(r['start_offset']) for r in records if r["arm"]=='actor']
    start=a.selectbox("Matched start",starts,format_func=coord,key="rlstart")
    guard=b.toggle("Apply RL guard",value=True,key="rlguard")
    choice="guard" if guard else "actor"
    row=next(r for r in records if tuple(r['start_offset'])==start and r['arm']==choice)
    positions=[start]
    for _,_,delta,_ in row["path"]:
        positions.append(tuple(x+y for x,y in zip(positions[-1],delta)))
    n=scrub("rlreq",len(positions))
    left,right=st.columns([1,1.3])
    with left:
        st.markdown(f"**{POLICIES[choice]}** · {STOP[row['outcome']]} after {len(positions)} requests")
        if row["outcome"]=="left_area" and n==len(positions):
            st.warning("The highlighted request ended outside the allowed area. There is no frame.")
        elif max(map(abs,positions[n-1]))>len(replay_data(v)[0])//2:
            st.warning("This step used a synthetic exterior frame. Only its position is saved in this replay.")
        else:
            image_at(v,positions[n-1],f"Request {n} · {coord(positions[n-1])}")
    with right:
        timeline(positions,n,"rl_timeline")
        st.markdown(f"Through request {n} · **{distance(positions[:n])} grid steps**")
        st.caption(f"Interventions in the complete run: {row['blocks']}. "+("A fully blocked proposal triggered STOP." if row['blocked_stop'] is not None else ""))
        st.caption("The guard received the recorded bounds. It clips overlong moves. If the clipped step is zero, it declares a stop. The original actor receives no such instruction.")
    st.download_button("Download recorded action trace",json.dumps(row,indent=2),file_name="actor_trace.json")


@st.cache_data(show_spinner=False)
def calculate(design,width,budget,threshold):
    return diagnose(placements(design,width),budget,threshold)


def audit_page():
    st.subheader("How much does the geometry reveal?")
    st.caption("Static bounds only for preset grids. Custom grids also reveal step sizes. Each legal destination must be reachable in one request. This calculation excludes pixels, sequential boundary feedback and previous episodes.")
    left,right=st.columns([1,1.5],gap="large")
    with left:
        labels={"balanced":"Balanced target and start","wall":"One shortened wall","translated":"Translated window",
                "custom":"Weighted boxes from JSON"}
        design=st.selectbox("Design",list(labels),format_func=labels.get,key="audit_design")
        if design=="balanced":
            width=st.slider("Window width",2,6,4)
        elif design!="custom":
            width=st.select_slider("Recorded cube width",options=[7,9,11],value=9)
        else:
            payload=st.text_area("Boxes in instrument units",
                '[{"lower":[-2,-2,-2],"upper":[2,2,2],"step":[1,1,1],"target":[0,0,0]}]',height=120)
        budget=st.slider("Charged requests",1,50,25)
        cutoff=st.number_input("Maximum acceptable blind stop (%)",0.0,100.0,2.0,0.5)
        if design=="custom":
            try:
                from itertools import islice
                if len(payload)>90000:raise ValueError("Use the Python API for large files")
                cases=list(islice(grids(json.loads(payload)),50001))
                if len(cases)>50000:raise ValueError("Use the Python API above 50,000 cases")
                answer=diagnose(cases,budget,cutoff/100)
            except (TypeError,KeyError,ValueError,ArithmeticError,IndexError) as err:
                st.error(f"Check your grid definition. {err}")
                return
        else:
            answer=calculate(design,width,budget,cutoff/100)
    with right:
        with st.container(border=True):
            status=answer["verdict"]
            st.badge(f"{status} · final-stop test only",color="green" if status=="PASS" else "orange")
            a,b=st.columns(2)
            a.metric("Blind exact stop",f"{answer['blind_stop']:.3%}")
            b.metric("Blind visit",f"{answer['blind_visit']:.2%}")
            for label,key in [("Final stop","blind_stop"),("Any visit","blind_visit"),
                              ("Target fixed by visible inputs","unique_target_mass"),("Centered target","centered_mass")]:
                st.progress(min(1.,answer[key]),text=f"{label} · {answer[key]:.2%}")
            st.caption(f"{answer['cases']:,} cases across {answer['observations']:,} distinct visible boxes. The first frame costs one request.")
    st.markdown("**A visit is not a decision.** A blind path can pass through the expert setting without knowing which image was best. These bounds assume free choice of any legal destination per request.")
    if design=="translated":
        m=width//2-1
        st.write(f"For this translated design, (2m + 1)³ / [8(2m)³] = {translated_ceiling(m)} at m = {m} with a freely chosen final guess.")
    if design=="wall":
        st.caption("The one-wall construction leaves two possible settings. Scoring those two frames uses pixels and privileged knowledge of the design.")
    st.caption("A pass rules out only a static blind final-stop rate above the chosen threshold. Other side channels and sequential feedback need their own tests.")
    st.download_button("Save audit JSON",json.dumps(answer,indent=2),file_name="geometry_audit.json")


st.title("Travel Limits")
st.caption("INTERACTIVE SEM CONTROL LABORATORY    /    CHALLENGE 3.25    /    OFFLINE SIMULATION")
pages={"wall":"Boundary replay","equal":"Equal tuning · 25","native":"RL benchmark · 50","audit":"Geometry auditor"}
page=st.segmented_control("Experiment",list(pages),format_func=pages.get,default="wall",
                          required=True,key="view",label_visibility="collapsed",width="stretch")
{"wall":wall,"equal":equal,"native":native,"audit":audit_page}[page]()
st.divider()
st.caption("SEM-FASTGym V1.0 · Zhang et al. · CC BY 4.0 · doi:10.5281/zenodo.25042491. Original volume 01 PNGs included. Additional frames load locally from SEM_DATA. Results describe recorded-image simulations. No hardware connection or independent specimen validation.")
