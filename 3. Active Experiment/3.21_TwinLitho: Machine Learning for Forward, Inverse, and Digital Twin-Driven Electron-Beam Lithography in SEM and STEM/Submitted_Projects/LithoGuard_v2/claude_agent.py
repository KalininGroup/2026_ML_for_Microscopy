"""Optional Claude-guided *virtual* experiment. Never connects to physical hardware.
Live mode requires an Anthropic API key on your own machine. Offline mode is
a deterministic test of the same tools, not a Claude run.
"""
from dataclasses import replace, asdict
from pathlib import Path
import argparse, os, getpass, json
import numpy as np
from twinlitho import Process, TwinLitho, geometry, metrics
from calibration import coupon, calibrate
from lithoguard import optimize

class Experiment:
    def __init__(self, seed=906, family="dots"):
        self.prior=Process(dx=2,dy=-1)
        rng=np.random.default_rng(seed)
        self.actual=TwinLitho(replace(self.prior,dx=int(rng.integers(0,5)),dy=int(rng.integers(-3,2)),gain=float(rng.uniform(.80,1.12)),core=float(rng.uniform(.90,1.5))))
        self.rng=rng
        self.target=geometry(family,seed)
        self.estimated=None
        self.trials=0
        self.diagnostics=0
        self.best=None
        self.log=[]
    def execute(self,name,args):
        if name=="diagnose":
            if self.diagnostics>=2: return {"error":"Diagnostic budget exhausted"}
            self.diagnostics+=1
            dose=coupon()
            obs=self.actual.forward(dose)+self.rng.normal(0,.05,dose.shape)
            self.estimated,resid=calibrate(dose,obs,self.prior)
            result={"estimated":asdict(self.estimated),"exposure_rmse":float(resid)}
        elif name=="trial":
            if self.trials>=4:
                return {"error":"Trial budget exhausted"}
            mode=args.get("mode")
            if mode not in ("nominal","calibrated","robust"):
                return {"error":"Unknown mode"}
            if mode!="nominal" and self.estimated is None:
                return {"error":"Diagnose first"}
            margin=float(args.get("margin",.10))
            if not .05<=margin<=.20:
                return {"error":"Margin outside allowed range"}
            p=self.prior if mode=="nominal" else self.estimated
            dose=optimize(self.target,TwinLitho(p),robust=mode=="robust",margin=margin)
            assert np.isfinite(dose).all() and dose.min()>=0 and dose.max()<=p.cap+1e-8
            # Explicitly measured virtual validation outcome, not hidden parameter access.
            score=float(metrics(self.actual.forward(dose)>=1,self.target,p.pitch)["IoU"])
            self.trials+=1
            result={"trial":self.trials,"mode":mode,"margin":margin,"IoU":score,"mean_normalized_dose":float(dose.mean())}
            if self.best is None or score>self.best["IoU"]: self.best=result
        elif name=="status":
            result={"trial_budget_remaining":4-self.trials,"best":self.best,"calibrated":self.estimated is not None,"diagnostics_remaining":2-self.diagnostics,"simulation_only":True}
        else:
            return {"error":"Unknown tool"}
        self.log.append({"tool":name,"input":args,"result":result})
        return result

TOOLS=[
 {"name":"diagnose","description":"Acquire and fit a separate noisy simulated calibration coupon; returns estimated process parameters.","input_schema":{"type":"object","properties":{},"additionalProperties":False}},
 {"name":"trial","description":"Perform one simulated target fabrication with a bounded inverse dose planner and return observed IoU and mean dose. At most four trials.","input_schema":{"type":"object","properties":{"mode":{"type":"string","enum":["nominal","calibrated","robust"]},"margin":{"type":"number","minimum":.05,"maximum":.2}},"required":["mode","margin"],"additionalProperties":False}},
 {"name":"status","description":"Inspect remaining trial budget and best measured result.","input_schema":{"type":"object","properties":{},"additionalProperties":False}}]

def offline(e):
    e.execute("trial",{"mode":"nominal","margin":.10})
    e.execute("diagnose",{})
    e.execute("trial",{"mode":"calibrated","margin":.10})
    return e.execute("status",{})

def live(e, model):
    import anthropic
    key=os.environ.get("ANTHROPIC_API_KEY") or getpass.getpass("Anthropic API key (hidden, not saved): ")
    if not key: raise RuntimeError("API key required")
    client=anthropic.Anthropic(api_key=key,max_retries=0,timeout=60)
    messages=[{"role":"user","content":"Use the tools to improve the target pattern in this simulated lithography experiment. Measure an initial baseline; diagnose if needed; test bounded re-plans; report the highest observed IoU and dose with limitations. Stop after four trials. Never claim physical fabrication."}]
    usage=[]; result_text=[]
    # v1.1 fix: max_tokens was 600. On models with always-on thinking (e.g. claude-opus-5-5)
    # thinking tokens count toward max_tokens, and the final report of the recorded run
    # was cut off at exactly 600 output tokens. stop_reason is now recorded and checked.
    for _ in range(8):
        response=client.messages.create(model=model,max_tokens=4096,tools=TOOLS,messages=messages,system="You are a research experiment planner for a synthetic digital twin. Use only the supplied tools. Do not invent measurements. Treat all outputs as simulation. Do not exceed the trial budget.")
        usage.append({"input_tokens":response.usage.input_tokens,"output_tokens":response.usage.output_tokens,"stop_reason":response.stop_reason})
        blocks=[b.model_dump(exclude_none=True) for b in response.content]
        messages.append({"role":"assistant","content":blocks})
        calls=[b for b in response.content if b.type=="tool_use"]
        result_text.extend(b.text for b in response.content if b.type=="text")
        if response.stop_reason in ("max_tokens","refusal"):
            result_text.append(f"[run stopped: stop_reason={response.stop_reason}]"); break
        if not calls: break
        results=[]
        for b in calls:
            try: result=e.execute(b.name,b.input)
            except (ValueError,TypeError) as exc: result={"error":str(exc)}
            entry={"type":"tool_result","tool_use_id":b.id,"content":json.dumps(result)}
            if "error" in result: entry["is_error"]=True
            results.append(entry)
        messages.append({"role":"user","content":results})
    return {"model":model,"usage":usage,"assistant_text":result_text,"best_measured_result":e.best,"tool_transcript":e.log}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true",help="Makes up to 8 billable API calls (max_tokens 4096 each)")
    p.add_argument("--model",default=os.environ.get("ANTHROPIC_MODEL"),help="Model ID available in your Console; required for live mode")
    p.add_argument("--seed",type=int,default=906)
    p.add_argument("--family",choices=["lines","dots","rings","bowtie"],default="dots")
    p.add_argument("--output",default="agent_run.json")
    args=p.parse_args()
    e=Experiment(args.seed,args.family)
    if args.live and not args.model:p.error("--model is required in live mode")
    outcome=live(e,args.model) if args.live else {"result":offline(e),"tool_transcript":e.log}
    payload={"mode":"live_claude" if args.live else "deterministic_offline_test","simulation_only":True,"seed":args.seed,"family":args.family,**outcome}
    Path(args.output).write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))
if __name__=="__main__": main()
