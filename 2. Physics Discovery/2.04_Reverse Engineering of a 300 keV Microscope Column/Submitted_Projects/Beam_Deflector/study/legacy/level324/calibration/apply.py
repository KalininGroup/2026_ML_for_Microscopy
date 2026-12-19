"""Apply frozen numeric arrays at inference, using only one saved reconstruction."""
import math,json,copy,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
def load(p):return json.loads(p.read_text())
def variants(doc,factors):
    z0=factors["z0"];d=factors["scale"]
    source={"c1_lens","c2_lens","c3_lens","c2_aperture"}
    outputs={}
    for key in ("shift","component","scale","width","combined"):
        pred=copy.deepcopy(doc)
        for e,row in pred["estimates"].items():
            for k,pair in row.items():
                value,width=pair
                if e in source:
                    if key=="shift" and k=="z_mm":pair[0]+=factors["shift_mm"]
                    if key=="component":pair[0]+=factors["per_parameter"][e+"."+k]
                    if key in ("scale","combined"):
                        if k=="z_mm":pair[0]=z0+(value-z0)*(1.+d)
                        if k=="half_width_mm":pair[0]=value*(1.+d)
                        if k=="gain":pair[0]=value/(1.+d)
                if key in ("width","combined"):
                    w=width*factors["width_factors"][e]
                    if e in source:
                        derivative={"z_mm":value-z0,"half_width_mm":value,"gain":-value,"hysteresis":0.}[k]
                        w=math.hypot(w,derivative*factors["scale_sd"])
                    pair[1]=w
        outputs[key]=pred
    return outputs

def finalize(doc,nom):
    for e,row in doc["estimates"].items():
        for k,(x,s) in row.items():
            p={"z_mm":2.,"gain":.05,"half_width_mm":.15*nom[e].get("half_width_mm",1.),"hysteresis":.002,
               "gain_mT_per_unit":.1*nom[e].get("gain_mT_per_unit",.1),"rotation_deg":5.}[k]
            doc["identifiability"][e+"."+k]="well" if s/p<.1 else "coarse" if s/p<.5 else "not"

