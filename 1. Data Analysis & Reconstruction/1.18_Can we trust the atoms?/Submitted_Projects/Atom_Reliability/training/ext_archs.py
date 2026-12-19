"""Restormer (MIT), KBNet (MIT) y MambaIR-UNet (Apache-2.0) desde sus repositorios, fijados por commit; se bajan al ejecutar. Tamano reducido, parecido a NAFNet, para comparar arquitecturas."""
import importlib.util, os, subprocess, sys, types, urllib.request
import torch, torch.nn as nn
from archs import ARCHS as _A
D = "/tmp/ext_archs"; GH = "https://raw.githubusercontent.com/"
SRC = dict(restormer=("swz30/Restormer/68dc6ac472db26f16361150cb7a96a1bc87da93f/basicsr/models/archs/restormer_arch.py",), kbnet=("zhangyi-3/KBNet/9f16c43039360e0551d3bfadb0b0d855ff02b46a/basicsr/models/archs/kbnet_s_arch.py", "zhangyi-3/KBNet/9f16c43039360e0551d3bfadb0b0d855ff02b46a/basicsr/models/archs/kb_utils.py"),
           mambair=("csguoh/MambaIR/33d7b3460c4665229334cc8de38c7f4c766ed3be/realDenoising/basicsr/models/archs/mambairunet_arch.py",))
def need(m, *pip):
    try: __import__(m)
    except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pip], check=True)
def load(k):
    os.makedirs(D, exist_ok=True); out = []
    for s in SRC[k][::-1]:
        p = f"{D}/{os.path.basename(s)}"
        if not os.path.exists(p): urllib.request.urlretrieve(GH + s, p + f".{os.getpid()}"); os.replace(p + f".{os.getpid()}", p)
        n = os.path.basename(s)[:-3]; sp = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(sp)
        if n == "kbnet_s_arch":
            for q in ("basicsr", "basicsr.models", "basicsr.models.archs"): sys.modules.setdefault(q, types.ModuleType(q))
            sys.modules["basicsr.models.archs.kb_utils"] = out[-1]
        sp.loader.exec_module(m); out.append(m)
    return out[-1]
def restormer(in_ch=1, c=32): need("einops", "einops"); return load("restormer").Restormer(inp_channels=1, out_channels=1, dim=24, num_blocks=[1, 2, 2, 3], num_refinement_blocks=1)
def kbnet(in_ch=1, c=32): return load("kbnet").KBNet_s(img_channel=1, width=32, middle_blk_num=2, enc_blk_nums=[1, 1, 2], dec_blk_nums=[1, 1, 1])
def mamba_ready():   # compilar tarda 33 min: el paquete se guarda en S3 y se reutiliza
    try: import mamba_ssm; return
    except ImportError: pass
    import boto3, glob
    B, K = os.environ["RESULTS_BUCKET"], "models/wheels/torch26-cu-py312/"; s3 = boto3.client("s3", "us-east-1"); W_ = "/tmp/whl"; os.makedirs(W_, exist_ok=True); o = s3.list_objects_v2(Bucket=B, Prefix=K).get("Contents", [])
    if o: [s3.download_file(B, x["Key"], f"{W_}/{os.path.basename(x['Key'])}") for x in o]
    else:
        subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-build-isolation", "--no-binary", "mamba-ssm", "--no-cache-dir", "--no-deps", "-w", W_, "mamba-ssm==2.2.5"], check=True, env=dict(os.environ, MAMBA_FORCE_BUILD="TRUE"))
        [s3.upload_file(f, B, K + os.path.basename(f)) for f in glob.glob(W_ + "/*.whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *glob.glob(W_ + "/*.whl")], check=True); need("triton", "triton"); need("ninja", "ninja")
def mambair(in_ch=1, c=32): need("einops", "einops"); need("timm", "timm"); mamba_ready(); return load("mambair").MambaIRUNet(inp_channels=1, out_channels=1, dim=32, num_blocks=[1, 1, 1, 2], num_refinement_blocks=1)   # 32: su atencion de canales divide entre 30
def _oscar(k, **a): import oscar_lib as O; return getattr(O, k)(**a)
ARCHS = dict(_A, restormer=restormer, kbnet=kbnet, mambair=mambair, oscar_resunet=lambda in_ch=1, c=32: _oscar("DenoiseResUNet", base_ch=32), oscar_nafnet=lambda in_ch=1, c=32: _oscar("AtomNAFNet", width=32))
