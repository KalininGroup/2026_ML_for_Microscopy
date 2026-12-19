"""Prepara la maquina de AWS: codigo oficial fijado, escalera sintetica y pesos DINO desde nuestro S3. Se ejecuta una vez."""
import os, subprocess, sys, tarfile, urllib.request
from pathlib import Path
BUCKET, PREFIX = os.environ["RESULTS_BUCKET"], "datasets/reto118"; STARTER = "cd3a2869c19a840492ccdd50ed6e9e414465baf3"


def ready(W, dino=True, sets=("ladder",)):
    W = Path(W); dd = W / "dino"; os.environ["DINO_DIR"] = str(dd)
    if (W / "listo").exists(): return
    import boto3
    s3 = boto3.client("s3", "us-east-1"); urllib.request.urlretrieve(f"https://codeload.github.com/DL4EM/michack3-trustworthy-atoms/tar.gz/{STARTER}", W / "s.tgz")
    with tarfile.open(W / "s.tgz") as t: t.extractall(W / "s", filter="data")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bm3d==4.0.3", "transformers>=4.56,<5", "scikit-learn", "pandas", "h5py", str(next((W / "s").iterdir()))], check=True)
    for k in sets:
        s3.download_file(BUCKET, f"{PREFIX}/prepared/{k}.tar", str(W / "l.tar"))
        with tarfile.open(W / "l.tar") as t: t.extractall(W, filter="data")
    if dino:
        dd.mkdir(exist_ok=True)
        for o in s3.list_objects_v2(Bucket=BUCKET, Prefix="models/dinov3-vits16-pretrain-lvd1689m/")["Contents"]:
            if not o["Key"].endswith("/"): s3.download_file(BUCKET, o["Key"], str(dd / Path(o["Key"]).name))
    (W / "listo").touch()
