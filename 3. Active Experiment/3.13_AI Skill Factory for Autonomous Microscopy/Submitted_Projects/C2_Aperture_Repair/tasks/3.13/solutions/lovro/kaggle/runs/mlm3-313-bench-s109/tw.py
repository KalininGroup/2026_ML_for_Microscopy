import sys, json, numpy as np
sys.path.insert(0, '/kaggle/working/src/MLM3_Challenges')
from mlm3 import skills as bench
from autoscript_tem_microscope_client.structures import StagePosition
def connect(port=7524):
    return bench.connect(port)
def metrics(m):
    return bench.metrics(m)
