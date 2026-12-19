from q2.model import ROOT,Recognition as Q2

DATA=ROOT/'data'/'q3'
OUT=ROOT/'review'/'q3'
LOCK=DATA/'motion.sha256'
HEAD=DATA/'confidence.npz'


class Recognition(Q2):
    def __init__(self):
        super().__init__(HEAD,LOCK)
