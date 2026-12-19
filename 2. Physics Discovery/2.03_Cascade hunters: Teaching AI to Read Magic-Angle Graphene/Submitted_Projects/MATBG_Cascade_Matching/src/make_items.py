import sys, pickle
from cascade_hunters.io import pseudo_ids, load_pseudo, dev_answers
sp = sys.argv[1]; A = dev_answers() if sp == "dev" else {}; out = []
for i in pseudo_ids(sp):
    p = load_pseudo(i, sp); d = dict(id=i, level=p["meta"]["level"], bias=p["bias"], gate=p["gate"], didv=p["didv"])
    if sp == "dev": d.update({k: A[i][k] for k in ("theta", "eps", "w0w1", "cascade", "profile")})
    out.append(d)
pickle.dump(out, open(sys.argv[2], "wb")); print(sp, len(out))
