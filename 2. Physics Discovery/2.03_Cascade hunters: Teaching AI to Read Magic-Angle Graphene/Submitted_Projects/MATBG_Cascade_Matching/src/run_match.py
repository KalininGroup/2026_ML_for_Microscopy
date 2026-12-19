"""python run_match.py items.pkl out.pkl n_per_level offset   (one process per visible GPU)"""
import sys, pickle, time, torch, numpy as np, torch.multiprocessing as mp
def work(g, items, q):
    from matcher import Matcher
    M = Matcher(f"cuda:{g}")
    for it in items: q.put((it["id"],)+M.fit(it["didv"].astype(float), it["gate"].astype(float), it["bias"].astype(float)))
if __name__ == "__main__":
    mp.set_start_method("spawn"); S = pickle.load(open(sys.argv[1], "rb")); n = int(sys.argv[3])*3; o = int(sys.argv[4])*3; S = S[o:o+n]
    G = torch.cuda.device_count(); q = mp.Queue(); t = time.time()
    ps = [mp.Process(target=work, args=(g, S[g::G], q)) for g in range(G)]; [p.start() for p in ps]
    R = {}
    for k in range(len(S)):
        i, L, P = q.get(timeout=600); R[i] = (L, P)
        if k in (9, 49): print(k+1, "items", round(time.time()-t, 1), "s", flush=True)
    [p.join() for p in ps]; pickle.dump(R, open(sys.argv[2], "wb")); print("done", len(R), round(time.time()-t, 1), "s")
