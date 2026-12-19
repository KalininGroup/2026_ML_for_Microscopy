"""The controller as it would run on a microscope, and its check with the organisers' own evaluate_controller.
python controller.py WORKERS      all starts of the 40 held-out volumes, twice: with the kit's synthetic margin of 2 steps and without any."""
import json, sys
from multiprocessing import Pool
import numpy as np, torch
from belief import G, features
from belief2 import FACES, Relative
from spectra import binned

ROOT = "../../ext/SEM-FASTGym/data/sem_fastgym_v1"
PICK = {0: .15, 1: .3, 2: .3, 3: .15, 4: .15}                  # threshold of each fold, chosen on the other four folds
STRIDE = np.array([169, 13, 1])
GRID = np.stack(np.meshgrid(*[np.arange(-G, G + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)


class Controller:
    def __init__(self, weights, tau, cap=50):
        self.net = Relative("lite"); self.net.load_state_dict(torch.load(weights, map_location="cpu")); self.net.eval()
        self.tau, self.cap = tau, cap

    @torch.no_grad()
    def __call__(self, sim):
        img, hist, asked = sim.image, [], set()
        near = FACES.cpu().numpy()
        while True:
            pos = np.array(sim.rel_pos); asked.add(tuple(pos))
            hist.append((*features(torch.from_numpy(binned(img))), torch.from_numpy(pos)))
            z, best = self.net(*[torch.stack(q)[None] for q in zip(*hist)])
            p, best = z.flatten().softmax(0).double().numpy(), best[0].numpy()
            seen = np.array([tuple(best + g) in asked for g in GRID])
            nb = ((near + G) * STRIDE).sum(1); todo = ~seen[nb]
            sure = p[1098] > self.tau
            if (sure and not todo.any()) or sim.steps + int((best != pos).any()) >= self.cap:
                if (best != pos).any(): sim.move_to(*map(int, best))
                return sim.stop() if not sim.done else None
            if sure: m = nb[np.where(todo, p[nb] + 1e-9, -1).argmax()]
            else:
                c = np.pad(p.reshape(13, 13, 13), ((6, 5),) * 3).cumsum(0).cumsum(1).cumsum(2); c = np.pad(c, ((1, 0),) * 3)   # chance of being within 5 steps
                a, b = np.arange(13) + 1, np.arange(13) + 12
                at = lambda i, j, k: c[np.ix_(i, j, k)]
                inside = at(b, b, b) - at(a, b, b) - at(b, a, b) - at(b, b, a) + at(a, a, b) + at(a, b, a) + at(b, a, a) - at(a, a, a)
                m = np.where(seen, 0, p * inside.ravel().clip(0, 1) ** 4).argmax()
            q = best + GRID[m]; asked.add(tuple(q)); img = sim.acquire(*map(int, q))


def one(a):
    fold, v, margin = a; torch.set_num_threads(1)
    from sem_fastgym.benchmark import evaluate_controller
    r = evaluate_controller(Controller(f"../../outputs/3.25/belief2_lite_f{fold}.pt", PICK[fold]), ROOT, volumes=v, open_world_margin=margin)
    return fold, v, margin, {k: r[k] for k in ("n_episodes", "exact_success", "wrong_stop", "truncated", "left_area", "mean_steps")}


if __name__ == "__main__":
    folds = json.load(open("../../ext/SEM-FASTGym/configs/folds_cv5.json"))["folds"]
    jobs = [(f["fold"], v, m) for m in (2, None) for f in folds for v in f["val"]]
    with Pool(int(sys.argv[1])) as p: R = p.map(one, jobs, chunksize=1)
    json.dump(R, open("../../outputs/3.25/official.json", "w"))
    for m in (2, None):
        for f in (0, 1, 2, 3, 4, None):
            q = [r[3] for r in R if r[2] == m and f in (None, r[0])]; n = np.array([x["n_episodes"] for x in q])
            print("margin", m, "fold", f, "n", n.sum(), {k: round(float((np.array([x[k] for x in q]) * n).sum() / n.sum()), 4) for k in q[0] if k != "n_episodes"}, flush=True)
        print("margin", m, "by volume", " ".join(f"{r[1][4:]}:{r[3]['exact_success']:.2f}/{r[3]['mean_steps']:.0f}" for r in R if r[2] == m))
    print("OFFICIAL DONE")
