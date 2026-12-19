"""Track T, T2: repeatable CPU inference of the tip network, for the official harness and the replay audit.

    from copilot.learned.infer import TipEstimator
    est = TipEstimator("best.pt")                       # CPU, float32, fixed threads, deterministic algorithms
    ans = est.estimate_line(trace, retrace, line, pixel_nm)   # raw height images (lines so far), newest line

    conda run -n microhack python -m copilot.learned.infer                  # self-check (random-init model)
    conda run -n microhack python -m copilot.learned.infer <checkpoint.pt>  # self-check on a trained model

The official harness replays each scan and demands bit-identical outputs from a fresh detector that sees only the
raw lines so far. This wrapper is a pure function of (checkpoint, lines so far): no state between calls, CPU
only, float32 (no autocast), `torch.use_deterministic_algorithms(True)`, a fixed thread count, and a fixed batch
shape (the two halves of the line, columns 0..WIDTH-1 and N-WIDTH..N-1, always as one batch of 2). Thread count
and deterministic mode are process-wide torch settings; the estimator sets them when it is created.

Answer per line: for each half the tip (TipParams, lobes with presence > 0.5), class probabilities, effective
radius and `log_err` (the network's estimate of its own log kernel error); `best` is the half with the lower
`log_err`. Combining answers over lines (tracker, events) is track A's job.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

from copilot.contracts import Lobe, TipParams
from copilot.learned.data import CONTEXT, WIDTH, prepare
from copilot.learned.tipnet import TipNet, build_model

THREADS = 4


def _tip(main: np.ndarray, lobes: np.ndarray) -> TipParams:
    """Network output of one window -> TipParams (lobes with presence > 0.5; angle from cos 2a, sin 2a)."""
    out = []
    for pres, du, dv, rec, ra, rb, c2, s2, apex in lobes.astype(np.float64):
        if pres > 0.5:
            out.append(Lobe(du, dv, rec, ra, rb, float(np.degrees(np.arctan2(s2, c2)) / 2),
                            kind="apex" if apex > 0.5 else "paraboloid"))
    r, a, p = (float(v) for v in main)
    return TipParams(r, a, p, "cone", tuple(out))


class TipEstimator:
    """Stateless, repeatable CPU inference of a trained TipNet checkpoint."""

    def __init__(self, checkpoint, *, threads: int = THREADS):
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        ck = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)   # plain tensors only: a crafted file cannot run code
        self.net = build_model(ck.get("config", {}).get("model", "lobes"))
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.step = ck.get("step")

    @torch.inference_mode()
    def run(self, windows: np.ndarray, pixel_nm: float) -> dict[str, np.ndarray]:
        """Raw outputs for a batch of prepared windows (n, 2, CONTEXT, WIDTH)."""
        x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
        out = self.net(x, torch.full((len(x),), float(pixel_nm)))
        raw = {"main": out["main"].numpy(), "lobes": out["lobes"].numpy(),
               "cls": torch.softmax(out["cls"], 1).numpy(), "log_err": out["log_err"].numpy()}
        if "kernel" in out:                                     # dense model: the drawn kernel (nm, <= 0)
            raw["kernel"] = out["kernel"].numpy()
        return raw

    def estimate_line(self, trace, retrace, line: int, pixel_nm: float) -> dict:
        """Tip estimate for newest line `line` from the height images so far (rows 0..line are used)."""
        n = np.asarray(trace).shape[1]
        x = np.stack([prepare(trace, retrace, line, 0), prepare(trace, retrace, line, n - WIDTH)])
        raw = self.run(x, pixel_nm)
        halves = [{"tip": _tip(raw["main"][i], raw["lobes"][i]), "class_prob": raw["cls"][i],
                   "radius_nm": float(max(raw["main"][i][0], raw["main"][i][2])),
                   "log_err": float(raw["log_err"][i])} for i in range(2)]
        best = min(range(2), key=lambda i: halves[i]["log_err"])
        return {"halves": halves, "best": halves[best], "raw": raw}


def digest(raw: dict) -> str:
    """SHA-256 of the raw outputs' bytes: equal digests = bit-identical answers."""
    h = hashlib.sha256()
    for k in sorted(raw):
        h.update(np.ascontiguousarray(raw[k]).tobytes())
    return h.hexdigest()


def _child(args) -> str:
    """Fresh process: build an estimator from scratch and answer the same line (for the cross-process check)."""
    checkpoint, scan_file, line, px, threads = args
    with np.load(scan_file) as a:
        trace, retrace = a["trace"], a["retrace"]
    return digest(TipEstimator(checkpoint, threads=threads).estimate_line(trace, retrace, line, px)["raw"])


def _self_check(checkpoint: str | None = None) -> None:
    import tempfile
    import time
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from copilot.official import datasets
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        if checkpoint is None:                       # determinism does not need a trained model
            torch.manual_seed(0)
            checkpoint = tmp / "random.pt"
            torch.save({"model": TipNet().state_dict(), "step": 0}, checkpoint)
            what = "random-init model"
        else:
            what = f"checkpoint {Path(checkpoint).parent.name}/{Path(checkpoint).name}"
        lab = datasets.label("tune", 3)              # double tip, 1 nm/px
        scan = datasets.generate(lab)
        trace, retrace, px = scan["height_trace"], scan["height_retrace"], lab["pixel_size_nm"]
        line = max(lab["onset_line"] + 60, CONTEXT - 1)
        # 0. the inference input is exactly the training preprocessing
        from copilot.learned import data
        lines = data.choose_windows(lab)
        x, _ = data.cut_entry(("tune", 3))
        assert np.array_equal(prepare(trace, retrace, *lines[0]), x[0]), "prepare differs from the training windows"
        # 1. same estimator, same line twice; 2. a fresh estimator in this process
        est = TipEstimator(checkpoint)
        t0 = time.perf_counter()
        a = est.estimate_line(trace, retrace, line, px)
        dt = time.perf_counter() - t0
        b = est.estimate_line(trace, retrace, line, px)
        c = TipEstimator(checkpoint).estimate_line(trace, retrace, line, px)
        d0 = digest(a["raw"])
        assert digest(b["raw"]) == d0, "same estimator, same input: outputs differ"
        assert digest(c["raw"]) == d0, "fresh estimator: outputs differ"
        print(f"ok   {what}: repeated call and fresh estimator bit-identical (line {line}, {dt * 1000:.0f} ms per line,"
              f" {THREADS} threads)")
        # 3. only rows 0..line matter: changing later rows does not change the answer (causal, as the audit tests)
        t2, r2 = trace.copy(), retrace.copy()
        t2[line + 1:] += 50.0
        r2[line + 1:] -= 50.0
        assert digest(est.estimate_line(t2, r2, line, px)["raw"]) == d0, "answer depends on lines after `line`"
        assert digest(est.estimate_line(trace[: line + 1], retrace[: line + 1], line, px)["raw"]) == d0
        print("ok   causal: rows after the newest line do not change the answer")
        # 4. fresh processes (spawn), same thread count: same digest
        np.savez(tmp / "scan.npz", trace=trace, retrace=retrace)
        job = (str(checkpoint), str(tmp / "scan.npz"), line, px, THREADS)
        with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
            digests = list(pool.map(_child, [job, job]))
        assert digests == [d0, d0], "fresh processes give other outputs"
        print("ok   two fresh processes bit-identical to this one")
        # 5. information, not a requirement: other thread counts and other batch shapes
        other = {}
        for th in (1, 8):
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
                other[f"{th} threads"] = next(pool.map(_child, [(*job[:4], th)])) == d0
        torch.set_num_threads(THREADS)
        w = np.stack([prepare(trace, retrace, line, 0), prepare(trace, retrace, line, trace.shape[1] - WIDTH)])
        single = est.run(w[:1], px)
        other["batch 1 vs 2"] = all(np.array_equal(single[k][0], a["raw"][k][0]) for k in single)
        print("info bit-identical also with:", ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in other.items()),
              "(the estimator fixes threads and batch shape, so 'no' here is harmless)")
        best = a["best"]
        print(f"info answer: radius {best['radius_nm']:.2f} nm, {len(best['tip'].lobes)} lobes, class probabilities "
              f"{np.round(best['class_prob'], 2).tolist()}, true class {lab['degradation_class']}")
    print("all checks passed")


if __name__ == "__main__":
    _self_check(sys.argv[1] if len(sys.argv) > 1 else None)
